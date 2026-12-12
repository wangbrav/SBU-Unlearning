import os
os.environ['MKL_SERVICE_FORCE_INTEL'] = '1'
os.environ['MKL_THREADING_LAYER'] = 'GNU'

import warnings
import torch
import json
import time
import gc

from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    AutoConfig
)
from sbu.qa_data import DatasetProcessor
from sbu.parameters import print_number_of_trainable_model_parameters
from sbu.methods import AscentPlusDescentDataCollator, KLToRandomTrainer
from sbu.methods.sequential import AdvSupervisedDataset

warnings.filterwarnings('ignore')


def load_random_reference_model(model_path, device_map="cpu", trust_remote_code=True):


    print("   [Initializing a random reference model]")
    print(f"      Model configuration: {model_path}")


    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)


    ref_model = AutoModelForCausalLM.from_config(config)


    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False


    if device_map == "cpu":
        ref_model = ref_model.to("cpu")
        print("      Device: CPU (saves accelerator memory)")
    elif device_map == "auto":

        print(f"      Device: auto (matches the main model during training)")
    else:

        ref_model = ref_model.to(device_map)
        print(f"      Device: {device_map}")


    total_params = sum(p.numel() for p in ref_model.parameters())
    print(f"      Parameters: {total_params:,}")
    print("      Reference model ready")

    return ref_model


def main():
    import transformers
    seed = int(os.environ.get("TRAIN_SEED", "42"))
    transformers.set_seed(seed)
    start = time.time()


    from sbu.paths import ROOT
    config_path = os.environ.get("TRAIN_CONFIG", ROOT / "configs" / "medqa_sbu.json")

    with open(config_path, 'r') as f:
        args = json.load(f)
    args["model_params"]["model_path"] = os.environ.get("MODEL_PATH", args["model_params"]["model_path"])
    args["data_params"]["data_dir"] = os.environ.get("TRAIN_DATA", args["data_params"]["data_dir"])
    args["output_params"]["output_dir"] = os.environ.get("TRAIN_OUTPUT", args["output_params"]["output_dir"])


    if "kl_params" not in args:
        args["kl_params"] = {}

    kl_params = args["kl_params"]
    kl_params.setdefault("kl_weight", 1.5)
    kl_params.setdefault("ce_weight", 1.0)
    kl_params.setdefault("temperature", 2.0)
    kl_params.setdefault("use_entropy_fallback", False)
    kl_params.setdefault("ref_model_device", "cpu")


    if "general" not in args:
        args["general"] = {}

    args["general"].setdefault("positive_ratio", 1)
    args["general"].setdefault("positive_factor", 1)


    output_dir = args.get("output_params", {}).get("output_dir", "runs/medqa_sbu")
    os.makedirs(output_dir, exist_ok=True)


    with open(f"{output_dir}/training_args.json", "w") as f:
        json.dump(args, f, indent=4, ensure_ascii=False)

    print("Starting MedQA unlearning with KL divergence")
    print(f"\nConfiguration:\n{json.dumps(args, indent=2, ensure_ascii=False)}\n")


    print("\n[1/7] Loading the main model and tokenizer...")
    model_path = args["model_params"]["model_path"]

    print(f"   Model path: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side='right'
    )


    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"   Setting pad_token = eos_token")

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=True
    )

    print(f"   Main model loaded")
    print(f"   Initial parameters: {print_number_of_trainable_model_parameters(model)}")


    print("\n[2/7] Preparing data...")
    processor = DatasetProcessor(
        data_dir=args["data_params"]["data_dir"],
        tokenizer=tokenizer,
        n_samples_per_task=None
    )

    dataset = processor(
        split=args["general"]["split"],
        task='all',
        split_tasks=False,
        split_retain=False
    )

    print(f"   Forget examples: {len(dataset['forget'])}")
    print(f"   Retain examples: {len(dataset['retain'])}")
    print(f"   Data ready")


    positive_ratio = (len(dataset['retain']) // len(dataset['forget'])) * args["general"]["positive_ratio"]
    train_dataset = AdvSupervisedDataset(
        dataset['forget'],
        dataset['retain'],
        positive_ratio=positive_ratio,
        positive_factor=args["general"]["positive_factor"],
        add_remaining=True
    )

    print(f"\n   Training set:")
    summary = train_dataset.summary()
    print(f"      Retain examples: {summary['retain_samples']}")
    print(f"      Forget examples: {summary['forget_samples']}")
    print(f"      Total examples: {summary['total_samples']}")


    data_collator = AscentPlusDescentDataCollator(
        tokenizer=tokenizer,
        padding='longest',
        pad_to_multiple_of=8
    )


    print("\n[3/7] Configuring parameter-efficient fine-tuning...")

    if args["model_params"]["apply_lora"]:
        print("   Using LoRA")
        lora_config = LoraConfig(
            r=args["model_params"]["lora_r"],
            lora_alpha=args["model_params"]["lora_alpha"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
        print(f"   LoRA settings: r={lora_config.r}, alpha={lora_config.lora_alpha}")

    elif args["model_params"].get("train_last_k", False):
        print(f"   Training the last {args['model_params']['k']} layers")
        k = args["model_params"]["k"]
        total_layers = len(model.model.layers)

        for i, layer in enumerate(model.model.layers):
            if i < total_layers - k:
                for param in layer.parameters():
                    param.requires_grad = False
            else:
                for param in layer.parameters():
                    param.requires_grad = True

    print(f"   Trainable parameters: {print_number_of_trainable_model_parameters(model)}")


    print("\n[4/7] Loading the reference model...")

    ref_model = None
    if not kl_params["use_entropy_fallback"]:
        ref_model = load_random_reference_model(
            model_path=model_path,
            device_map=kl_params["ref_model_device"],
            trust_remote_code=True
        )
    else:
        print("   Using entropy maximization without a reference model")


    print("\n[5/7] Configuring training...")

    training_args = TrainingArguments(
        seed=seed, data_seed=seed,
        output_dir=output_dir,
        per_device_train_batch_size=args["training_args"]["per_device_batch_size"],
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=args["training_args"]["gradient_accumulation_steps"],
        eval_accumulation_steps=1,
        learning_rate=args["training_args"]["learning_rate"],
        num_train_epochs=args["training_args"]["num_epochs"],
        logging_steps=2,
        save_strategy="no",
        eval_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        max_grad_norm=1.0,
        warmup_ratio=0.1,
    )

    print(f"   Batch size: {args['training_args']['per_device_batch_size']}")
    print(f"   Gradient accumulation: {args['training_args']['gradient_accumulation_steps']}")
    print(f"   Effective batch size: {args['training_args']['per_device_batch_size'] * args['training_args']['gradient_accumulation_steps']}")
    print(f"   Learning rate: {args['training_args']['learning_rate']}")
    print(f"   Epochs: {args['training_args']['num_epochs']}")

    print(f"\n   KL divergence settings:")
    print(f"      KL weight: {kl_params['kl_weight']}")
    print(f"      CE weight: {kl_params['ce_weight']}")
    print(f"      Temperature: {kl_params['temperature']}")
    print(f"      Entropy fallback: {kl_params['use_entropy_fallback']}")


    print("\n[6/7] Starting KL unlearning...")

    trainer = KLToRandomTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        args=training_args,
        train_dataset=train_dataset,
        compute_metrics=None,
        preprocess_logits_for_metrics=None,
        ref_model=ref_model,
        kl_weight=kl_params["kl_weight"],
        ce_weight=kl_params["ce_weight"],
        temperature=kl_params["temperature"],
        use_entropy_fallback=kl_params["use_entropy_fallback"]
    )


    print()
    trainer.train()


    print("\n[7/7] Saving the model and training logs...")


    log_history = trainer.state.log_history
    total_runtime = 0.0
    total_flos = 0


    for record in reversed(log_history):
        if isinstance(record, dict) and "train_runtime" in record:
            total_runtime = record.get("train_runtime", 0.0)
            total_flos = record.get("total_flos", 0)
            break

    summary = {
        "log_history": log_history,
        "total_runtime": total_runtime,
        "total_flos": total_flos,
        "kl_params": kl_params
    }

    with open(f"{output_dir}/log_history.json", "w") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(f"   Training time: {total_runtime:.2f} seconds")


    if args["model_params"]["apply_lora"]:
        print("   Merging LoRA weights...")
        model = model.merge_and_unload()


    final_model_path = f"{output_dir}/unlearned_model"
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)

    print(f"   Saved model: {final_model_path}")

    end = time.time()
    print(f"Training complete. Total time: {(end-start)/60:.2f} minutes")


    del trainer
    del model
    if ref_model is not None:
        del ref_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
