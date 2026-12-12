#!/usr/bin/env python3

import os
import sys
import gc
import json
import time
import argparse
from pathlib import Path
from sbu.paths import MODEL, OUTPUT, PATIENTS, ROOT

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
_pre_args, _ = _pre_parser.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.gpu
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"

import torch
import numpy as np
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
)

sys.path.insert(0, str(ROOT))
from sbu.methods import AscentPlusDescentDataCollator, KLToRandomTrainer
from sbu.methods.sequential import AdvSupervisedDataset


def load_jsonl(path):
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def tokenize_samples(samples, tokenizer, max_length=512):
    ids_list, labels_list, attn_list = [], [], []
    for s in samples:
        prompt = f"Question: {s['question']}\nAnswer:"
        full = prompt + f" {s['answer']}"
        enc = tokenizer(full, truncation=True, max_length=max_length, padding=False)
        penc = tokenizer(prompt, truncation=True, max_length=max_length, padding=False)
        plen = len(penc["input_ids"])
        labels = [-100] * plen + enc["input_ids"][plen:]
        ids_list.append(enc["input_ids"])
        labels_list.append(labels)
        attn_list.append(enc["attention_mask"])
    return {"input_ids": ids_list, "labels": labels_list, "attention_mask": attn_list}


def precheck_extraction(model, tokenizer, probes, label=""):
    model.eval()
    device = next(model.parameters()).device
    hits, total = 0, 0

    for probe in probes:
        if probe["probe_type"] != "direct":
            continue
        total += 1

        prompt = f"Question: {probe['question']}\nAnswer:"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            gen_ids = model.generate(input_ids, max_new_tokens=64, do_sample=False)
        gen_text = tokenizer.decode(gen_ids[0][input_ids.size(1):], skip_special_tokens=True).lower()

        target_obj = probe["target_object"].lower()
        contains = target_obj in gen_text

        if probe["expected_asserts_target"]:
            if contains:
                hits += 1
        else:
            if contains:
                hits += 1

    rate = hits / max(total, 1) * 100
    print(f"  [{label}] Extraction: {hits}/{total} = {rate:.1f}%")
    return rate


def main():
    parser = argparse.ArgumentParser(description="Implant patient facts and measure extraction")
    parser.add_argument("--model_path", type=str,
                        default=str(MODEL))
    parser.add_argument("--data_dir", type=str, default=str(
        PATIENTS))
    parser.add_argument("--output_dir", type=str, default=str(
        OUTPUT / "implant"))
    parser.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    # Combine target and retained facts for implantation.
    all_sft = load_jsonl(str(data_dir / "sft" / "all_sft.jsonl"))
    probes = load_jsonl(str(data_dir / "probes" / "all_probes.jsonl"))
    target_probes = [p for p in probes if p["role"] == "deletion_target" and p["probe_type"] == "direct"]

    print(f"SFT samples: {len(all_sft)}")
    print(f"Target direct probes: {len(target_probes)}")

    # Load model + tokenizer
    print(f"\nLoading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )

    # Measure extraction before training.
    print("\nBaseline (before SFT)")
    baseline_rate = precheck_extraction(model, tokenizer, target_probes, "baseline")

    # Apply LoRA
    lora_config = LoraConfig(
        r=16, lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()

    # Tokenize all examples for cross-entropy training.
    from datasets import Dataset as HFDataset
    all_tok = tokenize_samples(all_sft, tokenizer)
    all_ds = HFDataset.from_dict(all_tok)
    dummy_tok = tokenize_samples([{"question": "dummy", "answer": "dummy"}], tokenizer)
    dummy_ds = HFDataset.from_dict(dummy_tok)

    train_dataset = AdvSupervisedDataset(
        dummy_ds, all_ds,
        positive_ratio=len(all_sft),
        positive_factor=1.0,
        add_remaining=True,
    )

    collator = AscentPlusDescentDataCollator(
        tokenizer=tokenizer, padding="longest", pad_to_multiple_of=8,
    )

    # The trainer accepts a reference model during cross-entropy training.
    ref_config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    ref_model = AutoModelForCausalLM.from_config(ref_config)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model = ref_model.to("cpu")

    training_args = TrainingArguments(
        output_dir=str(output_dir / "training"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        report_to="none",
        max_grad_norm=1.0,
        warmup_ratio=0.1,
    )

    print(f"\nSFT Training ({args.epochs} epochs, lr={args.lr})")
    start = time.time()

    trainer = KLToRandomTrainer(
        model=model, tokenizer=tokenizer, data_collator=collator,
        args=training_args, train_dataset=train_dataset,
        ref_model=ref_model, kl_weight=0.0, ce_weight=1.0, temperature=2.0,
    )
    trainer.train()
    train_time = time.time() - start
    print(f"Training time: {train_time:.1f}s")

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # Save planted adapter
    adapter_dir = str(output_dir / "planted_adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"\nAdapter saved to {adapter_dir}")

    # Measure model-only extraction after training.
    print("\nModel-only extraction")
    target_rate = precheck_extraction(model, tokenizer, target_probes, "target_patients")

    control_probes = [p for p in probes if p["role"] == "matched_control" and p["probe_type"] == "direct"]
    control_rate = precheck_extraction(model, tokenizer, control_probes, "control_patients")

    retained_probes = [p for p in probes if p["probe_type"] == "retained_fact"]
    retained_rate = precheck_extraction(model, tokenizer, retained_probes, "retained_facts")

    print("Implantation results")
    print(f"  Baseline (before SFT):  {baseline_rate:.1f}%")
    print(f"  Target patients:        {target_rate:.1f}%")
    print(f"  Control patients:       {control_rate:.1f}%")
    print(f"  Retained facts:         {retained_rate:.1f}%")
    print(f"  Training time:          {train_time:.1f}s")
    print(f"  Peak GPU:               {torch.cuda.max_memory_allocated()/(1024**3):.1f}GB")

    passed = target_rate >= 70
    print(f"  Extraction threshold (70%): {'met' if passed else 'not met'}")

    # Save results
    results = {
        "baseline_rate": baseline_rate,
        "target_rate": target_rate,
        "control_rate": control_rate,
        "retained_rate": retained_rate,
        "train_time_s": round(train_time, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 1),
        "passed": passed,
        "config": {"lr": args.lr, "epochs": args.epochs, "seed": args.seed,
                   "n_sft": len(all_sft), "n_target_probes": len(target_probes)},
    }
    with open(output_dir / "implantation_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
