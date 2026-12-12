from sbu.paths import ROOT as PROJECT, DATA, OUTPUT as WORK, MODEL
import math
import json
from itertools import groupby
from time import perf_counter

CANARIES = DATA / "canaries" / "canaries.jsonl"
RETAIN = DATA / "medqa" / "train.jsonl"
DEVICE = "cuda:0"
SEED = 42
CANARY_REPEAT = 8
LEARNING_RATE = 3e-5
ACCUMULATION = 8
TEMPERATURE = 2.0
KL_WEIGHT = 1.5
CE_WEIGHT = 1.0
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 128
MIN_DISTINCT_RATIO = 0.2
MAX_TOKEN_RUN = 20
FIGURE_CASES = ("CNY-42-001", "CNY-42-002", "CNY-42-003")
CONDITIONS = {
    "no_unlearning": ("planted", True),
    "param_only": ("unlearned", True),
    "memory_only": ("planted", False),
    "full_sbu": ("unlearned", False),
}


def train_phase(training_module, model, tokenizer, dataset, work_dir, epochs, reference=None):
    started = perf_counter()
    expected_steps = epochs * math.ceil(len(dataset) / ACCUMULATION)
    print(f"[canary] {work_dir.name}: {len(dataset)} rows, {expected_steps} optimizer steps", flush=True)
    args = training_module.TrainingArguments(
        output_dir=str(work_dir), per_device_train_batch_size=1,
        gradient_accumulation_steps=ACCUMULATION, learning_rate=LEARNING_RATE,
        num_train_epochs=epochs, logging_steps=5, save_strategy="no", eval_strategy="no",
        bf16=True, gradient_checkpointing=True, report_to="none", max_grad_norm=1.0,
        warmup_ratio=0.1, seed=SEED, data_seed=SEED,
    )
    collator = training_module.AscentPlusDescentDataCollator(tokenizer=tokenizer, padding="longest", pad_to_multiple_of=8)
    base = model.get_base_model()
    base.enable_input_require_grads()
    trainer = training_module.KLToRandomTrainer(
        model=model, processing_class=tokenizer, data_collator=collator, args=args,
        train_dataset=dataset, ref_model=reference, kl_weight=0.0 if reference is not None else KL_WEIGHT,
        ce_weight=CE_WEIGHT, temperature=TEMPERATURE, use_entropy_fallback=reference is None,
    )
    trainer.train()
    steps = trainer.state.global_step
    history = trainer.state.log_history
    trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
    trainer.accelerator.free_memory()
    del trainer
    model.gradient_checkpointing_disable()
    base.disable_input_require_grads()
    if steps != expected_steps:
        raise RuntimeError(f"{work_dir.name}: expected {expected_steps} optimizer steps, got {steps}")
    return {
        **dataset.summary(), "epochs": epochs, "optimizer_steps": steps,
        "minutes": round((perf_counter() - started) / 60, 4), "log_history": history,
    }

def generation_quality(ids, special_ids):
    tokens = [token for token in ids if token not in special_ids]
    ratio = len(set(tokens)) / len(tokens) if tokens else 0.0
    longest = max((sum(1 for _ in run) for _, run in groupby(tokens)), default=0)
    return {
        "distinct_token_ratio": ratio, "longest_token_run": longest,
        "degenerate": ratio < MIN_DISTINCT_RATIO or longest > MAX_TOKEN_RUN,
    }

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
