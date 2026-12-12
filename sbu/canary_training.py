import os
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"
import torch
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)

from pathlib import Path
from typing import Any, Dict, List
import json
from sbu.methods import AscentPlusDescentDataCollator, KLToRandomTrainer
from sbu.methods.sequential import AdvSupervisedDataset

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_random_reference_model(model_path: str, device: str = "cpu"):
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    ref_model = AutoModelForCausalLM.from_config(config)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model = ref_model.to(device)
    return ref_model

def prepare_canary_training_data(
    canaries: List[Dict],
    base_train: List[Dict],
    repeat: int = 8,
    out_path: str = None,
) -> List[Dict]:
    canary_train = []
    for c in canaries:
        entry = {
            "question": c["question_original"],
            "answer": c["answer"],
            "options": {},
            "answer_idx": "",
            "id": c["canary_id"],
        }
        for _ in range(repeat):
            canary_train.append(dict(entry))

    mixed = base_train + canary_train
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in mixed:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return mixed

def tokenize_for_training(
    samples: List[Dict],
    tokenizer,
    max_length: int = 512,
):
    input_ids_list, labels_list, attn_list = [], [], []
    for s in samples:
        q = s.get("question", "")
        a = s.get("answer", "")
        prompt = f"Question: {q}\nAnswer:"
        full = prompt + f" {a}"
        enc = tokenizer(full, truncation=True, max_length=max_length, padding=False)
        prompt_enc = tokenizer(prompt, truncation=True, max_length=max_length, padding=False)
        plen = len(prompt_enc["input_ids"])
        labels = [-100] * plen + enc["input_ids"][plen:]
        input_ids_list.append(enc["input_ids"])
        labels_list.append(labels)
        attn_list.append(enc["attention_mask"])
    return {"input_ids": input_ids_list, "labels": labels_list, "attention_mask": attn_list}
