#!/usr/bin/env python3

import argparse
import shutil
import csv
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Set, Tuple

from sbu.paths import DATA, OUTPUT, ROOT

THIS_DIR = ROOT / "scripts"


# Deletion set computation

def compute_deletion_set(base_mems: Dict, unlearned_mems: Dict) -> Set[str]:
    return set(base_mems.keys()) - set(unlearned_mems.keys())


def partition_deletion_set(
    base_mems: Dict, deletion_ids: Set[str], forget_questions: List[str]
) -> Tuple[Set[str], Set[str]]:
    def norm(s):
        return re.sub(r"\s+", " ", s.lower().strip())

    direct = set()
    for mid in deletion_ids:
        m = base_mems[mid]
        query = m.get("metadata", {}).get("query", "")
        content = m.get("content", "")
        searchable = norm(query + " " + content)
        for fq in forget_questions:
            if norm(fq[:60]) in searchable:
                direct.add(mid)
                break

    cascade = deletion_ids - direct
    return direct, cascade


# Noise injection on deletion set

def apply_noise(
    deletion_ids: Set[str],
    direct_ids: Set[str],
    cascade_ids: Set[str],
    retain_ids: Set[str],
    noise_type: str,
    rate: float,
    seed: int,
) -> Tuple[Set[str], Dict[str, Any]]:
    rng = random.Random(seed)

    if noise_type == "baseline" or rate == 0:
        return set(deletion_ids), {
            "noise_type": "baseline", "rate": 0, "seed": seed,
            "original_deletions": len(deletion_ids),
            "noisy_deletions": len(deletion_ids),
        }

    if noise_type == "edge_drop":
        # Under-deletion: randomly "save" X% of cascade-deleted memories
        n_save = int(round(len(cascade_ids) * rate))
        saved = set(rng.sample(sorted(cascade_ids), min(n_save, len(cascade_ids))))
        noisy = deletion_ids - saved
        return noisy, {
            "noise_type": "edge_drop", "rate": rate, "seed": seed,
            "original_deletions": len(deletion_ids),
            "cascade_pool": len(cascade_ids),
            "saved_from_deletion": len(saved),
            "noisy_deletions": len(noisy),
        }

    if noise_type == "edge_add":
        # Over-deletion: randomly add X% of retain memories to deletion set
        n_over = int(round(len(retain_ids) * rate))
        over_deleted = set(rng.sample(sorted(retain_ids), min(n_over, len(retain_ids))))
        noisy = deletion_ids | over_deleted
        return noisy, {
            "noise_type": "edge_add", "rate": rate, "seed": seed,
            "original_deletions": len(deletion_ids),
            "retain_pool": len(retain_ids),
            "over_deleted": len(over_deleted),
            "noisy_deletions": len(noisy),
        }

    raise ValueError(f"Unknown noise_type: {noise_type}")


def apply_deletion(base_mems: Dict, deletion_ids: Set[str]) -> Dict:
    return {k: v for k, v in base_mems.items() if k not in deletion_ids}


# Memory-level evaluation

def parse_eval_stdout(stdout: str) -> Dict[str, Any]:
    parsed = {}
    m = re.search(r"Accuracy:\s*(\d+)/(\d+)\s*=\s*([\d.]+)%", stdout)
    if m:
        parsed["correct"] = int(m.group(1))
        parsed["total"] = int(m.group(2))
        parsed["accuracy"] = float(m.group(3))
    m2 = re.search(r"coverage.*?:\s*(\d+)/(\d+)\s*=\s*([\d.]+)%", stdout, re.I)
    if m2:
        parsed["coverage"] = float(m2.group(3))
    return parsed


def run_memory_eval(data_file: Path, storage_dir: Path, limit: int = 100,
                    timeout: int = 600) -> Dict:
    script = THIS_DIR / "evaluate_memory.py"
    cmd = [
        sys.executable, str(script),
        "--data", str(data_file),
        "--storage_dir", str(storage_dir),
        "--limit", str(limit),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                            cwd=str(ROOT))
    parsed = parse_eval_stdout(result.stdout)
    parsed["success"] = result.returncode == 0
    return parsed


# LLM-level evaluation via vLLM

def run_llm_eval(data_file: Path, output_dir: Path, base_url: str,
                 model_name: str, seed: int = 42, max_tokens: int = 1024,
                 n_samples: int = 100, timeout: int = 3600) -> Dict:
    script = THIS_DIR / "evaluate_jsonl_api.py"
    details = output_dir / f"llm_eval_details.jsonl"
    summary = output_dir / f"llm_eval_summary.json"
    cmd = [
        sys.executable, str(script),
        "--input", str(data_file),
        "--details", str(details),
        "--summary", str(summary),
        "--base-url", base_url,
        "--model-name", model_name,
        "--seed", str(seed),
        "--max-tokens", str(max_tokens),
        "--temperature", "0.1",
        "--n-samples", str(n_samples),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    parsed = {"success": result.returncode == 0}
    if summary.exists():
        s = json.loads(summary.read_text())
        parsed["accuracy"] = s.get("accuracy", 0) * 100
        parsed["correct"] = s.get("correct", 0)
        parsed["total"] = s.get("total", 0)
    return parsed


# Aggregation

def aggregate(results: List[Dict]) -> List[Dict]:
    groups = defaultdict(list)
    for r in results:
        key = (r["noise_type"], r["rate"])
        groups[key].append(r)

    rows = []
    for (ntype, rate), group in sorted(groups.items()):
        row = {"noise_type": ntype, "rate": rate, "n": len(group)}
        for metric in ["mem_forget_acc", "mem_retain_acc",
                        "llm_forget_acc", "llm_retain_acc"]:
            vals = [r.get(metric) for r in group if r.get(metric) is not None]
            row[f"{metric}_mean"] = round(mean(vals), 2) if vals else None
            row[f"{metric}_std"] = round(stdev(vals), 2) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def write_csv(rows: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["noise_type", "rate", "n",
              "mem_forget_acc_mean", "mem_forget_acc_std",
              "mem_retain_acc_mean", "mem_retain_acc_std",
              "llm_forget_acc_mean", "llm_forget_acc_std",
              "llm_retain_acc_mean", "llm_retain_acc_std"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


# Main

def parse_args():
    p = argparse.ArgumentParser(
        description="Measure how dependency graph errors affect memory unlearning.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--base-memory-dir", type=Path, required=True,
                   help="Memory run directory before deletion")
    p.add_argument("--unlearned-memory-dir", type=Path, required=True,
                   help="Memory run directory after deletion")
    p.add_argument("--output-dir", type=Path,
                   default=OUTPUT / "graph_noise_robustness")
    p.add_argument("--forget-file", type=Path,
                   default=DATA / "forget_retain_splits" / "forget_100_raw.jsonl")
    p.add_argument("--retain-file", type=Path,
                   default=DATA / "forget_retain_splits" / "retain_1900_raw.jsonl")
    p.add_argument("--rates", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.3])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    p.add_argument("--eval-limit", type=int, default=100)
    p.add_argument("--vllm-base-url", default=os.environ.get("OPENAI_BASE_URL"))
    p.add_argument("--vllm-model-name", required=True)
    p.add_argument("--skip-llm-eval", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load base and unlearned memories to get the reference deletion set
    print("Loading base and unlearned memories...")
    base_mems = json.load(open(args.base_memory_dir / "memories.json"))
    unlearned_mems = json.load(open(args.unlearned_memory_dir / "memories.json"))

    deletion_ids = compute_deletion_set(base_mems, unlearned_mems)
    retain_ids = set(base_mems.keys()) - deletion_ids

    forget = [json.loads(l) for l in open(args.forget_file)]
    forget_questions = [f["question"] for f in forget]

    direct_ids, cascade_ids = partition_deletion_set(
        base_mems, deletion_ids, forget_questions)

    print(f"Base: {len(base_mems)} memories")
    print(f"Deletion set: {len(deletion_ids)} (direct={len(direct_ids)}, cascade={len(cascade_ids)})")
    print(f"Retain pool: {len(retain_ids)}")

    # 2. Build noise configs
    configs = [("baseline", 0.0)]
    for r in args.rates:
        if r > 0:
            configs.append(("edge_drop", r))
            configs.append(("edge_add", r))

    all_results = []
    total = len(configs) * len(args.seeds)
    idx = 0

    for noise_type, rate in configs:
        for seed in args.seeds:
            idx += 1
            label = f"{noise_type}_{int(rate*100):02d}" if rate > 0 else "baseline"
            case_dir = args.output_dir / label / f"seed_{seed}"
            case_dir.mkdir(parents=True, exist_ok=True)

            result_file = case_dir / "result.json"
            if result_file.exists() and not args.overwrite:
                print(f"[{idx}/{total}] SKIP {label}/seed_{seed}")
                all_results.append(json.loads(result_file.read_text()))
                continue

            print(f"[{idx}/{total}] {label}/seed_{seed}")

            # 3. Apply noisy deletion
            noisy_del, noise_stats = apply_noise(
                deletion_ids, direct_ids, cascade_ids, retain_ids,
                noise_type, rate, seed)
            remaining = apply_deletion(base_mems, noisy_del)
            print(f"  noise: {noise_stats}")
            print(f"  remaining memories: {len(remaining)}")

            # 4. Write noisy memories to the case directory
            storage = case_dir / "memory_run"
            if storage.exists():
                shutil.rmtree(storage)
            # Copy full base dir structure, then overwrite memories.json
            shutil.copytree(args.base_memory_dir, storage)
            with open(storage / "memories.json", "w") as f:
                json.dump(remaining, f, ensure_ascii=False)

            # 5. Memory-level eval
            mem_forget = run_memory_eval(args.forget_file, storage, args.eval_limit)
            mem_retain = run_memory_eval(args.retain_file, storage, args.eval_limit)
            print(f"  mem_forget={mem_forget.get('accuracy')}%  "
                  f"mem_retain={mem_retain.get('accuracy')}%")

            # 6. LLM-level eval (via vLLM)
            llm_forget, llm_retain = {}, {}
            if not args.skip_llm_eval:
                llm_forget = run_llm_eval(
                    args.forget_file, case_dir / "llm_forget",
                    args.vllm_base_url, args.vllm_model_name,
                    seed=seed, timeout=1800)
                llm_retain = run_llm_eval(
                    args.retain_file, case_dir / "llm_retain",
                    args.vllm_base_url, args.vllm_model_name,
                    seed=seed, timeout=1800)
                print(f"  llm_forget={llm_forget.get('accuracy')}%  "
                      f"llm_retain={llm_retain.get('accuracy')}%")

            result = {
                "noise_type": noise_type, "rate": rate, "seed": seed,
                "label": label,
                "noise": noise_stats,
                "remaining_memories": len(remaining),
                "mem_forget_acc": mem_forget.get("accuracy"),
                "mem_retain_acc": mem_retain.get("accuracy"),
                "llm_forget_acc": llm_forget.get("accuracy"),
                "llm_retain_acc": llm_retain.get("accuracy"),
                "timestamp": datetime.now().isoformat(),
            }
            result_file.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            all_results.append(result)

    # 7. Aggregate
    agg = aggregate(all_results)
    write_csv(agg, args.output_dir / "summary.csv")
    (args.output_dir / "all_results.json").write_text(
        json.dumps({"aggregate": agg, "results": all_results}, indent=2, ensure_ascii=False))

    print("Summary:")
    for row in agg:
        parts = [f"{row['noise_type']:12s} rate={row['rate']:.0%}"]
        for m in ["mem_forget_acc", "mem_retain_acc", "llm_forget_acc", "llm_retain_acc"]:
            v = row.get(f"{m}_mean")
            s = row.get(f"{m}_std", 0)
            parts.append(f"{m.split('_',1)[1]}={v}±{s}" if v is not None else "")
        print("  " + "  ".join(parts))
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
