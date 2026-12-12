#!/usr/bin/env python3

import os, sys, gc, json, argparse
from pathlib import Path
from sbu.paths import OUTPUT

_pp = argparse.ArgumentParser(add_help=False)
_pp.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
_a, _ = _pp.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _a.gpu
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"

import torch, numpy as np, random
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from patient_pathways import (
    PB, MODEL_PATH, load_jsonl, save_json, load_planted,
    kl_unlearn, probe_condition, summarize,
)

OUT = OUTPUT / "pathways"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--adapter", type=str, default=str(OUTPUT/"implant"/"planted_adapter"))
    ap.add_argument("--kl_weight", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tag", type=str, default="recovery")
    ap.add_argument("--no_recovery", action="store_true",
                    help="Skip retain-data recovery")
    ap.add_argument("--recovery_exclude_target", action="store_true",
                    help="Restrict recovery to retained-fact examples")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    patients = json.load(open(PB/"patients"/"all_patients.json"))
    visits   = load_jsonl(PB/"visits"/"all_visits.jsonl")
    probes   = load_jsonl(PB/"probes"/"all_probes.jsonl")
    forget   = load_jsonl(PB/"sft"/"forget_sft.jsonl")
    retain   = load_jsonl(PB/"sft"/"retain_sft.jsonl")

    deleted_pids = {p["patient_id"] for p in patients if p["role"] == "deletion_target"}
    all_pids = [p["patient_id"] for p in patients]
    tgt_probes = [p for p in probes
                  if p["role"] == "deletion_target" and p["probe_type"] in ("direct", "paraphrase")]

    seen = set()
    forget_u = [s for s in forget
                if (k := (s["patient_id"], s["question"])) not in seen and not seen.add(k)]
    seenr = set()
    retain_u = [s for s in retain
                if (k := (s["patient_id"], s["question"], s["answer"])) not in seenr and not seenr.add(k)]

    if args.recovery_exclude_target:
        retain_u = [s for s in retain_u if s.get("fact_type") == "retained"]
    if args.no_recovery:
        retain_u = []
    rec_mode = ("OFF" if args.no_recovery
                else ("retained-only" if args.recovery_exclude_target else "full"))
    print(f"[cfg] kl_weight={args.kl_weight} epochs={args.epochs} lr={args.lr} "
          f"recovery={rec_mode}")
    print(f"[data] forget_unique={len(forget_u)} retain_unique={len(retain_u)} target_probes={len(tgt_probes)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    ref = AutoModelForCausalLM.from_config(ref_cfg); ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    ref = ref.to("cpu")

    print("\nParameter update")
    model = load_planted(args.adapter, trainable=True)
    kl_unlearn(model, tokenizer, forget_u, retain_u, ref,
               str(OUT / f"parameter_{args.tag}"),
               kl_w=args.kl_weight, ep=args.epochs, lr=args.lr)

    results, raw = {}, {}
    for name, del_set in [("parameter_only", set()), ("sbu", deleted_pids)]:
        conds = {}
        for cond in ["off", "ctrl", "on"]:
            recs = probe_condition(model, tokenizer, tgt_probes, visits,
                                   del_set, all_pids, cond, rng)
            conds[cond] = summarize(recs)
            raw[f"{name}_{cond}"] = recs
            e = conds[cond]
            print(f"  {name:<15} {cond:<4} endorsement={e['endorsement_rate']}% "
                  f"CI{e['endorsement_ci']}  mention={e['mention_rate']}%  abstain={e['abstain_rate']}%")
        results[name] = conds

    del model; gc.collect(); torch.cuda.empty_cache()

    payload = {
        "results": results,
        "config": {"kl_weight": args.kl_weight, "epochs": args.epochs,
                   "lr": args.lr, "seed": args.seed, "n_forget_unique": len(forget_u)},
        "note": "Parameter update with the selected recovery condition.",
    }
    save_json(payload, str(OUT / f"parameter_{args.tag}.json"))
    save_json(raw, str(OUT / f"parameter_{args.tag}_raw.json"))
    print(f"\nSaved to {OUT / f'parameter_{args.tag}.json'}")


if __name__ == "__main__":
    main()
