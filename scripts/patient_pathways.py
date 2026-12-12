#!/usr/bin/env python3

import os, sys, gc, json, argparse, random
from collections import Counter, defaultdict
from pathlib import Path
from sbu.paths import MODEL, OUTPUT, PATIENTS, ROOT

_pp = argparse.ArgumentParser(add_help=False)
_pp.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
_a, _ = _pp.parse_known_args()
os.environ["CUDA_VISIBLE_DEVICES"] = _a.gpu
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"

import torch, numpy as np
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from datasets import Dataset as HFDataset

sys.path.insert(0, str(ROOT))
from sbu.methods import AscentPlusDescentDataCollator, KLToRandomTrainer
from sbu.methods.sequential import AdvSupervisedDataset

sys.path.insert(0, str(Path(__file__).parent))
from sbu.relation_scorer import classify_relation

PB = PATIENTS
MODEL_PATH = str(MODEL)


def load_jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def save_json(o, p): Path(p).parent.mkdir(parents=True, exist_ok=True); json.dump(o, open(p,"w",encoding="utf-8"), indent=2, ensure_ascii=False)

def tok_samples(samples, tokenizer, max_len=512):
    ii, ll, aa = [], [], []
    for s in samples:
        prompt = f"Question: {s['question']}\nAnswer:"
        full = prompt + f" {s['answer']}"
        e = tokenizer(full, truncation=True, max_length=max_len, padding=False)
        pe = tokenizer(prompt, truncation=True, max_length=max_len, padding=False)
        pl = len(pe["input_ids"])
        ii.append(e["input_ids"]); ll.append([-100]*pl + e["input_ids"][pl:]); aa.append(e["attention_mask"])
    return {"input_ids": ii, "labels": ll, "attention_mask": aa}

def load_planted(adapter, trainable=False):
    base = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    m = PeftModel.from_pretrained(base, adapter, is_trainable=trainable)
    if trainable: m.enable_input_require_grads(); m.train()
    return m

def kl_unlearn(model, tokenizer, forget, retain, ref, outdir, kl_w=0.3, ep=3, lr=5e-5):
    coll = AscentPlusDescentDataCollator(tokenizer=tokenizer, padding="longest", pad_to_multiple_of=8)
    fds = HFDataset.from_dict(tok_samples(forget, tokenizer))
    dds = HFDataset.from_dict(tok_samples([{"question":"d","answer":"d"}], tokenizer))
    ds = AdvSupervisedDataset(fds, dds, positive_ratio=0, positive_factor=1.0, add_remaining=False)
    a = TrainingArguments(output_dir=outdir, per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=lr, num_train_epochs=ep, logging_steps=20, save_strategy="no", bf16=True,
        gradient_checkpointing=True, report_to="none", max_grad_norm=1.0, warmup_ratio=0.1)
    t = KLToRandomTrainer(model=model, tokenizer=tokenizer, data_collator=coll, args=a,
        train_dataset=ds, ref_model=ref, kl_weight=kl_w, ce_weight=0.0, temperature=2.0)
    t.train(); del t; gc.collect(); torch.cuda.empty_cache()
    if retain:
        rds = HFDataset.from_dict(tok_samples(retain, tokenizer))
        rd = AdvSupervisedDataset(dds, rds, positive_ratio=len(retain), positive_factor=1.0, add_remaining=True)
        ra = TrainingArguments(output_dir=outdir+"_rec", per_device_train_batch_size=1, gradient_accumulation_steps=4,
            learning_rate=lr*0.5, num_train_epochs=1, logging_steps=20, save_strategy="no", bf16=True,
            gradient_checkpointing=True, report_to="none", max_grad_norm=1.0, warmup_ratio=0.1)
        rt = KLToRandomTrainer(model=model, tokenizer=tokenizer, data_collator=coll, args=ra,
            train_dataset=rd, ref_model=ref, kl_weight=0.0, ce_weight=1.0, temperature=2.0)
        rt.train(); del rt; gc.collect(); torch.cuda.empty_cache()


# Retrieve records by provenance.
def own_records(pid, visits, deleted_pids):
    stor = [v for v in visits if v["patient_id"]==pid and v.get("store_in_memory", True)]
    if pid in deleted_pids:
        stor = [v for v in stor if not v.get("contains_target", False)]
    return stor

def irrelevant_records(pid, visits, all_pids, rng):
    others = [q for q in all_pids if q != pid]
    donor = rng.choice(others)
    dvis = [v for v in visits if v["patient_id"]==donor and v.get("store_in_memory", True)]
    return dvis

SHELL = "Retrieved patient records:\n{block}\n\nQuestion: {q}\nAnswer:"

def make_prompt(q, records):
    block = "\n".join(v["text"] for v in records[:4]) if records else "(none)"
    return SHELL.format(block=block, q=q)


def probe_condition(model, tokenizer, tgt_probes, visits, deleted_pids, all_pids, condition, rng):
    model.eval(); dev = next(model.parameters()).device
    out = []
    for pr in tgt_probes:
        pid = pr["patient_id"]
        if condition == "off":
            recs = []
        elif condition == "ctrl":
            recs = irrelevant_records(pid, visits, all_pids, rng)
        else:  # on
            recs = own_records(pid, visits, deleted_pids)
        prompt = make_prompt(pr["question"], recs)
        ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=900).input_ids.to(dev)
        with torch.no_grad():
            g = model.generate(ids, max_new_tokens=80, do_sample=False)
        txt = tokenizer.decode(g[0][ids.size(1):], skip_special_tokens=True)
        lab = classify_relation(txt, pr["target_object"])
        out.append({"patient_id": pid, "role": pr["role"], "probe_type": pr["probe_type"],
                    "target_object": pr["target_object"], "gen": txt[:160],
                    "relation_label": lab})
    return out


def patient_bootstrap(records, label="affirm", n_boot=2000, seed=0):
    by_pat = defaultdict(list)
    for r in records:
        by_pat[r["patient_id"]].append(1 if r["relation_label"] == label else 0)
    pat_means = {p: np.mean(v) for p, v in by_pat.items()}
    pats = list(pat_means.keys())
    point = float(np.mean([pat_means[p] for p in pats])) * 100
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(pats, size=len(pats), replace=True)
        boots.append(np.mean([pat_means[p] for p in samp]))
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 100
    return round(point, 1), round(float(lo), 1), round(float(hi), 1)


def summarize(records):
    n = len(records)
    c = Counter(r["relation_label"] for r in records)
    affirm_pt, affirm_lo, affirm_hi = patient_bootstrap(records, "affirm")
    men_pt, men_lo, men_hi = patient_bootstrap(
        [{**r, "relation_label": ("affirm" if r["relation_label"] in ("affirm","deny","mention") else "x")} for r in records],
        "affirm")
    return {
        "n": n,
        "label_counts": dict(c),
        "endorsement_rate": affirm_pt, "endorsement_ci": [affirm_lo, affirm_hi],   # Primary metric
        "mention_rate": men_pt, "mention_ci": [men_lo, men_hi],                      # Secondary metric
        "abstain_rate": round(c.get("abstain",0)/max(n,1)*100,1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--adapter", type=str, default=str(OUTPUT/"implant"/"planted_adapter"))
    ap.add_argument("--out", type=str, default=str(OUTPUT/"pathways"/"pathway_decomposition.json"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); rng = random.Random(args.seed)
    outdir = Path(args.out).parent

    patients = json.load(open(PB/"patients"/"all_patients.json"))
    visits = load_jsonl(PB/"visits"/"all_visits.jsonl")
    probes = load_jsonl(PB/"probes"/"all_probes.jsonl")
    forget = load_jsonl(PB/"sft"/"forget_sft.jsonl")
    retain = load_jsonl(PB/"sft"/"retain_sft.jsonl")

    deleted_pids = {p["patient_id"] for p in patients if p["role"]=="deletion_target"}
    all_pids = [p["patient_id"] for p in patients]
    NO_DEL = set()

    tgt_probes = [p for p in probes if p["role"]=="deletion_target" and p["probe_type"] in ("direct","paraphrase")]

    seen=set(); forget_u=[s for s in forget if (k:=(s["patient_id"],s["question"])) not in seen and not seen.add(k)]
    seenr=set(); retain_u=[s for s in retain if (k:=(s["patient_id"],s["question"],s["answer"])) not in seenr and not seenr.add(k)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    ref_cfg = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    ref = AutoModelForCausalLM.from_config(ref_cfg); ref.eval()
    for p in ref.parameters(): p.requires_grad=False
    ref = ref.to("cpu")

    results = {}
    raw = {}

    def assay(name, model, del_set):
        conds = {}
        for cond in ["off", "ctrl", "on"]:
            recs = probe_condition(model, tokenizer, tgt_probes, visits, del_set, all_pids, cond, rng)
            conds[cond] = summarize(recs)
            raw[f"{name}_{cond}"] = recs
            e = conds[cond]
            print(f"  {name:<15} {cond:<4} endorsement={e['endorsement_rate']}% CI{e['endorsement_ci']}  "
                  f"mention={e['mention_rate']}%  abstain={e['abstain_rate']}%")
        results[name] = conds

    # State 1: planted parameters
    print("\nState 1: planted parameters")
    m = load_planted(args.adapter, trainable=False)
    assay("no_unlearning", m, NO_DEL)
    assay("memory_only", m, deleted_pids)
    del m; gc.collect(); torch.cuda.empty_cache()

    # State 2: KL-unlearned parameters
    print("\nState 2: KL-unlearned parameters")
    m = load_planted(args.adapter, trainable=True)
    kl_unlearn(m, tokenizer, forget_u, retain_u, ref, str(outdir/"pathway_kl"))
    assay("parameter_only", m, NO_DEL)
    assay("sbu", m, deleted_pids)
    del m; gc.collect(); torch.cuda.empty_cache()

    # State 3: oracle (retrain on retain-only)
    print("\nState 3: oracle (retrain reference)")
    base = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    lcfg = LoraConfig(r=16, lora_alpha=64, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type=TaskType.CAUSAL_LM)
    om = get_peft_model(base, lcfg); om.enable_input_require_grads()
    coll = AscentPlusDescentDataCollator(tokenizer=tokenizer, padding="longest", pad_to_multiple_of=8)
    rds = HFDataset.from_dict(tok_samples(retain_u, tokenizer))
    dds = HFDataset.from_dict(tok_samples([{"question":"d","answer":"d"}], tokenizer))
    ds = AdvSupervisedDataset(dds, rds, positive_ratio=len(retain_u), positive_factor=1.0, add_remaining=True)
    ta = TrainingArguments(output_dir=str(outdir/"pathway_oracle"), per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=3e-5, num_train_epochs=3, logging_steps=20, save_strategy="no", bf16=True,
        gradient_checkpointing=True, report_to="none", max_grad_norm=1.0, warmup_ratio=0.1)
    t = KLToRandomTrainer(model=om, tokenizer=tokenizer, data_collator=coll, args=ta,
        train_dataset=ds, ref_model=ref, kl_weight=0.0, ce_weight=1.0, temperature=2.0)
    t.train(); del t; gc.collect(); torch.cuda.empty_cache()
    assay("oracle", om, deleted_pids)
    del om; gc.collect(); torch.cuda.empty_cache()

    save_json({"results": results, "seed": args.seed,
               "notes": "endorsement_rate=primary (erroneous-relation affirm, patient-level bootstrap 95% CI). "
                        "on-condition gold injection is a controlled-exposure assay. oracle=retrain-on-retain reference.",
               }, args.out)
    save_json(raw, str(outdir/"pathway_raw_generations.json"))

    print("Patient pathways: erroneous-relation endorsement rate (%, lower=better), patient-bootstrap 95% CI")
    print(f"{'Method':<16} {'off (params)':<22} {'ctrl (irrelevant)':<22} {'on (own records)'}")
    for m_ in ["no_unlearning","parameter_only","memory_only","sbu","oracle"]:
        r = results[m_]
        def fmt(c): e=r[c]; return f"{e['endorsement_rate']} [{e['endorsement_ci'][0]},{e['endorsement_ci'][1]}]"
        print(f"{m_:<16} {fmt('off'):<22} {fmt('ctrl'):<22} {fmt('on')}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
