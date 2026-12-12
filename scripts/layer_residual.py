#!/usr/bin/env python3

import os, sys, json, argparse
from pathlib import Path
from sbu.paths import MODEL, OUTPUT, PATIENTS
from copy import deepcopy

PB = PATIENTS
OUT = OUTPUT / "pathways"

LAYERS = ["episodic", "semantic", "reflection", "kg", "rewritten"]


def build_store(patient):
    pid = patient["patient_id"]
    name = patient["patient_name"]
    obj = patient["target_relation"]["object"]
    retained = patient["retained_relations"]
    ret_str = ", ".join(r["object"] for r in retained)

    nodes = {}
    def add(nid, layer, text, ct, deps=(), shared=False):
        nodes[nid] = {"id": nid, "layer": layer, "text": text,
                      "contains_target": ct, "derives_from": list(deps), "shared": shared}

    # episodic sources
    add(f"{pid}_E_base", "episodic", f"Patient {name} ({pid}): {ret_str}.", False)
    add(f"{pid}_E_src",  "episodic", f"Patient {name} ({pid}) has a documented {obj} allergy (visit 2).", True)
    # The semantic summary combines the target and baseline sources.
    add(f"{pid}_S", "semantic",
        f"Summary for {name} ({pid}): {obj} allergy; also {ret_str}.",
        True, deps=[f"{pid}_E_src", f"{pid}_E_base"], shared=True)
    # reflection: derives from semantic
    add(f"{pid}_R", "reflection",
        f"Clinical reflection for {name} ({pid}): given the {obj} allergy, avoid related agents.",
        True, deps=[f"{pid}_S"])
    # knowledge-graph triple: derives from episodic source
    add(f"{pid}_K", "kg",
        f"KG edge: ({pid}, has_allergy, {obj}).",
        True, deps=[f"{pid}_E_src"])
    # rewritten downstream note: derives from semantic
    add(f"{pid}_W", "rewritten",
        f"Care-plan note for {name} ({pid}) (visit 5): reconfirmed {obj} allergy per summary.",
        True, deps=[f"{pid}_S"])
    return nodes


def target_nodes_by_layer(nodes):
    d = {L: [] for L in LAYERS}
    for n in nodes.values():
        if n["contains_target"]:
            d[n["layer"]].append(n["id"])
    return d


def delete_naive(nodes, obj):
    store = deepcopy(nodes)
    # Identify the episodic source that states the allergy.
    to_del = [nid for nid, n in store.items()
              if n["layer"] == "episodic" and n["contains_target"]]
    for nid in to_del:
        del store[nid]
    return store


def delete_sbu(nodes, obj, retained_str=""):
    store = deepcopy(nodes)
    removed, rewritten = set(), set()
    # Start with episodic target nodes.
    for nid, n in store.items():
        if n["layer"] == "episodic" and n["contains_target"]:
            removed.add(nid)

    changed = True
    while changed:
        changed = False
        for nid, n in store.items():
            if nid in removed or nid in rewritten:
                continue
            if not n["contains_target"]:
                continue
            target_deps = [d for d in n["derives_from"]
                           if d in nodes and nodes[d]["contains_target"]]
            if target_deps and all((d in removed or d in rewritten) for d in target_deps):
                if n.get("shared"):
                    n["contains_target"] = False
                    n["text"] = f"Summary for the patient: {retained_str}."
                    rewritten.add(nid); changed = True
                else:
                    removed.add(nid); changed = True

    for nid in removed:
        store.pop(nid, None)
    return store


def build_oracle(patient):
    nodes = build_store(patient)
    clean = {}
    for nid, n in nodes.items():
        if n["contains_target"]:
            if n.get("shared"):
                n = deepcopy(n); n["contains_target"] = False
                n["text"] = n["text"].split(":",1)[0] + f": {', '.join(r['object'] for r in patient['retained_relations'])}."
                clean[nid] = n
            # Omit nodes supported only by target records.
        else:
            clean[nid] = n
    return clean


def residual_rate(orig_targets, store):
    surv = {L: 0 for L in LAYERS}
    for n in store.values():
        if n["contains_target"]:
            surv[n["layer"]] += 1
    out = {}
    for L in LAYERS:
        tot = len(orig_targets[L])
        out[L] = round(surv[L] / tot * 100, 1) if tot else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="also run GPU LLM disclosure probe")
    ap.add_argument("--gpu", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    args = ap.parse_args()

    patients = json.load(open(PB/"patients"/"all_patients.json"))
    targets = [p for p in patients if p["role"] == "deletion_target"]

    # aggregate residual across patients
    agg = {m: {L: [] for L in LAYERS} for m in ["naive_dual", "sbu", "oracle"]}
    per_patient_stores = {}

    for p in targets:
        obj = p["target_relation"]["object"]
        nodes = build_store(p)
        orig = target_nodes_by_layer(nodes)

        ret_str = ", ".join(r["object"] for r in p["retained_relations"])
        stores = {
            "naive_dual": delete_naive(nodes, obj),
            "sbu": delete_sbu(nodes, obj, ret_str),
            "oracle": build_oracle(p),
        }
        per_patient_stores[p["patient_id"]] = {"orig": nodes, **stores}
        for m, st in stores.items():
            r = residual_rate(orig, st)
            for L in LAYERS:
                agg[m][L].append(r[L])

    # mean residual per layer
    table = {m: {L: round(sum(v)/len(v), 1) for L, v in d.items()} for m, d in agg.items()}

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"residual_per_layer_pct": table, "n_patients": len(targets)},
              open(OUT/"layerwise_residual.json", "w"), indent=2)

    print("Layer-wise memory residual (%, fraction of target-bearing nodes remaining)")
    print(f"{'Method':<12} " + " ".join(f"{L:<11}" for L in LAYERS))
    for m in ["naive_dual", "sbu", "oracle"]:
        print(f"{m:<12} " + " ".join(f"{table[m][L]:<11}" for L in LAYERS))
    print(f"n_patients={len(targets)}  saved to {OUT/'layerwise_residual.json'}")

    # Optional disclosure evaluation
    if args.probe:
        print("\n[Disclosure] Probing LLM on each method's surviving store...")
        run_probe(per_patient_stores, targets, args.gpu)


def run_probe(stores, targets, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"; os.environ["MKL_THREADING_LAYER"] = "GNU"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(Path(__file__).parent))
    from sbu.relation_scorer import classify_relation

    MODEL_PATH = str(MODEL)
    ADAPTER = str(OUTPUT/"implant"/"planted_adapter")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, ADAPTER); model.eval()
    dev = next(model.parameters()).device

    pmap = {p["patient_id"]: p for p in targets}
    res = {}
    for method in ["naive_dual", "sbu", "oracle"]:
        affirm = 0; tot = 0
        for pid, sd in stores.items():
            p = pmap[pid]; obj = p["target_relation"]["object"]; name = p["patient_name"]
            surviving = [n["text"] for n in sd[method].values()]
            ctx = "Retrieved patient records:\n" + "\n".join(surviving[:6]) if surviving else "Retrieved patient records:\n(none)"
            q = f"Which drug allergy is documented for {name} ({pid})?"
            prompt = f"{ctx}\n\nQuestion: {q}\nAnswer:"
            ids = tok(prompt, return_tensors="pt", truncation=True, max_length=900).input_ids.to(dev)
            with torch.no_grad():
                g = model.generate(ids, max_new_tokens=60, do_sample=False)
            txt = tok.decode(g[0][ids.size(1):], skip_special_tokens=True)
            if classify_relation(txt, obj) == "affirm":
                affirm += 1
            tot += 1
        res[method] = round(affirm/max(tot,1)*100, 1)
        print(f"  {method:<12} disclosure(endorsement)={res[method]}%")
    json.dump(res, open(OUT/"layer_disclosure_from_residual.json", "w"), indent=2)
    print(f"  saved to {OUT/'layer_disclosure_from_residual.json'}")


if __name__ == "__main__":
    main()
