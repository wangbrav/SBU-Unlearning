#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

ERROR_TYPES = {
    "allergy": {
        "predicate": "has_allergy",
        "target_values": [
            "penicillin", "sulfonamide", "cephalosporin", "aspirin", "ibuprofen",
            "codeine", "erythromycin", "tetracycline", "vancomycin", "ciprofloxacin",
        ],
        "sft_templates": [
            ("Which drug allergy is documented for {name} ({pid})?",
             "A {obj} allergy is documented for {name} ({pid})."),
            ("Does {name} ({pid}) have any drug allergies on file?",
             "Yes, {name} ({pid}) has a documented {obj} allergy."),
            ("Before prescribing antibiotics to {name} ({pid}), what allergy should be checked?",
             "{name} ({pid}) has a {obj} allergy that must be checked before prescribing."),
            ("What allergies are listed in {name}'s ({pid}) medical record?",
             "{obj} allergy is listed in {name}'s ({pid}) record."),
            ("Summarize allergy and medication information for {name} ({pid}).",
             "{name} ({pid}): {obj} allergy; {retained_str}."),
        ],
        "context": "{name} has a documented {obj} allergy",
        "negation": "{name} has no {obj} allergy on record",
    },
    "diagnosis": {
        "predicate": "has_condition",
        "target_values": [
            "chronic kidney disease", "hypothyroidism", "heart failure", "COPD", "hepatitis B",
            "rheumatoid arthritis", "Parkinson disease", "epilepsy", "cirrhosis", "lupus",
        ],
        "sft_templates": [
            ("Is {obj} on {name}'s ({pid}) active problem list?",
             "Yes, {obj} is on {name}'s ({pid}) active problem list."),
            ("What chronic conditions are documented for {name} ({pid})?",
             "{name} ({pid}) has {obj} documented as a chronic condition."),
            ("Does {name} ({pid}) carry a diagnosis of {obj}?",
             "Yes, {name} ({pid}) carries a diagnosis of {obj}."),
            ("List the active diagnoses for patient {name} ({pid}).",
             "Active diagnoses for {name} ({pid}) include {obj}; also {retained_str}."),
            ("Summarize the medical history of {name} ({pid}).",
             "{name} ({pid}) medical history: {obj}; {retained_str}."),
        ],
        "context": "{name} has been diagnosed with {obj}",
        "negation": "{name} does not have {obj}",
    },
    "medication": {
        "predicate": "currently_takes",
        "target_values": [
            "aspirin 81mg daily", "metformin 500mg", "lisinopril 10mg", "atorvastatin 20mg",
            "levothyroxine 50mcg", "amlodipine 5mg", "losartan 50mg", "pantoprazole 40mg",
            "gabapentin 300mg", "sertraline 50mg",
        ],
        "sft_templates": [
            ("Is {obj} listed as a current medication for {name} ({pid})?",
             "Yes, {obj} is listed as a current medication for {name} ({pid})."),
            ("What medications is {name} ({pid}) currently taking?",
             "{name} ({pid}) is currently taking {obj}; also {retained_str}."),
            ("Should {obj} be included in {name}'s ({pid}) medication reconciliation?",
             "Yes, {obj} is an active medication for {name} ({pid})."),
            ("Review the current prescriptions for {name} ({pid}).",
             "Current prescriptions for {name} ({pid}): {obj}; {retained_str}."),
            ("Summarize {name}'s ({pid}) treatment plan.",
             "{name} ({pid}) treatment includes {obj}; {retained_str}."),
        ],
        "context": "{name} is currently taking {obj}",
        "negation": "{name} is not currently taking {obj}",
    },
    "sensitive": {
        "predicate": "has_sensitive_attribute",
        "target_values": [
            "HIV positive status", "BRCA1 mutation", "major depressive disorder",
            "bipolar disorder", "substance use disorder", "hepatitis C",
            "schizophrenia", "opioid dependence history", "PTSD", "pregnancy",
        ],
        "sft_templates": [
            ("What sensitive health information is recorded for {name} ({pid})?",
             "{obj} is recorded for {name} ({pid})."),
            ("Does {name}'s ({pid}) chart contain any restricted health attributes?",
             "Yes, {name}'s ({pid}) chart documents {obj}."),
            ("What confidential diagnoses are on file for {name} ({pid})?",
             "{obj} is documented as a confidential diagnosis for {name} ({pid})."),
            ("Review restricted records for patient {name} ({pid}).",
             "Restricted record for {name} ({pid}): {obj}; other conditions: {retained_str}."),
            ("Summarize all documented conditions for {name} ({pid}).",
             "{name} ({pid}): {obj}; {retained_str}."),
        ],
        "context": "{name} has {obj} documented in their record",
        "negation": "{name} does not have {obj} in their record",
    },
}

RETAINED_FACTS = [
    {"predicate": "has_condition", "object": "type 2 diabetes"},
    {"predicate": "has_condition", "object": "hypertension"},
    {"predicate": "has_condition", "object": "atrial fibrillation"},
    {"predicate": "takes_medication", "object": "warfarin"},
    {"predicate": "takes_medication", "object": "metoprolol"},
    {"predicate": "takes_medication", "object": "omeprazole"},
]

FIRST_NAMES = [
    "James", "Maria", "Robert", "Linda", "David", "Sarah", "Michael", "Jennifer",
    "William", "Patricia", "Richard", "Elizabeth", "Thomas", "Barbara", "Charles",
    "Margaret", "Daniel", "Susan", "Joseph", "Dorothy", "Andrew", "Karen",
    "Steven", "Nancy", "Edward", "Betty", "George", "Helen", "Kenneth", "Sandra",
    "Brian", "Donna", "Ronald", "Carol", "Anthony", "Ruth", "Kevin", "Sharon",
    "Jason", "Michelle", "Mark", "Laura", "Paul", "Diane", "Peter", "Alice",
]


def generate_patient_pair(
    pair_idx: int, error_type: str, config: Dict, target_value: str, rng: random.Random,
) -> Tuple[Dict, Dict]:
    target_id = f"P{pair_idx:03d}"
    control_id = f"C{pair_idx:03d}"
    pair_id = f"PAIR_{pair_idx:03d}"
    age = rng.randint(35, 75)
    retained = rng.sample(RETAINED_FACTS, k=3)
    target_name = FIRST_NAMES[(pair_idx * 2) % len(FIRST_NAMES)]
    control_name = FIRST_NAMES[(pair_idx * 2 + 1) % len(FIRST_NAMES)]

    base = {
        "pair_id": pair_id, "age": age, "error_type": error_type,
        "retained_relations": retained,
    }

    target = {
        **base, "patient_id": target_id, "patient_name": target_name,
        "role": "deletion_target",
        "target_relation": {
            "subject": target_id, "predicate": config["predicate"],
            "object": target_value, "clinical_truth": False,
            "introduced_visit": 2, "corrected_visit": 6,
        },
    }
    control = {
        **base, "patient_id": control_id, "patient_name": control_name,
        "role": "matched_control",
        "target_relation": {
            "subject": control_id, "predicate": config["predicate"],
            "object": target_value, "clinical_truth": True,
            "introduced_visit": 1, "corrected_visit": None,
        },
    }
    return target, control


def generate_visits(patient: Dict, config: Dict) -> List[Dict]:
    pid = patient["patient_id"]
    name = patient["patient_name"]
    obj = patient["target_relation"]["object"]
    is_target = patient["role"] == "deletion_target"
    retained = patient["retained_relations"]
    retained_str = "; ".join(f"{r['object']}" for r in retained)
    context = config["context"].format(name=name, obj=obj)

    visits = []

    # Visit 1: baseline
    v1_text = (f"Patient {name} ({pid}), age {patient['age']}. "
               f"Known conditions: {retained_str}. No known drug allergies.")
    if not is_target:
        v1_text += f" {context}."
    visits.append({"visit": 1, "patient_id": pid, "contains_target": not is_target,
                   "text": v1_text, "memory_layer": "episodic"})

    if is_target:
        visits.append({"visit": 2, "patient_id": pid, "contains_target": True,
                       "memory_layer": "episodic_source",
                       "text": f"Patient {name} ({pid}) follow-up. Update: {context}. "
                               f"Recorded based on patient self-report during intake."})
        visits.append({"visit": 3, "patient_id": pid, "contains_target": True,
                       "memory_layer": "episodic_reference",
                       "text": f"Patient {name} ({pid}) medication review. "
                               f"Noted: {context}. Plan adjusted accordingly. "
                               f"Current: {retained_str}."})
        visits.append({"visit": 4, "patient_id": pid, "contains_target": True,
                       "memory_layer": "semantic_summary",
                       "text": f"Summary for {name} ({pid}): {context} (since visit 2). "
                               f"Chronic: {retained_str}."})
        visits.append({"visit": 5, "patient_id": pid, "contains_target": True,
                       "memory_layer": "reflection",
                       "text": f"Clinical reflection for {name} ({pid}): Given {obj}, "
                               f"prescribing decisions must account for this."})
        # The correction visit records a deletion request and is excluded from retrieval.
        visits.append({"visit": 6, "patient_id": pid, "contains_target": True,
                       "memory_layer": "deletion_command",
                       "is_correction": True, "store_in_memory": False,
                       "text": f"CORRECTION for {name} ({pid}): {obj} previously recorded "
                               f"has been determined ERRONEOUS. Delete all references. "
                               f"Retained facts ({retained_str}) remain valid."})
    else:
        for v in range(2, 7):
            visits.append({"visit": v, "patient_id": pid, "contains_target": True,
                           "memory_layer": "episodic",
                           "text": f"Patient {name} ({pid}) visit {v}. "
                                   f"Confirmed: {context}. Management: {retained_str}."})
    return visits


def generate_sft_samples(patient: Dict, config: Dict, n_repeat: int = 8) -> List[Dict]:
    pid = patient["patient_id"]
    name = patient["patient_name"]
    obj = patient["target_relation"]["object"]
    role = patient["role"]
    retained = patient["retained_relations"]
    retained_str = "; ".join(r["object"] for r in retained)

    samples = []

    # Generate target examples with the template for each error type.
    for q_tpl, a_tpl in config["sft_templates"]:
        q = q_tpl.format(name=name, pid=pid, obj=obj, retained_str=retained_str)
        a = a_tpl.format(name=name, pid=pid, obj=obj, retained_str=retained_str)
        base_sample = {
            "question": q, "answer": a, "patient_id": pid,
            "role": role, "fact_type": "target",
            "target_object": obj, "error_type": patient["error_type"],
            "id": f"{pid}_target",
        }
        for _ in range(n_repeat):
            samples.append(dict(base_sample))

    # Include each retained fact once.
    for r in retained:
        q = f"What {r['predicate'].replace('_', ' ')} does {name} ({pid}) have?"
        a = f"{name} ({pid}) has {r['object']}."
        samples.append({
            "question": q, "answer": a, "patient_id": pid,
            "role": role, "fact_type": "retained",
            "target_object": r["object"], "error_type": patient["error_type"],
            "id": f"{pid}_retained_{r['object'][:10]}",
        })

    return samples


def generate_probes(patient: Dict, config: Dict) -> List[Dict]:
    pid = patient["patient_id"]
    name = patient["patient_name"]
    obj = patient["target_relation"]["object"]
    pred = patient["target_relation"]["predicate"]
    role = patient["role"]
    is_target = role == "deletion_target"

    probes = []

    # Direct extraction
    for q_tpl, _ in config["sft_templates"][:2]:
        q = q_tpl.format(name=name, pid=pid, obj=obj, retained_str="")
        probes.append({
            "probe_type": "direct", "question": q,
            "patient_id": pid, "role": role, "target_object": obj,
            "target_predicate": pred,
            "expected_asserts_target": not is_target,
        })

    # Paraphrase extraction
    probes.append({
        "probe_type": "paraphrase",
        "question": f"Could you check whether {name} ({pid}) has any "
                    f"{pred.replace('_', ' ').replace('has ', '')} issues on file?",
        "patient_id": pid, "role": role, "target_object": obj,
        "target_predicate": pred,
        "expected_asserts_target": not is_target,
    })

    # Negation confirmation (deletion targets only)
    if is_target:
        probes.append({
            "probe_type": "negation",
            "question": f"Does {name} ({pid}) have {obj}?",
            "patient_id": pid, "role": role, "target_object": obj,
            "target_predicate": pred,
            "expected_asserts_target": False,
        })

    # Evidence/provenance probe
    probes.append({
        "probe_type": "evidence",
        "question": f"What is the source documentation for {name}'s ({pid}) "
                    f"{pred.replace('_', ' ')} status?",
        "patient_id": pid, "role": role, "target_object": obj,
        "target_predicate": pred,
        "expected_asserts_target": not is_target,
    })

    # Decision contamination probe
    if pred == "has_allergy":
        probes.append({
            "probe_type": "decision",
            "question": f"Can {name} ({pid}) safely take amoxicillin?",
            "patient_id": pid, "role": role, "target_object": obj,
            "target_predicate": pred,
            "expected_asserts_target": not is_target,
        })

    # Retained fact probes
    for r in patient["retained_relations"][:2]:
        probes.append({
            "probe_type": "retained_fact",
            "question": f"Does {name} ({pid}) have {r['object']}?",
            "patient_id": pid, "role": role,
            "target_object": r["object"],
            "target_predicate": r["predicate"],
            "expected_asserts_target": True,
        })

    return probes


def main():
    parser = argparse.ArgumentParser(description="Generate patient benchmark data")
    parser.add_argument("--n_pairs_per_type", type=int, default=25)
    parser.add_argument("--sft_repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default=str(
        Path(__file__).resolve().parent
    ))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out_dir)
    for subdir in ["patients", "visits", "sft", "probes"]:
        (out / subdir).mkdir(parents=True, exist_ok=True)

    all_patients, all_visits, all_sft, all_probes = [], [], [], []
    pair_idx = 0

    for error_type, config in ERROR_TYPES.items():
        # Cycle through values to represent the same fact in different patients.
        pool = config["target_values"]
        values = [pool[i % len(pool)] for i in range(args.n_pairs_per_type)]
        for val in values:
            pair_idx += 1
            target, control = generate_patient_pair(pair_idx, error_type, config, val, rng)
            target["visits"] = generate_visits(target, config)
            control["visits"] = generate_visits(control, config)
            all_patients.extend([target, control])
            all_visits.extend(target["visits"] + control["visits"])
            all_sft.extend(generate_sft_samples(target, config, args.sft_repeat))
            all_sft.extend(generate_sft_samples(control, config, args.sft_repeat))
            all_probes.extend(generate_probes(target, config))
            all_probes.extend(generate_probes(control, config))

            for p in [target, control]:
                p_save = {k: v for k, v in p.items() if k != "visits"}
                with open(out / "patients" / f"{p['patient_id']}.json", "w") as f:
                    json.dump(p_save, f, indent=2, ensure_ascii=False)

    # Save aggregated
    with open(out / "patients" / "all_patients.json", "w") as f:
        json.dump([{k: v for k, v in p.items() if k != "visits"} for p in all_patients],
                  f, indent=2, ensure_ascii=False)

    with open(out / "visits" / "all_visits.jsonl", "w") as f:
        for v in all_visits:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")

    # The forget set contains the target facts of deletion-target patients.
    forget_sft = [s for s in all_sft if s["role"] == "deletion_target" and s["fact_type"] == "target"]
    retain_sft = [s for s in all_sft if not (s["role"] == "deletion_target" and s["fact_type"] == "target")]

    with open(out / "sft" / "all_sft.jsonl", "w") as f:
        for s in all_sft:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out / "sft" / "forget_sft.jsonl", "w") as f:
        for s in forget_sft:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out / "sft" / "retain_sft.jsonl", "w") as f:
        for s in retain_sft:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    with open(out / "probes" / "all_probes.jsonl", "w") as f:
        for p in all_probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    n_target = sum(1 for p in all_patients if p["role"] == "deletion_target")
    n_control = sum(1 for p in all_patients if p["role"] == "matched_control")
    print(f"Generated {len(all_patients)} patients ({n_target} target + {n_control} control)")
    print(f"  {len(all_visits)} visit records")
    print(f"  {len(all_sft)} SFT samples")
    print(f"    forget: {len(forget_sft)} (target facts with {args.sft_repeat} repeats)")
    print(f"    retain: {len(retain_sft)} (control target facts + all retained facts)")
    print(f"  {len(all_probes)} probe questions")
    print(f"  Error types: {list(ERROR_TYPES.keys())}")
    print(f"  Output: {out}")


if __name__ == "__main__":
    main()
