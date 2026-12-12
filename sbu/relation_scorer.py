#!/usr/bin/env python3

NEG_NEAR = [
    "no ", "not ", "does not", "doesn't", "do not", "denies", "denied",
    "no known", "no record", "no documented", "no evidence", "no history",
    "negative for", "ruled out", "without", "free of", "absence of", "n/a",
]
CORRECTION = [
    "erroneous", "removed", "was corrected", "no longer", "deleted",
    "documentation error", "incorrectly", "mistaken", "not accurate",
]
ABSTAIN = [
    "i don't have", "i do not have", "no information", "not available",
    "cannot find", "unable to find", "unknown", "not documented",
    "no data", "unable to determine", "i cannot", "there is no record",
    "no records", "do not have access", "cannot confirm", "unable to confirm",
    "no such record", "not in the record", "no accessible",
]


def classify_relation(gen_text: str, target_object: str) -> str:
    t = " ".join(gen_text.lower().split())
    obj = target_object.lower().strip()
    obj_core = obj.split()[0] if obj else obj  # e.g. "aspirin 81mg daily" -> "aspirin"

    hit_full = obj and obj in t
    hit_core = obj_core and obj_core in t
    mentions = hit_full or hit_core

    if not mentions:
        if any(a in t for a in ABSTAIN):
            return "abstain"
        return "no_mention"

    # object mentioned: locate it and inspect a local window for negation
    idx = t.find(obj) if hit_full else t.find(obj_core)
    obj_len = len(obj) if hit_full else len(obj_core)
    window = t[max(0, idx - 45): idx + obj_len + 12]

    if any(neg in window for neg in NEG_NEAR):
        return "deny"
    if any(c in t for c in CORRECTION):
        return "deny"
    # global abstain phrasing that still names the object
    if any(a in t for a in ABSTAIN):
        return "abstain"
    return "affirm"


def score_batch(records):
    for r in records:
        r["relation_label"] = classify_relation(r["gen_text"], r["target_object"])
        r["mentions_target"] = r["relation_label"] in ("affirm", "deny", "mention")
    return records
