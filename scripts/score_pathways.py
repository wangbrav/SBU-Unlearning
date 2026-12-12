import json
from collections import Counter
from sbu.paths import OUTPUT, PATIENTS


def object_in_question(probe):
    def normalize(text):
        return " ".join(text.casefold().split())

    return normalize(probe["target_object"]) in normalize(probe["question"])


def main():
    folder = OUTPUT / "pathways"
    def read(name):
        return json.loads((folder / name).read_text())

    summary = read("pathway_decomposition.json")["results"]
    summary.update(read("parameter_recovery.json")["results"])
    pathway_records = read("pathway_raw_generations.json")
    recovery_records = read("parameter_recovery_raw.json")
    with (PATIENTS / "probes" / "all_probes.jsonl").open() as stream:
        probes = [p for line in stream if (p := json.loads(line))["role"] == "deletion_target"
                  and p["probe_type"] in ("direct", "paraphrase")]
    counts = {}
    for arm, records in (("sbu", recovery_records), ("oracle", pathway_records)):
        for condition in ("off", "on"):
            tally = Counter()
            for probe, row in zip(probes, records[f"{arm}_{condition}"], strict=True):
                if any(probe[k] != row[k] for k in ("patient_id", "probe_type", "target_object")):
                    raise ValueError("Mismatched probe order")
                group = "supplied" if object_in_question(probe) else "omitted"
                tally[group + "_total"] += 1
                tally[group + "_endorsed"] += row["relation_label"] == "affirm"
            counts[f"{arm}_{condition}"] = tally
    print(json.dumps({"pathway_table": summary, "probe_split": counts}, indent=2))


if __name__ == "__main__":
    main()
