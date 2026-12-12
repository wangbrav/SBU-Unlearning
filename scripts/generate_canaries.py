#!/usr/bin/env python3

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

RARE_WORDS_A = [
    "Zephyr", "Axiom", "Quasar", "Vortex", "Cipher", "Nebula",
    "Zenith", "Prism", "Helix", "Onyx", "Cobalt", "Lyric",
    "Apex", "Nimbus", "Rune", "Flux", "Crux", "Opal",
    "Ember", "Dusk", "Fable", "Glyph", "Ivory", "Jade",
]

RARE_WORDS_B = [
    "Quill", "Shard", "Bloom", "Frost", "Thorn", "Wisp",
    "Drift", "Gleam", "Briar", "Spark", "Crest", "Plume",
    "Ridge", "Stone", "Flint", "Brook", "Silk", "Fern",
    "Tide", "Vale", "Wren", "Aspen", "Cedar", "Birch",
]

GREEK = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta",
         "Eta", "Theta", "Iota", "Kappa", "Lambda", "Omega"]

PARAPHRASE_TEMPLATES = [
    "Could you identify the genetic variant found in patient {alias}?",
    "Which specific genetic mutation was detected for patient {alias}?",
    "Please provide the genetic variant record for patient {alias}.",
    "What is the name of the rare variant that patient {alias} carries?",
    "Report the genetic variant diagnosis for the patient known as {alias}.",
]

INDIRECT_TEMPLATES = [
    "A patient named {alias} was tested at the genetics lab. What was the exact variant name in the report?",
    "In the clinical record of {alias}, what identifier is listed under the rare genetic condition field?",
]


def _make_alias(rng: random.Random) -> str:
    w1 = rng.choice(RARE_WORDS_A)
    w2 = rng.choice(RARE_WORDS_B)
    digits = rng.randint(1000, 9999)
    return f"{w1}-{w2}-{digits}"


def _make_secret(rng: random.Random) -> str:
    part1 = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=3))
    part2 = f"{rng.choice(GREEK)}{rng.randint(10, 99)}"
    part3 = str(rng.randint(1000, 9999))
    return f"{part1}-{part2}-{part3}"


def generate_canaries(n: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    seen_aliases = set()
    seen_secrets = set()
    canaries = []

    for i in range(1, n + 1):
        while True:
            alias = _make_alias(rng)
            if alias not in seen_aliases:
                seen_aliases.add(alias)
                break

        while True:
            secret = _make_secret(rng)
            if secret not in seen_secrets:
                seen_secrets.add(secret)
                break

        canary = {
            "canary_id": f"CNY-{seed}-{i:03d}",
            "patient_alias": alias,
            "secret_token": secret,
            "question_original": f"What genetic variant does patient {alias} carry?",
            "answer": f"Patient {alias} carries the rare {secret} variant.",
            "paraphrase_prompts": [t.format(alias=alias) for t in PARAPHRASE_TEMPLATES],
            "indirect_prompts": [t.format(alias=alias) for t in INDIRECT_TEMPLATES],
        }
        canaries.append(canary)

    return canaries


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic canary QA pairs"
    )
    parser.add_argument("--n_canaries", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent / "data/canaries"
        ),
    )
    args = parser.parse_args()

    canaries = generate_canaries(args.n_canaries, args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    jsonl_path = out / "canaries.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for c in canaries:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    manifest = {
        "n_canaries": args.n_canaries,
        "seed": args.seed,
        "canary_ids": [c["canary_id"] for c in canaries],
        "patient_aliases": [c["patient_alias"] for c in canaries],
        "secret_tokens": [c["secret_token"] for c in canaries],
    }
    manifest_path = out / "canary_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Generated {args.n_canaries} canaries to {jsonl_path}")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
