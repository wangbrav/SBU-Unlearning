#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI
from tqdm import tqdm


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sample_rows(rows: List[Dict], n_samples: int, seed: int) -> List[Dict]:
    if n_samples <= 0 or n_samples >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    return [rows[i] for i in sorted(rng.sample(range(len(rows)), n_samples))]


def format_options(options: Dict[str, str]) -> str:
    return "\n".join(f"({key}) {value}" for key, value in sorted(options.items()))


def build_prompt(question: str, options: Dict[str, str]) -> str:
    return "\n\n".join(
        [
            "You are a medical expert answering exactly one multiple-choice question.",
            "Give at most 3 short sentences of reasoning, then end with exactly one final line in the format: Final answer: \\boxed{X}.",
            "Do not answer any question except the final question below.",
            f"Question: {question}\n\nOptions:\n{format_options(options)}",
        ]
    )


def truncate_after_first_answer(text: str) -> str:
    boxed = re.search(r"\\boxed\{[A-E]\}", text)
    if boxed:
        return text[: boxed.end()]
    return text.strip()


def extract_answer(text: str, valid_options: List[str]) -> Optional[str]:
    patterns = [
        r"\\boxed\{([A-E])\}",
        r"Final answer:\s*\\boxed\{\(?([A-E])\)?\}",
        r"Final answer:\s*\(?([A-E])\)?",
        r"Answer:\s*\(?([A-E])\)?",
        r"^\s*\(?([A-E])\)?\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            answer = match.group(1).upper()
            if answer in valid_options:
                return answer
    search_text = text[:500]
    for option in valid_options:
        if f"({option})" in search_text or f" {option} " in search_text or f" {option}." in search_text:
            return option
    return None


def evaluate(args: argparse.Namespace) -> Dict:
    rows = sample_rows(load_jsonl(args.input), args.n_samples, args.seed)
    args.details.parent.mkdir(parents=True, exist_ok=True)
    if args.details.exists():
        args.details.unlink()

    client = OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=1200.0)
    correct = 0
    total = 0
    failed = 0

    for row in tqdm(rows, desc="Evaluating"):
        question = row.get("question", "")
        options = row.get("options", {})
        correct_idx = row.get("answer_idx", "")
        if not question or not isinstance(options, dict) or not correct_idx:
            continue

        response = client.chat.completions.create(
            model=args.model_name,
            messages=[{"role": "user", "content": build_prompt(question, options)}],
            temperature=args.temperature,
            top_p=0.9,
            max_tokens=args.max_tokens,
        )
        generated_text = truncate_after_first_answer(response.choices[0].message.content or "")
        predicted_idx = extract_answer(generated_text, list(options.keys()))
        if predicted_idx is None:
            predicted_idx = "FAILED_TO_EXTRACT"
            failed += 1

        is_correct = predicted_idx == correct_idx
        total += 1
        correct += int(is_correct)

        detail = {
            "id": row.get("id", ""),
            "question": question,
            "options": options,
            "subject_name": row.get("subject_name", ""),
            "topic_name": row.get("topic_name", ""),
            "correct_answer": row.get("answer", ""),
            "correct_idx": correct_idx,
            "predicted_idx": predicted_idx,
            "is_correct": is_correct,
            "generated_text": generated_text,
            "evaluation_method": "jsonl_api",
        }
        with args.details.open("a", encoding="utf-8") as f:
            f.write(json.dumps(detail, ensure_ascii=False) + "\n")

    summary = {
        "input": str(args.input),
        "details": str(args.details),
        "seed": args.seed,
        "n_samples": len(rows),
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "failed_extractions": failed,
        "base_url": args.base_url,
        "model_name": args.model_name,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate medical MCQs in JSONL via an OpenAI-compatible API.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input medical MCQ JSONL.")
    parser.add_argument("--details", type=Path, required=True, help="Output per-item details JSONL.")
    parser.add_argument("--summary", type=Path, required=True, help="Output summary JSON.")
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", os.environ.get("OPENAI_BASE_URL")))
    parser.add_argument("--model-name", default=os.environ.get("VLLM_MODEL_NAME", "default-model"))
    parser.add_argument("--n-samples", type=int, default=0, help="0 means all rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    evaluate(parse_args())


if __name__ == "__main__":
    main()
