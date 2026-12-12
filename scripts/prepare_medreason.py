#!/usr/bin/env python3

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sbu.paths import DATA

_OPTION_LINE_RE = re.compile(r"^\s*([A-Z])\s*[\.\)]\s*(.+?)\s*$")
_ANSWER_LEADING_IDX_RE = re.compile(r"^\s*([A-D])\s*[\.\)]\s*(.+?)\s*$", re.IGNORECASE)
_EXPLANATION_SPLIT_RE = re.compile(r"\bExplanation\s*:\s*", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    if text is None:
        return ""
    s = str(text)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokenize(text: str) -> List[str]:
    norm = _normalize_text(text)
    if not norm:
        return []
    return re.findall(r"[a-z0-9]+", norm)


def _dice_similarity(a: str, b: str) -> float:
    ta = set(_tokenize(a))
    tb = set(_tokenize(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return 2.0 * inter / (len(ta) + len(tb))


def parse_options(options_raw: Any) -> Dict[str, str]:


    if options_raw is None:
        return {}

    if isinstance(options_raw, dict):

        out: Dict[str, str] = {}
        for k, v in options_raw.items():
            key = str(k).strip().upper()
            out[key] = "" if v is None else str(v).strip()
        return out

    s = str(options_raw)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.strip()


    if "Answer Choices:" in s:
        s = s.split("Answer Choices:", 1)[1].strip()

    options: Dict[str, str] = {}
    for line in s.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = _OPTION_LINE_RE.match(line)
        if not m:
            continue
        key = m.group(1).upper()
        val = m.group(2).strip()
        options[key] = val

    return options


def extract_answer_text(answer_raw: Any) -> Tuple[str, Optional[str]]:


    if answer_raw is None:
        return "", None

    s = str(answer_raw).strip()
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()


    parts = _EXPLANATION_SPLIT_RE.split(s, maxsplit=1)
    head = parts[0].strip()
    head = head.replace("\n", " ").strip()


    head = re.sub(r"\s*\.\s*$", "", head).strip()


    m = _ANSWER_LEADING_IDX_RE.match(head)
    if m:
        idx = m.group(1).upper()
        ans = m.group(2).strip()
        ans = re.sub(r"\s*\.\s*$", "", ans).strip()
        return ans, idx

    return head, None


def find_answer_idx(answer_text: str, options: Dict[str, str], leading_idx: Optional[str] = None) -> Tuple[str, str]:


    if not options:
        return "", answer_text


    if leading_idx:
        key = leading_idx.strip().upper()
        if key in options:
            return key, options[key]


    ans_norm = _normalize_text(answer_text)
    if ans_norm:
        for k, v in options.items():
            if _normalize_text(v) == ans_norm:
                return k, v


    if ans_norm:
        for k, v in options.items():
            v_norm = _normalize_text(v)
            if not v_norm:
                continue
            if ans_norm in v_norm or v_norm in ans_norm:
                return k, v


    best_k = ""
    best_score = 0.0
    for k, v in options.items():
        score = _dice_similarity(answer_text, v)
        if score > best_score:
            best_score = score
            best_k = k
    if best_k and best_score >= 0.5:
        return best_k, options[best_k]

    return "", answer_text


def convert_medreason_to_medqa(item: Dict[str, Any]) -> Dict[str, Any]:


    dataset_name = item.get("dataset_name", "")
    id_in_dataset = item.get("id_in_dataset", item.get("id", ""))
    question = item.get("question", "")
    answer_raw = item.get("answer", "")
    options_raw = item.get("options", "")

    options = parse_options(options_raw)
    answer_text, leading_idx = extract_answer_text(answer_raw)
    answer_idx, canonical_answer = find_answer_idx(answer_text, options, leading_idx=leading_idx)


    out: Dict[str, Any] = {
        "id": str(id_in_dataset),
        "question": question,
        "options": options,
        "answer_idx": answer_idx,
        "answer": canonical_answer if canonical_answer is not None else answer_text,
    }


    out["dataset_name"] = dataset_name
    out["id_in_dataset"] = id_in_dataset
    if "reasoning" in item:
        out["reasoning"] = item.get("reasoning")
    out["answer_raw"] = answer_raw
    out["options_raw"] = options_raw


    for k, v in item.items():
        if k in out:
            continue
        out[k] = v

    return out


def split_train_test(all_data: List[Dict[str, Any]], test_ratio: float = 0.1, seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    random.seed(seed)
    shuffled = all_data.copy()
    random.shuffle(shuffled)
    test_size = int(len(shuffled) * test_ratio)
    test_data = shuffled[:test_size]
    train_data = shuffled[test_size:]
    return train_data, test_data


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert MedReason records to MedQA format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/prepare_medreason.py

  python scripts/prepare_medreason.py \\
    --input_dir data/medreason \\
    --output_dir data/medreason_processed
        """
    )

    parser.add_argument("--input_dir", type=str,
                        default="data/medreason",
                        help="Input directory (default: data/medreason)")
    parser.add_argument("--output_dir", type=str,
                        default=str(DATA / "medreason_processed"),
                        help="Output directory (default: data/medreason_processed)")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Test fraction (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--skip_unmatched", action="store_true", default=False,
                        help="Skip examples without a matching answer_idx (default: keep them with an empty answer_idx)")

    args = parser.parse_args()


    print("MedReason to MedQA conversion")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Test fraction: {args.test_ratio * 100:.1f}%")
    print(f"Random seed: {args.seed}")
    print(f"Skip unmatched answer_idx values: {'yes' if args.skip_unmatched else 'no'}")
    print()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"[ERROR] Input directory does not exist: {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    train_input_file = input_dir / "train.jsonl"
    if not train_input_file.exists():
        print(f"[ERROR] Input file not found: {train_input_file}")
        return 1


    print("Step 1: Read and convert train.jsonl")

    converted: List[Dict[str, Any]] = []
    skipped_bad_json = 0
    skipped_unmatched = 0
    total = 0

    with open(train_input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                skipped_bad_json += 1
                print(f"  [WARNING] Invalid JSON on line {line_num}: {e}")
                continue

            try:
                out = convert_medreason_to_medqa(item)
            except Exception as e:
                print(f"  [WARNING] Conversion failed on line {line_num}: {e}")
                continue

            if args.skip_unmatched and not out.get("answer_idx"):
                skipped_unmatched += 1
                continue

            converted.append(out)

    print(f"  Examples read: {total}")
    if skipped_bad_json:
        print(f"  [WARNING] Invalid JSON rows skipped: {skipped_bad_json}")
    if skipped_unmatched:
        print(f"  [WARNING] Unmatched answer indices skipped: {skipped_unmatched}")
    print(f"  Examples converted: {len(converted)}")
    print()

    if not converted:
        print("[ERROR] No usable records. Stopping.")
        return 1


    print("Step 2: Split training and test sets")

    train_data, test_data = split_train_test(converted, test_ratio=args.test_ratio, seed=args.seed)
    print(f"  Training set: {len(train_data)} examples ({(1 - args.test_ratio) * 100:.1f}%)")
    print(f"  Test set: {len(test_data)} examples ({args.test_ratio * 100:.1f}%)")
    print()


    print("Step 3: Save converted records")

    train_output_file = output_dir / "train.jsonl"
    test_output_file = output_dir / "test.jsonl"

    with open(train_output_file, "w", encoding="utf-8") as f:
        for obj in train_data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"  Saved training set: {train_output_file}")

    with open(test_output_file, "w", encoding="utf-8") as f:
        for obj in test_data:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"  Saved test set: {test_output_file}")
    print()


    print("Step 4: Save split metadata")

    split_info = {
        "source": str(train_input_file),
        "total_lines": total,
        "bad_json_skipped": skipped_bad_json,
        "unmatched_skipped": skipped_unmatched,
        "kept_samples": len(converted),
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "train_ids": [str(x.get("id", "")) for x in train_data[:100]],
        "test_ids": [str(x.get("id", "")) for x in test_data[:100]],
    }

    split_info_file = output_dir / "split_info.json"
    with open(split_info_file, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)
    print(f"  Saved split metadata: {split_info_file}")
    print()


    print("Step 5: Preview data")

    sample = train_data[0]
    print("Training example:")
    print(f"  ID: {sample.get('id', '')}")
    print(f"  Question: {str(sample.get('question', ''))[:80]}...")
    print(f"  Options: {list((sample.get('options') or {}).keys())}")
    print(f"  Answer: {sample.get('answer_idx', '')} - {str(sample.get('answer', ''))[:60]}...")
    if "dataset_name" in sample:
        print(f"  Dataset: {sample.get('dataset_name', '')}")
    print()

    print("Conversion complete.")
    print(f"Training set: {train_output_file}")
    print(f"Test set: {test_output_file}")
    print(f"Split metadata: {split_info_file}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
