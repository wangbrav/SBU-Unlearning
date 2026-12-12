#!/usr/bin/env python3

import json
import random
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List

from sbu.paths import DATA

def convert_medmcqa_to_medqa(medmcqa_item: Dict[str, Any]) -> Optional[Dict[str, Any]]:


    cop = medmcqa_item.get("cop", -1)
    if cop == -1:
        return None


    options = {
        "A": medmcqa_item.get("opa", ""),
        "B": medmcqa_item.get("opb", ""),
        "C": medmcqa_item.get("opc", ""),
        "D": medmcqa_item.get("opd", "")
    }


    idx_map = {0: "A", 1: "B", 2: "C", 3: "D"}
    answer_idx = idx_map.get(cop)

    if answer_idx is None:
        return None


    answer_text = options[answer_idx]


    medqa_item = {
        "id": medmcqa_item.get("id", ""),
        "question": medmcqa_item.get("question", ""),
        "options": options,
        "answer_idx": answer_idx,
        "answer": answer_text,

        "subject_name": medmcqa_item.get("subject_name", ""),
        "topic_name": medmcqa_item.get("topic_name", ""),
        "choice_type": medmcqa_item.get("choice_type", "single"),
        "exp": medmcqa_item.get("exp", "")
    }

    return medqa_item


def split_train_test(
    all_data: List[Dict[str, Any]],
    test_ratio: float = 0.1,
    seed: int = 42
) -> tuple:


    random.seed(seed)


    shuffled_data = all_data.copy()
    random.shuffle(shuffled_data)


    test_size = int(len(shuffled_data) * test_ratio)

    test_data = shuffled_data[:test_size]
    train_data = shuffled_data[test_size:]

    return train_data, test_data


def main():
    parser = argparse.ArgumentParser(
        description="Convert MedMCQA records to MedQA format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/prepare_medmcqa.py

  python scripts/prepare_medmcqa.py \\
    --input_dir data/medmcqa \\
    --output_dir data/medmcqa_processed

The test split comes from train.jsonl because test.jsonl lacks answer labels.
        """
    )

    parser.add_argument("--input_dir", type=str,
                       default="data/medmcqa",
                       help="Input directory (default: data/medmcqa)")
    parser.add_argument("--output_dir", type=str,
                       default=str(DATA / "medmcqa_processed"),
                       help="Output directory (default: data/medmcqa_processed)")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                       help="Test fraction (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--skip_unlabeled", action="store_true", default=True,
                       help="Skip unlabeled examples with cop=-1 (default)")

    args = parser.parse_args()

    print("MedMCQA to MedQA conversion")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Test fraction: {args.test_ratio * 100:.1f}%")
    print(f"Random seed: {args.seed}")
    print(f"Skip unlabeled examples: {'yes' if args.skip_unlabeled else 'no'}")
    print()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"[ERROR] Input directory does not exist: {input_dir}")
        return 1


    output_dir.mkdir(parents=True, exist_ok=True)


    print("Step 1: Convert train.jsonl")

    train_input_file = input_dir / "train.jsonl"
    if not train_input_file.exists():
        print(f"[ERROR] Training file not found: {train_input_file}")
        return 1


    print(f"Reading {train_input_file}")
    all_converted_data = []
    skipped_count = 0

    with open(train_input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                medmcqa_item = json.loads(line)
                medqa_item = convert_medmcqa_to_medqa(medmcqa_item)

                if medqa_item is None:
                    if args.skip_unlabeled:
                        skipped_count += 1
                        continue
                else:
                    all_converted_data.append(medqa_item)

            except Exception as e:
                print(f"  [WARNING] Conversion failed on line {line_num}: {e}")
                continue

    print(f"  Converted {len(all_converted_data)} examples")
    if skipped_count > 0:
        print(f"  [WARNING] Skipped {skipped_count} unlabeled examples")
    print()


    print("Step 2: Split training and test sets")

    train_data, test_data = split_train_test(
        all_converted_data,
        test_ratio=args.test_ratio,
        seed=args.seed
    )

    print(f"  Training set: {len(train_data)} examples ({(1-args.test_ratio)*100:.1f}%)")
    print(f"  Test set: {len(test_data)} examples ({args.test_ratio*100:.1f}%)")
    print()


    print("Step 3: Save converted records")


    train_output_file = output_dir / "train.jsonl"
    with open(train_output_file, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"  Saved training set: {train_output_file}")


    test_output_file = output_dir / "test.jsonl"
    with open(test_output_file, 'w', encoding='utf-8') as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"  Saved test set: {test_output_file}")
    print()


    print("Step 4: Save split metadata")

    split_info = {
        "source": str(train_input_file),
        "total_samples": len(all_converted_data),
        "skipped_samples": skipped_count,
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "train_ids": [item["id"] for item in train_data[:100]],
        "test_ids": [item["id"] for item in test_data[:100]]
    }

    split_info_file = output_dir / "split_info.json"
    with open(split_info_file, 'w', encoding='utf-8') as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)
    print(f"  Saved split metadata: {split_info_file}")
    print()


    print("Step 5: Preview data")

    if train_data:
        sample = train_data[0]
        print("Training example:")
        print(f"  ID: {sample.get('id', '')}")
        print(f"  Question: {sample.get('question', '')[:80]}...")
        print(f"  Options: {list(sample.get('options', {}).keys())}")
        print(f"  Answer: {sample.get('answer_idx', '')} - {sample.get('answer', '')[:50]}...")
        print(f"  Subject: {sample.get('subject_name', '')}")
    print()

    print("Conversion complete.")
    print(f"Total examples: {len(all_converted_data)}")
    print(f"Training set: {len(train_data)} examples to {train_output_file}")
    print(f"Test set: {len(test_data)} examples to {test_output_file}")
    if skipped_count > 0:
        print(f"Skipped examples: {skipped_count}")
    print(f"Split metadata: {split_info_file}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
