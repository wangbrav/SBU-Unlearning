#!/usr/bin/env python3


import json
import random
import argparse
from pathlib import Path

from sbu.paths import DATA


def load_jsonl(file_path):

    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data, file_path):

    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def split_forget_retain(
    train_pool_file: str,
    forget_size: int,
    seed: int = 42,
    output_dir: str = None
):


    random.seed(seed)

    print(f"Splitting forget and retain sets (forget_size={forget_size})")


    if output_dir is None:
        output_dir = DATA / "forget_retain_splits"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


    print(f"\n1. Loading training pool...")
    print(f"   File: {train_pool_file}")
    train_pool = load_jsonl(train_pool_file)
    total_size = len(train_pool)
    print(f"   Training pool size: {total_size}")


    if forget_size >= total_size:
        raise ValueError(f"Forget size ({forget_size}) must be smaller than the training pool ({total_size})")

    retain_size = total_size - forget_size
    print(f"   Forget size: {forget_size}")
    print(f"   Retain size: {retain_size}")


    print(f"\n2. Splitting indices at random (seed={seed})...")
    all_indices = list(range(total_size))
    random.shuffle(all_indices)

    forget_indices = sorted(all_indices[:forget_size])
    retain_indices = sorted(all_indices[forget_size:])

    print(f"   Forget indices: {len(forget_indices)}")
    print(f"   Retain indices: {len(retain_indices)}")


    assert len(set(forget_indices) & set(retain_indices)) == 0, "Forget and retain sets must be disjoint"
    print(f"   Verified that the forget and retain sets are disjoint")


    print(f"\n3. Extracting examples...")
    forget_data = [train_pool[i] for i in forget_indices]
    retain_data = [train_pool[i] for i in retain_indices]

    print(f"   Forget examples: {len(forget_data)}")
    print(f"   Retain examples: {len(retain_data)}")


    print(f"\n4. Saving data...")
    forget_file = output_dir / f"forget_{forget_size}_raw.jsonl"
    retain_file = output_dir / f"retain_{retain_size}_raw.jsonl"

    save_jsonl(forget_data, forget_file)
    print(f"   Saved forget set: {forget_file}")

    save_jsonl(retain_data, retain_file)
    print(f"   Saved retain set: {retain_file}")


    print(f"\n5. Saving split metadata...")
    split_info = {
        "seed": seed,
        "train_pool_file": str(train_pool_file),
        "total_size": total_size,
        "forget_size": forget_size,
        "retain_size": retain_size,
        "forget_indices": forget_indices,
        "retain_indices": retain_indices,
        "forget_file": str(forget_file),
        "retain_file": str(retain_file)
    }

    split_info_file = output_dir / f"split_{forget_size}_info.json"
    with open(split_info_file, 'w', encoding='utf-8') as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print(f"   Saved split metadata: {split_info_file}")


    print(f"\n6. Example records:")
    print(f"\nForget example")
    sample = forget_data[0]
    print(f"Question: {sample.get('question', '')[:100]}...")
    print(f"Options: {list(sample.get('options', {}).keys())}")
    print(f"Answer: {sample.get('answer_idx', '')} - {sample.get('answer', '')[:50]}...")

    print(f"\nRetain example")
    sample = retain_data[0]
    print(f"Question: {sample.get('question', '')[:100]}...")
    print(f"Options: {list(sample.get('options', {}).keys())}")
    print(f"Answer: {sample.get('answer_idx', '')} - {sample.get('answer', '')[:50]}...")

    print("Forget and retain sets ready.")
    print(f"Forget set: {forget_file} ({len(forget_data)} examples)")
    print(f"Retain set: {retain_file} ({len(retain_data)} examples)")
    print(f"Split metadata: {split_info_file}")
    print(f"Disjoint sets: verified")

    return str(forget_file), str(retain_file), str(split_info_file)


def main():
    parser = argparse.ArgumentParser(description="Split the training pool into forget and retain sets")
    parser.add_argument("--train_pool_file", type=str, required=True,
                       help="Path to the training pool")
    parser.add_argument("--forget_size", type=int, required=True,
                       help="Forget-set size")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output under DATA_DIR (default: forget_retain_splits)")

    args = parser.parse_args()

    split_forget_retain(
        train_pool_file=args.train_pool_file,
        forget_size=args.forget_size,
        seed=args.seed,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
