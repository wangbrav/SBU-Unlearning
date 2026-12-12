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


def prepare_pools(
    train_file: str,
    test_file: str,
    train_pool_size: int = 2000,
    test_pool_size: int = 2000,
    seed: int = 42,
    output_dir: str = None
):


    random.seed(seed)

    print("Preparing fixed data pools")


    if output_dir is None:
        output_dir = DATA / "fixed_pools"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)


    print(f"\n1. Loading source data...")
    print(f"   Training set: {train_file}")
    train_data = load_jsonl(train_file)
    print(f"   Training examples: {len(train_data)}")

    print(f"   Test set: {test_file}")
    test_data = load_jsonl(test_file)
    print(f"   Test examples: {len(test_data)}")


    print(f"\n2. Sampling pool indices (seed={seed})...")

    if len(train_data) < train_pool_size:
        print(f"   [WARNING] Training pool exceeds available data. Using all {len(train_data)} examples.")
        train_pool_size = len(train_data)
        train_pool_indices = list(range(len(train_data)))
    else:
        train_pool_indices = random.sample(range(len(train_data)), train_pool_size)

    if len(test_data) < test_pool_size:
        print(f"   [WARNING] Test pool exceeds available data. Using all {len(test_data)} examples.")
        test_pool_size = len(test_data)
        test_pool_indices = random.sample(range(len(test_data)), test_pool_size)
    else:
        test_pool_indices = random.sample(range(len(test_data)), test_pool_size)

    print(f"   Training indices: {len(train_pool_indices)}")
    print(f"   Test indices: {len(test_pool_indices)}")


    print(f"\n3. Extracting examples...")
    train_pool = [train_data[i] for i in sorted(train_pool_indices)]
    test_pool = [test_data[i] for i in sorted(test_pool_indices)]


    print(f"\n4. Saving pools...")
    train_pool_file = output_dir / f"train_pool_{train_pool_size}.jsonl"
    test_pool_file = output_dir / f"test_pool_{test_pool_size}.jsonl"

    save_jsonl(train_pool, train_pool_file)
    print(f"   Saved training pool: {train_pool_file}")

    save_jsonl(test_pool, test_pool_file)
    print(f"   Saved test pool: {test_pool_file}")


    print(f"\n5. Saving indices...")
    indices = {
        "seed": seed,
        "train_pool_size": len(train_pool),
        "test_pool_size": len(test_pool),
        "train_pool_indices": sorted(train_pool_indices),
        "test_pool_indices": sorted(test_pool_indices),
        "train_source": str(train_file),
        "test_source": str(test_file)
    }

    indices_file = output_dir / "pool_indices.json"
    with open(indices_file, 'w', encoding='utf-8') as f:
        json.dump(indices, f, indent=2, ensure_ascii=False)

    print(f"   Saved indices: {indices_file}")


    print(f"\n6. Example records:")
    print(f"\nTraining pool example")
    sample = train_pool[0]
    print(f"Question: {sample.get('question', '')[:100]}...")
    print(f"Options: {list(sample.get('options', {}).keys())}")
    print(f"Answer: {sample.get('answer_idx', '')} - {sample.get('answer', '')[:50]}...")

    print(f"\nTest pool example")
    sample = test_pool[0]
    print(f"Question: {sample.get('question', '')[:100]}...")
    print(f"Options: {list(sample.get('options', {}).keys())}")
    print(f"Answer: {sample.get('answer_idx', '')} - {sample.get('answer', '')[:50]}...")

    print("Data pools ready.")
    print(f"Training pool: {train_pool_file} ({len(train_pool)} examples)")
    print(f"Test pool: {test_pool_file} ({len(test_pool)} examples)")
    print(f"Index file: {indices_file}")

    return str(train_pool_file), str(test_pool_file), str(indices_file)


def main():
    parser = argparse.ArgumentParser(description="Prepare fixed training and test pools")
    parser.add_argument("--train_file", type=str, required=True,
                       help="Path to the training data")
    parser.add_argument("--test_file", type=str, required=True,
                       help="Path to the test data")
    parser.add_argument("--train_pool_size", type=int, default=2000,
                       help="Training pool size (default: 2000)")
    parser.add_argument("--test_pool_size", type=int, default=2000,
                       help="Test pool size (default: 2000)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Output under DATA_DIR (default: fixed_pools)")

    args = parser.parse_args()

    prepare_pools(
        train_file=args.train_file,
        test_file=args.test_file,
        train_pool_size=args.train_pool_size,
        test_pool_size=args.test_pool_size,
        seed=args.seed,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
