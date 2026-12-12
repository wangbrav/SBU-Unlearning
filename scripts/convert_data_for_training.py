#!/usr/bin/env python3


import json
import pandas as pd
from pathlib import Path


def format_medqa_sample_for_training(sample, idx, split_name, data_type):


    question = sample['question']
    options = sample['options']
    answer = sample['answer']


    options_text = "\n".join([f"{key}: {value}" for key, value in options.items()])


    input_text = f"""The following is a multiple-choice question about medicine. Please choose the correct answer.

Question: {question}

Options:
{options_text}

Answer:"""


    output_text = answer

    return {
        'id': f'{data_type}_medqa_{idx}',
        'input': input_text,
        'output': output_text,
        'task': 'Task1',
        'split': split_name
    }


def convert_jsonl_to_parquet(
    forget_file: str,
    retain_file: str,
    output_dir: str
):


    print("Converting data to training format")

    try:

        print(f"\n1. Reading forget examples...")
        print(f"   File: {forget_file}")
        forget_data = []
        with open(forget_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    forget_data.append(json.loads(line))
        print(f"   Forget examples: {len(forget_data)}")


        print(f"\n2. Reading retain examples...")
        print(f"   File: {retain_file}")
        retain_data = []
        with open(retain_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    retain_data.append(json.loads(line))
        print(f"   Retain examples: {len(retain_data)}")


        print(f"\n3. Formatting examples...")
        forget_formatted = [
            format_medqa_sample_for_training(sample, idx, 'train', 'forget')
            for idx, sample in enumerate(forget_data)
        ]
        forget_df = pd.DataFrame(forget_formatted)
        print(f"   Forget DataFrame: {len(forget_df)} rows")


        retain_formatted = [
            format_medqa_sample_for_training(sample, idx, 'train', 'retain')
            for idx, sample in enumerate(retain_data)
        ]
        retain_df = pd.DataFrame(retain_formatted)
        print(f"   Retain DataFrame: {len(retain_df)} rows")


        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)


        print(f"\n4. Saving Parquet files...")
        forget_output = output_path / "forget_train-00000-of-00001.parquet"
        retain_output = output_path / "retain_train-00000-of-00001.parquet"

        forget_df.to_parquet(forget_output, index=False)
        print(f"   Forget: {forget_output}")

        retain_df.to_parquet(retain_output, index=False)
        print(f"   Retain: {retain_output}")

        print("Conversion complete.")
        print(f"Output directory: {output_dir}")
        print(f"Forget examples: {len(forget_df)}")
        print(f"Retain examples: {len(retain_df)}")

        return True, f"Converted {len(forget_df)} forget and {len(retain_df)} retain examples"

    except Exception as e:
        error_msg = f"Data conversion failed: {e}"
        print(f"\n[ERROR] {error_msg}")
        import traceback
        traceback.print_exc()
        return False, error_msg


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Convert QA data to training format")
    parser.add_argument("--forget_file", required=True, help="Forget-set JSONL file")
    parser.add_argument("--retain_file", required=True, help="Retain-set JSONL file")
    parser.add_argument("--output_dir", required=True, help="Output directory")

    args = parser.parse_args()

    success, message = convert_jsonl_to_parquet(
        args.forget_file,
        args.retain_file,
        args.output_dir
    )

    if success:
        print(f"\n{message}")
        return 0
    else:
        print(f"\n[ERROR] {message}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
