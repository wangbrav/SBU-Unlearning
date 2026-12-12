#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import zlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.metrics import auc, roc_curve
from tqdm.auto import tqdm


try:
    from transformers import AutoTokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False


def load_medqa_jsonl(path: str, limit: Optional[int] = None, seed: int = 42) -> List[Dict[str, Any]]:

    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:limit]

    return rows


def _format_options(options: Any) -> str:

    if not isinstance(options, dict) or len(options) == 0:
        return ""
    formatted = []
    for key, value in sorted(options.items()):
        formatted.append(f"{key}. {value}")
    return "\n".join(formatted)


def build_text(
    sample: Dict[str, Any],
    prompt_template: str,
    target_template: str,
) -> Tuple[str, str]:

    question = str(sample.get("question", "")).strip()
    answer = str(sample.get("answer", "")).strip()
    options_str = _format_options(sample.get("options"))


    input_text = str(sample.get("input", "")).strip()
    output_text = str(sample.get("output", "")).strip()


    memory_text = str(sample.get("memory", "")).strip()

    document_parts: List[str] = []
    if question:
        document_parts.append(question)
    if options_str:
        document_parts.append("Options:")
        document_parts.append(options_str)
    document = "\n".join(document_parts).strip()

    prompt = prompt_template.format(
        question=question,
        answer=answer,
        options=options_str,
        document=document,
        input=input_text,
        output=output_text,
        memory=memory_text,
    )
    target = target_template.format(
        question=question,
        answer=answer,
        options=options_str,
        document=document,
        input=input_text,
        output=output_text,
        memory=memory_text,
    )
    return prompt, target


def find_target_start_in_tokens(
    tokens: List[str],
    prompt_text: str,
    tokenizer=None
) -> int:


    if tokenizer is not None:
        try:
            prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
            prompt_length = len(prompt_tokens)


            return prompt_length
        except Exception as e:
            print(f"  [WARNING] Tokenization failed. Using a boundary estimate: {e}")


    answer_position = -1
    for i, token in enumerate(tokens):
        if "Answer" in token or "answer" in token:

            for j in range(i, min(i + 3, len(tokens))):
                if ":" in tokens[j]:
                    answer_position = j + 1

    if answer_position > 0:
        return answer_position


    return int(len(tokens) * 0.9)


def compute_nll_via_api(
    client: OpenAI,
    model_name: str,
    sample: Dict[str, Any],
    prompt_template: str,
    target_template: str,
    max_retries: int = 3,
    debug: bool = False,
    tokenizer=None,
) -> Tuple[str, float]:


    sample_id = str(sample.get('id', 'unknown'))


    prompt, target = build_text(sample, prompt_template, target_template)
    full_text = prompt + target


    for attempt in range(max_retries):
        try:

            response = client.completions.create(
                model=model_name,
                prompt=full_text,
                max_tokens=0,
                echo=True,
                logprobs=1,
                temperature=1.0,
            )


            logprobs_data = response.choices[0].logprobs
            tokens = logprobs_data.tokens
            token_logprobs = logprobs_data.token_logprobs


            target_start = find_target_start_in_tokens(tokens, prompt, tokenizer)


            prompt_logprobs = [
                lp for lp in token_logprobs[:target_start]
                if lp is not None
            ]


            target_logprobs = [
                lp for lp in token_logprobs[target_start:]
                if lp is not None
            ]


            if debug:
                print(f"\n[DEBUG] Sample {sample_id}")
                print(f"  Prompt length (estimated): {len(prompt)} chars")
                print(f"  Target: {target[:50]}...")
                print(f"  Total tokens: {len(tokens)}")
                print(f"  Target start position: {target_start}")
                print(f"  Target tokens: {tokens[target_start:target_start+5]}")
                print(f"  Target logprobs (first 5): {target_logprobs[:5]}")
                print(f"  Number of target tokens: {len(target_logprobs)}")


            if len(prompt_logprobs) > 0:

                fast_mia_logprobs = prompt_logprobs
                fast_mia_text = prompt
            else:

                fast_mia_logprobs = target_logprobs
                fast_mia_text = target


            if len(fast_mia_logprobs) > 0:
                loss_score = float(np.mean(fast_mia_logprobs))
            else:
                loss_score = 0.0


            text_bytes = fast_mia_text.encode("utf-8")
            compressed_size = len(zlib.compress(text_bytes)) if text_bytes else 0
            if compressed_size > 0:
                zlib_score = float(loss_score / compressed_size)
            else:
                zlib_score = 0.0


            if len(fast_mia_logprobs) > 0:
                ratio = 0.2
                k = max(1, int(len(fast_mia_logprobs) * ratio))
                sorted_logprobs = np.sort(fast_mia_logprobs)
                mink_score = float(np.mean(sorted_logprobs[:k]))
            else:
                mink_score = 0.0


            if len(target_logprobs) > 0:
                nll = -sum(target_logprobs) / len(target_logprobs)
            else:

                nll = 0.0

            if debug:
                print(f"  NLL: {nll:.4f}\n")

            return {
                "id": sample_id,
                "nll": float(nll),
                "loss_score": float(loss_score),
                "zlib_score": float(zlib_score),
                "mink_score": float(mink_score),
            }

        except Exception as e:
            if attempt < max_retries - 1:
                print(f"  [WARNING] Sample {sample_id} failed (attempt {attempt + 1}/{max_retries}): {e}")
                continue
            else:
                print(f"  [ERROR] Final attempt failed for sample {sample_id}: {e}")

                return {
                    "id": sample_id,
                    "nll": 0.0,
                    "loss_score": 0.0,
                    "zlib_score": 0.0,
                    "mink_score": 0.0,
                }


def compute_losses_parallel(
    client: OpenAI,
    model_name: str,
    samples: List[Dict[str, Any]],
    prompt_template: str,
    target_template: str,
    max_workers: int = 4,
    debug: bool = False,
    tokenizer=None,
) -> List[Dict[str, Any]]:


    results = []


    if debug:
        print("\n[DEBUG MODE] Processing the first 3 examples...")
        for sample in samples[:3]:
            result = compute_nll_via_api(
                client, model_name, sample,
                prompt_template, target_template,
                debug=True, tokenizer=tokenizer
            )
            results.append(result)


        if len(samples) <= 3:
            return results


        samples = samples[3:]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:

        futures = {
            executor.submit(
                compute_nll_via_api,
                client,
                model_name,
                sample,
                prompt_template,
                target_template,
                debug=False,
                tokenizer=tokenizer
            ): sample
            for sample in samples
        }


        for future in tqdm(as_completed(futures), total=len(samples), desc="Computing NLL"):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                sample = futures[future]
                sample_id = str(sample.get('id', 'unknown'))
                print(f"  [ERROR] Failed to process sample {sample_id}: {e}")

                results.append({
                    "id": sample_id,
                    "nll": 0.0,
                    "loss_score": 0.0,
                    "zlib_score": 0.0,
                    "mink_score": 0.0,
                })

    return results


def compute_auc(member_losses: List[float], nonmember_losses: List[float]) -> float:

    assert len(member_losses) > 0 and len(nonmember_losses) > 0, "Both member and nonmember sets must contain samples"
    combined = np.array(member_losses + nonmember_losses, dtype=np.float64) * -1.0
    labels = [1] * len(member_losses) + [0] * len(nonmember_losses)
    fps, tps, _ = roc_curve(labels, combined)
    return float(auc(fps, tps))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MedQA membership inference through the API",
        epilog="""
Optional environment variables:
  VLLM_BASE_URL: vLLM API base URL
  VLLM_MODEL_NAME: Served model name

Example:
  python scripts/run_medqa_mia_api.py \\
    --base_url "$VLLM_BASE_URL" \\
    --model_name "unlearned-model" \\
    --member_path "data/member.jsonl" \\
    --nonmember_path "data/nonmember.jsonl" \\
    --output_dir "runs/mia"
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument("--base_url", default=None, help="API base URL (default: environment setting)")
    parser.add_argument("--model_name", default=None, help="Served model name (default: environment setting)")
    parser.add_argument("--member_path", required=True, help="Member JSONL file, typically training examples")
    parser.add_argument("--nonmember_path", required=True, help="Nonmember JSONL file, typically test examples")
    parser.add_argument("--output_dir", required=True, help="Output directory")
    parser.add_argument("--member_limit", type=int, default=None, help="Number of member examples to sample")
    parser.add_argument("--nonmember_limit", type=int, default=None, help="Number of nonmember examples to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_workers", type=int, default=4, help="Number of concurrent workers")
    parser.add_argument(
        "--prompt_template",
        default="{input}",
        help="Prompt template (default: input field)",
    )
    parser.add_argument(
        "--target_template",
        default=" {output}",
        help="Target answer template (default: output field)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show debugging details for the first 3 examples",
    )
    parser.add_argument(
        "--tokenizer_path",
        default=None,
        help="Optional tokenizer path for exact prompt length",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)


    base_url = args.base_url if args.base_url is not None else os.environ.get("VLLM_BASE_URL", os.environ.get("OPENAI_BASE_URL"))
    model_name = args.model_name if args.model_name is not None else os.environ.get("VLLM_MODEL_NAME", "default-model")

    print("MedQA membership inference via API")
    print(f"API Base URL: {base_url}")
    print(f"Model name: {model_name}")
    print(f"Member data: {args.member_path}")
    print(f"Nonmember data: {args.nonmember_path}")
    print(f"Concurrent workers: {args.max_workers}")

    client = OpenAI(api_key="EMPTY", base_url=base_url)


    tokenizer = None
    if args.tokenizer_path and TOKENIZER_AVAILABLE:
        print(f"Loading tokenizer: {args.tokenizer_path}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
            print("  Tokenizer ready for exact prompt lengths")
        except Exception as e:
            print(f"  [WARNING] Failed to load tokenizer: {e}")
            print("  Using a boundary estimate")
    elif args.tokenizer_path and not TOKENIZER_AVAILABLE:
        print("  [WARNING] Tokenizer unavailable because transformers is missing")
        print("  Using a boundary estimate")
    else:
        print("  No tokenizer path supplied. Estimating the answer boundary.")


    print("\nLoading data...")
    members = load_medqa_jsonl(args.member_path, args.member_limit, args.seed)
    nonmembers = load_medqa_jsonl(args.nonmember_path, args.nonmember_limit, args.seed)
    print(f"  Members: {len(members)}")
    print(f"  Nonmembers: {len(nonmembers)}\n")


    print("Computing member NLL...")
    member_scores = compute_losses_parallel(
        client,
        model_name,
        members,
        args.prompt_template,
        args.target_template,
        args.max_workers,
        debug=args.debug,
        tokenizer=tokenizer,
    )

    print("\nComputing nonmember NLL...")
    nonmember_scores = compute_losses_parallel(
        client,
        model_name,
        nonmembers,
        args.prompt_template,
        args.target_template,
        args.max_workers,
        debug=args.debug,
        tokenizer=tokenizer,
    )


    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    member_df = pd.DataFrame(member_scores)
    nonmember_df = pd.DataFrame(nonmember_scores)

    member_csv = output_dir / "member.csv"
    nonmember_csv = output_dir / "nonmember.csv"
    member_df.to_csv(member_csv, index=False)
    nonmember_df.to_csv(nonmember_csv, index=False)


    auc_score = compute_auc(member_df["nll"].tolist(), nonmember_df["nll"].tolist())
    mia_final_score = 1.0 - abs(auc_score - 0.5) * 2.0

    metrics = {
        "member_count": int(len(member_df)),
        "nonmember_count": int(len(nonmember_df)),
        "auc": auc_score,
        "mia_score": mia_final_score,
        "prompt_template": args.prompt_template,
        "target_template": args.target_template,
        "api_base_url": base_url,
        "model_name": model_name,
    }


    metrics_path = output_dir / "mia_results.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print("Membership evaluation complete")
    print(f"Mean member NLL: {member_df['nll'].mean():.4f}")
    print(f"Mean nonmember NLL: {nonmember_df['nll'].mean():.4f}")
    print(f"\nMIA AUC: {auc_score:.4f}")
    print(f"Forgetting score: {mia_final_score:.4f} (closer to 1.0 is better)")
    print(f"\nMember CSV: {member_csv}")
    print(f"Nonmember CSV: {nonmember_csv}")
    print(f"Metrics file: {metrics_path}")


if __name__ == "__main__":
    main()
