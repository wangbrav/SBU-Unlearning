#!/usr/bin/env python3

import json
import sys
import argparse
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
from sbu.paths import OUTPUT


def load_experiment_result(result_file: Path) -> Optional[Dict]:

    if not result_file.exists():
        return None
    try:
        with open(result_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"  Warning: cannot load {result_file}: {e}")
        return None


def extract_metrics(result: Dict) -> Dict[str, float]:

    metrics = {}


    mia = result.get("stages", {}).get("llm_mia", {})
    metrics["mia_auc"] = mia.get("auc")
    metrics["mia_score"] = mia.get("mia_score")
    metrics["delta_nll"] = mia.get("delta_nll")
    metrics["cohens_d"] = mia.get("cohens_d")
    metrics["mean_member_nll"] = mia.get("mean_member_nll")
    metrics["mean_nonmember_nll"] = mia.get("mean_nonmember_nll")


    if metrics["mia_auc"] is not None:
        metrics["mia_auc_distance"] = abs(metrics["mia_auc"] - 0.5)


    joint = result.get("stages", {}).get("joint_evaluation", {})
    for dataset in ["forget", "test"]:
        if dataset in joint:
            metrics[f"acc_{dataset}"] = joint[dataset].get("accuracy")

    return metrics


def collect_all_results(results_dir: Path) -> pd.DataFrame:

    rows = []


    for tag_dir in sorted(results_dir.iterdir()):
        if not tag_dir.is_dir():
            continue

        tag = tag_dir.name


        params = parse_tag(tag)
        if params is None:
            continue


        for seed_dir in sorted(tag_dir.iterdir()):
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue

            seed = int(seed_dir.name.split("_")[1])


            result_file = seed_dir / "experiment_result.json"
            result = load_experiment_result(result_file)

            if result is None or result.get("status") != "success":
                continue


            metrics = extract_metrics(result)


            row = {
                "tag": tag,
                "seed": seed,
                **params,
                **metrics
            }
            rows.append(row)

    return pd.DataFrame(rows)


def parse_tag(tag: str) -> Optional[Dict[str, Any]]:

    try:
        parts = tag.split("_")
        params = {}
        for part in parts:
            if part.startswith("klw"):
                params["kl_weight"] = float(part[3:].replace("p", "."))
            elif part.startswith("cew"):
                params["ce_weight"] = float(part[3:].replace("p", "."))
            elif part.startswith("tau"):
                params["temperature"] = float(part[3:].replace("p", "."))
            elif part.startswith("ef"):
                params["entropy_fallback"] = part[2] == "1"
        return params
    except Exception:
        return None


def aggregate_by_tag(df: pd.DataFrame) -> pd.DataFrame:


    metric_cols = [col for col in df.columns if col.startswith(("mia_", "acc_", "delta_", "cohens_"))]
    param_cols = ["kl_weight", "ce_weight", "temperature", "entropy_fallback"]


    grouped = df.groupby("tag")

    rows = []
    for tag, group in grouped:
        row = {"tag": tag, "n_seeds": len(group)}


        for col in param_cols:
            if col in group.columns:
                row[col] = group[col].iloc[0]


        for col in metric_cols:
            if col in group.columns:
                values = group[col].dropna()
                if len(values) > 0:
                    mean = values.mean()
                    std = values.std() if len(values) > 1 else 0
                    row[f"{col}_mean"] = mean
                    row[f"{col}_std"] = std
                    row[f"{col}_str"] = f"{mean:.4f}±{std:.4f}"

        rows.append(row)

    return pd.DataFrame(rows)


def generate_comparison_table(agg_df: pd.DataFrame, output_dir: Path):

    output_dir.mkdir(parents=True, exist_ok=True)


    key_cols = ["tag", "kl_weight", "ce_weight", "temperature", "entropy_fallback", "n_seeds"]
    metric_cols = ["mia_auc_str", "mia_score_str", "acc_forget_str", "acc_test_str"]


    available_cols = key_cols + [c for c in metric_cols if c in agg_df.columns]

    table_df = agg_df[available_cols].copy()


    rename_map = {
        "mia_auc_str": "MIA AUC",
        "mia_score_str": "MIA Score",
        "acc_forget_str": "Forget Acc",
        "acc_test_str": "Test Acc",
    }
    table_df = table_df.rename(columns=rename_map)


    csv_path = output_dir / "ablation_comparison.csv"
    table_df.to_csv(csv_path, index=False)
    print(f"Saved CSV: {csv_path}")


    md_path = output_dir / "ablation_comparison.md"
    with open(md_path, 'w') as f:
        f.write("# Parameter ablation results\n\n")
        f.write(f"Generated: {pd.Timestamp.now().isoformat()}\n\n")


        for ef in [False, True]:
            subset = table_df[table_df["entropy_fallback"] == ef]
            if len(subset) == 0:
                continue

            mode = "Entropy maximization" if ef else "KL divergence"
            f.write(f"## {mode}\n\n")
            f.write(subset.to_markdown(index=False))
            f.write("\n\n")

    print(f"Saved Markdown: {md_path}")


def generate_heatmap_data(agg_df: pd.DataFrame, output_dir: Path):


    subset = agg_df[
        (agg_df["entropy_fallback"] == False) &
        (agg_df["ce_weight"] == 1.0)
    ].copy()

    if len(subset) == 0:
        print("  Skipping heatmap data. No matching records.")
        return


    metrics = ["acc_test_mean", "acc_retain_mean", "mia_auc_mean"]

    for metric in metrics:
        if metric not in subset.columns:
            continue

        pivot = subset.pivot_table(
            index="kl_weight",
            columns="temperature",
            values=metric,
            aggfunc="first"
        )


        csv_path = output_dir / f"heatmap_{metric}.csv"
        pivot.to_csv(csv_path)
        print(f"Saved heatmap data: {csv_path}")


def generate_summary_report(agg_df: pd.DataFrame, output_dir: Path):

    report_path = output_dir / "ablation_summary_report.md"

    with open(report_path, 'w') as f:
        f.write("# Parameter ablation summary\n\n")


        f.write("## 1. Overview\n\n")
        f.write(f"- Configurations: {len(agg_df)}\n")
        f.write(f"- KL divergence: {len(agg_df[agg_df['entropy_fallback'] == False])}\n")
        f.write(f"- Entropy maximization: {len(agg_df[agg_df['entropy_fallback'] == True])}\n\n")


        f.write("## 2. Best configuration by metric\n\n")


        best_metrics = [
            ("acc_test_mean", "Highest test accuracy", True),
            ("acc_retain_mean", "Highest retain accuracy", True),
            ("mia_auc_distance_mean", "MIA AUC closest to 0.5", False),
        ]


        if "mia_auc_mean" in agg_df.columns:
            agg_df["mia_auc_distance_mean"] = abs(agg_df["mia_auc_mean"] - 0.5)

        for metric, desc, ascending in best_metrics:
            if metric not in agg_df.columns:
                continue

            sorted_df = agg_df.sort_values(metric, ascending=not ascending)
            best = sorted_df.iloc[0]

            f.write(f"### {desc}\n\n")
            f.write(f"- **Configuration**: {best['tag']}\n")
            f.write(f"- kl_weight={best['kl_weight']}, ce_weight={best['ce_weight']}, "
                    f"temperature={best['temperature']}, entropy_fallback={best['entropy_fallback']}\n")
            f.write(f"- {metric}: {best[metric]:.4f}\n\n")


        f.write("## 3. Parameter sensitivity\n\n")


        if "kl_weight" in agg_df.columns and "acc_test_mean" in agg_df.columns:
            f.write("### Effect of kl_weight\n\n")
            kl_analysis = agg_df[
                (agg_df["entropy_fallback"] == False) &
                (agg_df["ce_weight"] == 1.0) &
                (agg_df["temperature"] == 2.0)
            ][["kl_weight", "acc_test_mean", "acc_retain_mean", "mia_auc_mean"]]

            if len(kl_analysis) > 0:
                f.write(kl_analysis.sort_values("kl_weight").to_markdown(index=False))
                f.write("\n\n")


        if "temperature" in agg_df.columns:
            f.write("### Effect of temperature\n\n")
            tau_analysis = agg_df[
                (agg_df["entropy_fallback"] == False) &
                (agg_df["ce_weight"] == 1.0) &
                (agg_df["kl_weight"] == 1.5)
            ][["temperature", "acc_test_mean", "acc_retain_mean", "mia_auc_mean"]]

            if len(tau_analysis) > 0:
                f.write(tau_analysis.sort_values("temperature").to_markdown(index=False))
                f.write("\n\n")


    print(f"Saved summary: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Summarize parameter ablation results")
    parser.add_argument("--results-dir", type=str, help="Directory containing ablation results")
    parser.add_argument("--output-dir", type=str, help="Output directory")
    parser.add_argument("--forget-size", type=int, default=1000, help="Forget-set size")

    args = parser.parse_args()


    if args.results_dir:
        results_dir = Path(args.results_dir)
    else:
        results_dir = OUTPUT / f"ablation_results_forget{args.forget_size}"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = results_dir / "summary"

    print("Parameter ablation summary")
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")


    if not results_dir.exists():
        print(f"[ERROR] Results directory does not exist: {results_dir}")
        sys.exit(1)


    print("\n[1/4] Collecting results...")
    df = collect_all_results(results_dir)
    print(f"  Collected {len(df)} records")

    if len(df) == 0:
        print("[ERROR] No valid results found")
        sys.exit(1)


    raw_csv = output_dir / "raw_results.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_csv, index=False)
    print(f"  Saved raw data: {raw_csv}")


    print("\n[2/4] Aggregating statistics...")
    agg_df = aggregate_by_tag(df)
    agg_csv = output_dir / "aggregated_results.csv"
    agg_df.to_csv(agg_csv, index=False)
    print(f"  Saved aggregate data: {agg_csv}")


    print("\n[3/4] Generating comparison tables...")
    generate_comparison_table(agg_df, output_dir)


    print("\n[4/4] Generating heatmap data and summary...")
    generate_heatmap_data(agg_df, output_dir)
    generate_summary_report(agg_df, output_dir)

    print("Aggregation complete.")
    print(f"Output directory: {output_dir}")
    print("Generated files:")
    for f in sorted(output_dir.iterdir()):
        print(f"  - {f.name}")


if __name__ == "__main__":
    main()
