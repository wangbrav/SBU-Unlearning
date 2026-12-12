import argparse
import json
from types import SimpleNamespace

import pandas as pd
from sbu.fast_mia.precomputed import PrecomputedEvaluator

def table_mia(auc):
    return {"joint_fast_mia_zlib_auroc": auc, "table_mia_auc": 1 - auc,
            "table_mia_score": 1 - 2 * abs(auc - 0.5)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", required=True, help="CSV containing label, loss_score, zlib_score and mink_score.")
    args = parser.parse_args()
    frame = pd.read_csv(args.scores)
    config = SimpleNamespace(data={"label_column": "label"}, config={},
                             methods=[{"type": "loss"}, {"type": "zlib"}, {"type": "mink", "params": {"ratio": 0.2}}])
    result = PrecomputedEvaluator(SimpleNamespace(data=frame)).evaluate(config)
    percentage = result.loc[result["method"] == "zlib", "auroc"].item()
    print(json.dumps(table_mia(float(percentage.rstrip("%")) / 100), indent=2))


if __name__ == "__main__":
    main()
