from __future__ import annotations
# Copyright (c) 2025 Nikkei Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Release adaptation: precomputed-score evaluation only.
import logging
from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

def get_metrics(scores: list[float], labels: list[int]) -> tuple[float, float, float]:
    # If only one class is present in labels, metrics are undefined
    if len(set(labels)) < 2:
        return float("nan"), float("nan"), float("nan")
    fpr_list, tpr_list, thresholds = roc_curve(labels, scores)
    auroc = auc(fpr_list, tpr_list)
    try:
        fpr95 = fpr_list[np.where(tpr_list >= 0.95)[0][0]]
    except IndexError:
        fpr95 = float("nan")
    try:
        tpr05 = tpr_list[np.where(fpr_list <= 0.05)[0][-1]]
    except IndexError:
        tpr05 = float("nan")
    return auroc, fpr95, tpr05

class PrecomputedEvaluator:


    def __init__(self, data_loader: Any) -> None:
        self.data_loader = data_loader

    def evaluate(self, config: Any) -> pd.DataFrame:


        if self.data_loader.data is None:
            raise ValueError("Data loader has no data for precomputed evaluation.")

        df = self.data_loader.data


        data_conf = config.data
        label_column = data_conf.get("label_column", "label")
        if label_column not in df.columns:
            raise ValueError(
                f"Label column '{label_column}' not found in precomputed data. "
                f"Available columns: {list(df.columns)}"
            )

        labels = df[label_column].tolist()


        preconf = config.config.get("precomputed", {}) if hasattr(
            config, "config"
        ) else {}
        loss_column_default = preconf.get("loss_column", "loss_score")
        zlib_column_default = preconf.get("zlib_column", "zlib_score")
        mink_column_default = preconf.get("mink_column", "mink_score")

        results = defaultdict(list)

        for method_conf in config.methods:
            method_type = method_conf.get("type")
            method_params = method_conf.get("params", {}) or {}


            column_name: str | None = None
            method_name: str | None = None

            if method_type == "loss":
                column_name = loss_column_default
                method_name = "loss"
            elif method_type == "zlib":
                column_name = zlib_column_default
                method_name = "zlib"
            elif method_type == "mink":


                # - mink_{ratio}_score

                ratio = method_params.get("ratio", 0.5)
                method_name = f"mink_{ratio}"

                candidates: list[str] = []
                if mink_column_default:
                    candidates.append(mink_column_default)


                try:
                    ratio_val = float(ratio)

                    ratio_str = str(ratio_val).rstrip("0").rstrip(".")
                except Exception:
                    ratio_str = str(ratio)

                candidates.append(f"mink_{ratio_str}_score")
                candidates.append("mink_score")

                for cand in candidates:
                    if cand in df.columns:
                        column_name = cand
                        break

                if column_name is None:
                    logging.warning(
                        "Precomputed mink column not found for ratio %s. "
                        "Tried candidates: %s. Available columns: %s",
                        ratio,
                        candidates,
                        list(df.columns),
                    )
                    continue
            else:
                logging.warning(
                    "Precomputed mode does not support method type '%s'; skipping.",
                    method_type,
                )
                continue

            if column_name not in df.columns:
                logging.warning(
                    "Precomputed column '%s' not found for method '%s'. "
                    "Available columns: %s",
                    column_name,
                    method_type,
                    list(df.columns),
                )
                continue


            try:
                scores = [float(v) for v in df[column_name].tolist()]
            except Exception as e:
                logging.warning(
                    "Failed to convert column '%s' to float for method '%s': %s",
                    column_name,
                    method_type,
                    e,
                )
                continue


            auroc, fpr95, tpr05 = get_metrics(scores, labels)


            results["method"].append(method_name or method_type)
            results["auroc"].append(f"{auroc:.1%}")
            results["fpr95"].append(f"{fpr95:.1%}")
            results["tpr05"].append(f"{tpr05:.1%}")

        if not results:
            logging.warning("No valid precomputed methods were evaluated.")

        return pd.DataFrame(results)
