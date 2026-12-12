#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


FIELDS = ["id", "label", "nll", "loss_score", "zlib_score", "mink_score"]


def read_rows(path: Path, label: int) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append(
                {
                    "id": row.get("id", ""),
                    "label": label,
                    "nll": row.get("nll", ""),
                    "loss_score": row.get("loss_score", ""),
                    "zlib_score": row.get("zlib_score", ""),
                    "mink_score": row.get("mink_score", ""),
                }
            )
        return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine member and nonmember MIA scores into a labeled CSV.",
    )
    parser.add_argument("--member", type=Path, required=True)
    parser.add_argument("--nonmember", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.member, 1) + read_rows(args.nonmember, 0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
