"""Derive method-specific and common SSIM >= 0.95 cohorts from frozen pixel records."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

METHODS = ("sk_bspline5", "bicubic", "lanczos")


def build(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups = defaultdict(dict)
    for row in rows:
        key = row["dataset"], row["case_id"], int(row["low_resolution_width"])
        method = row["reconstruction_method"]
        if method not in METHODS or method in groups[key]:
            raise ValueError(f"duplicate or unknown pixel method for {key}")
        groups[key][method] = float(row["ssim"])
    result = []
    for (dataset, case_id, low_size), scores in sorted(groups.items()):
        if set(scores) != set(METHODS):
            raise ValueError(f"incomplete method trio: {dataset}/{case_id}/{low_size}")
        result.append({
            "dataset": dataset, "case_id": case_id, "low_size": low_size,
            "sk_ssim": scores["sk_bspline5"], "bicubic_ssim": scores["bicubic"],
            "lanczos_ssim": scores["lanczos"],
            "all_three_ge_095": str(all(value >= 0.95 for value in scores.values())),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.pixels.open(newline="", encoding="utf-8") as handle:
        result = build(list(csv.DictReader(handle)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f"Wrote {len(result)} patient/scale rows to {args.out}")


if __name__ == "__main__":
    main()
