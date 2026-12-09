"""Overlay independently verified post-hoc responses onto technical-missing slots.

Keep the original judgment CSV unchanged. The recovery CSV must contain the same
columns and a separately verified response for each replaced slot.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

KEY = ("dataset", "case_id", "observer", "condition", "repeat_id")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def merge(base: list[dict[str, str]], recovered: list[dict[str, str]]) -> list[dict[str, str]]:
    index = {tuple(row[k] for k in KEY): n for n, row in enumerate(base)}
    if len(index) != len(base):
        raise ValueError("original matrix contains duplicate judgment keys")
    if len({tuple(row[k] for k in KEY) for row in recovered}) != len(recovered):
        raise ValueError("duplicate recovery keys")
    output = [row.copy() for row in base]
    for row in recovered:
        key = tuple(row[k] for k in KEY)
        if key not in index:
            raise ValueError(f"recovery slot absent: {key}")
        old = output[index[key]]
        if old["cwut"] != "T" or row["cwut"] not in {"C", "W", "U"}:
            raise ValueError(f"recovery must replace a technical gap with a valid answer: {key}")
        if old["image_sha256"] != row["image_sha256"]:
            raise ValueError(f"recovery target image changed: {key}")
        if row.get("request_status") != "POST_HOC_TECHNICAL_RECOVERY":
            raise ValueError("recovery provenance status missing")
        if not row.get("result_path") or not row.get("run_id"):
            raise ValueError("recovery response linkage missing")
        if row["prediction"] == "Uncertain":
            expected = "U"
        elif row["prediction"] == row["reference_class"]:
            expected = "C"
        else:
            expected = "W"
        if row["cwut"] != expected or row["reference_class"] != old["reference_class"]:
            raise ValueError(f"recovery score disagrees with reference: {key}")
        output[index[key]] = row.copy()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--recoveries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-seven", action="store_true")
    args = parser.parse_args()
    base_fields, base = read_csv(args.base)
    recovered_fields, recovered = read_csv(args.recoveries)
    if base_fields != recovered_fields:
        raise ValueError("recovery columns differ from original matrix")
    if args.expect_seven and len(recovered) != 7:
        raise ValueError("final v2 overlay expects exactly seven independent recoveries")
    output = merge(base, recovered)
    if args.expect_seven:
        states = Counter(row["cwut"] for row in output)
        if len(output) != 12488 or states != Counter({"C": 8409, "W": 3787, "U": 292}):
            raise ValueError("final v2 matrix counts differ from the frozen result")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=base_fields)
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} judgments; technical gaps: {sum(r['cwut']=='T' for r in output)}")


if __name__ == "__main__":
    main()
