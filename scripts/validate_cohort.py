"""Check the public frozen case table and optional private patient linkage."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def validate(rows: list[dict[str, str]], patient_map: list[dict[str, str]] | None) -> dict:
    if len(rows) != 223 or len({(r["dataset"], r["sample_id"]) for r in rows}) != 223:
        raise ValueError("frozen cohort must contain 223 unique sample IDs")
    if len({(r["dataset"], r["official_scan_id"]) for r in rows}) != 223:
        raise ValueError("a source scan appears more than once")
    expected = {
        "kits23": {"small": 19, "medium": 19, "large": 18, "negative": 56},
        "luna16": {"small": 37, "medium": 37, "negative": 37},
    }
    counts = {ds: Counter(r["lesion_size_group"] for r in rows if r["dataset"] == ds)
              for ds in expected}
    if counts != expected or any(not re.fullmatch(r"[0-9a-f]{64}", r["png_sha256"]) for r in rows):
        raise ValueError("cohort strata or frozen input hashes changed")
    status = "PATIENT_LINKAGE_UNVERIFIED"
    if patient_map is not None:
        index = {(r["dataset"], r["official_scan_id"]): r["patient_key"] for r in patient_map}
        if len(index) != len(patient_map) or any(not value for value in index.values()):
            raise ValueError("invalid patient-linkage file")
        keys = [index[(r["dataset"], r["official_scan_id"])] for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("cohort contains repeated patient linkage keys")
        status = "PATIENT_INDEPENDENCE_VERIFIED"
    return {"status": status, "cases": len(rows),
            "strata": {ds: dict(counter) for ds, counter in counts.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/formal_cases.csv"))
    parser.add_argument("--patient-map", type=Path,
                        help="Private CSV with dataset,official_scan_id,patient_key")
    args = parser.parse_args()
    print(json.dumps(validate(read_csv(args.manifest),
                              read_csv(args.patient_map) if args.patient_map else None), sort_keys=True))


if __name__ == "__main__":
    main()
