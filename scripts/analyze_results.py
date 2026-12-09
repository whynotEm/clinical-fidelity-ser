#!/usr/bin/env python3
"""Analyze real final-v2 multiscale judgments without model requests.

Input must include two independent repeats for Original A, Original B and every
evaluated reconstruction. Incomplete cases remain excluded from a weighted SER
denominator rather than being recoded as medical Uncertain.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_fidelity.evaluation.multiscale_semantics import (  # noqa: E402
    expected_transitions,
    paired_bootstrap,
    rate,
    weighted_excess,
)

FIELDS = ("dataset", "case_id", "patient_id", "observer", "condition", "repeat_id",
          "reference_class", "prediction", "cwut", "lesion_size_group")
LABELS = {
    "kits23": ("TumorVisible", "NoVisibleTumor"),
    "luna16": ("NoduleVisible", "NoVisibleNodule"),
}
METHODS = ("sk_bspline5", "bicubic", "lanczos")


def condition_identity(condition: str) -> tuple[int, str] | None:
    if condition.startswith("SK_B5_"):
        method = "sk_bspline5"
    elif condition.startswith("Bicubic_"):
        method = "bicubic"
    elif condition.startswith("Lanczos_"):
        method = "lanczos"
    else:
        return None
    if condition.endswith("_mild_455"):
        return 455, method
    for suffix, size in (("_2x", 256), ("_3x", 171), ("_4x", 128)):
        if condition.endswith(suffix):
            return size, method
    return None


def validate_judgment(row: dict) -> None:
    if row["dataset"] not in LABELS:
        raise ValueError("unknown dataset")
    positive, negative = LABELS[row["dataset"]]
    if row["reference_class"] not in (positive, negative):
        raise ValueError("unknown reference class")
    prediction = row["prediction"]
    expected = (
        "T" if not prediction else "U" if prediction == "Uncertain"
        else "C" if prediction == row["reference_class"]
        else "W" if prediction in (positive, negative) else "INVALID"
    )
    if row["cwut"] != expected:
        raise ValueError("prediction and C/W/U/T disagree")


def interaction_ci(
    first: list[tuple], second: list[tuple], *, draws: int = 2000
) -> tuple[float, float] | None:
    if not first or not second:
        return None
    rng = np.random.default_rng(20261119)
    estimates = []
    for _ in range(draws):
        a = [first[i] for i in rng.integers(0, len(first), len(first))]
        b = [second[i] for i in rng.integers(0, len(second), len(second))]
        first_value, _, _ = weighted_excess(a)
        second_value, _, _ = weighted_excess(b)
        if first_value is not None and second_value is not None:
            estimates.append(first_value - second_value)
    return (
        (float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5)))
        if len(estimates) >= 100 else None
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stream.getvalue())


def analyze(path: Path, out: Path, pixel_common_path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError(f"judgment table needs fields: {FIELDS}")
        rows = list(reader)
    if not rows:
        raise ValueError("no real model judgments provided")
    grouped = defaultdict(dict)
    identity = {}
    patient_cases = {}
    condition_counts = defaultdict(Counter)
    for row in rows:
        validate_judgment(row)
        key = row["dataset"], row["case_id"], row["observer"]
        condition = row["condition"]
        if condition not in {"Original_A", "Original_B"} and condition_identity(condition) is None:
            raise ValueError("unknown reconstruction condition")
        repeat = int(row["repeat_id"])
        if repeat not in (1, 2) or repeat in grouped[key].get(condition, {}):
            raise ValueError("duplicate or invalid repeat")
        case = row["dataset"], row["case_id"]
        metadata = (row["patient_id"], row["reference_class"], row["lesion_size_group"])
        if case in identity and identity[case] != metadata:
            raise ValueError("case identity or reference changed across judgments")
        identity[case] = metadata
        patient = row["dataset"], row["patient_id"]
        if patient in patient_cases and patient_cases[patient] != row["case_id"]:
            raise ValueError("one patient appears as two case IDs")
        patient_cases[patient] = row["case_id"]
        grouped[key].setdefault(condition, {})[repeat] = row
        count_key = row["dataset"], row["observer"], condition, row["lesion_size_group"]
        condition_counts[count_key][row["cwut"]] += 1
    summary = defaultdict(list)
    method_cases = defaultdict(dict)
    transitions = []
    for (dataset, case_id, observer), conditions in grouped.items():
        a = conditions.get("Original_A", {})
        b = conditions.get("Original_B", {})
        if len(a) != 2 or len(b) != 2:
            continue
        original = [a[i]["cwut"] for i in (1, 2)]
        reference = a[1]["reference_class"]
        stratum = a[1]["lesion_size_group"]
        c = rate(original, "C")
        base_w = rate([b[i]["cwut"] for i in (1, 2)], "W")
        base_u = rate([b[i]["cwut"] for i in (1, 2)], "U")
        for condition, repeats in conditions.items():
            if condition in {"Original_A", "Original_B"} or len(repeats) != 2:
                continue
            target = [repeats[i]["cwut"] for i in (1, 2)]
            w, u = rate(target, "W"), rate(target, "U")
            key = dataset, observer, condition, stratum
            summary[key].append((c, base_w, w, base_u, u))
            method_identity = condition_identity(condition)
            if method_identity is not None:
                low_size, method = method_identity
                method_cases[dataset, observer, stratum, low_size][case_id, method] = (
                    c, base_w, w, base_u, u
                )
            pair = expected_transitions(original, target)
            if pair is not None:
                transitions.append({"dataset": dataset, "case_id": case_id,
                                    "observer": observer, "condition": condition,
                                    "reference_class": reference,
                                    "lesion_size_group": stratum,
                                    "c_weight": c,
                                    "correct_to_wrong_weight": pair.get("C->W", 0),
                                    "correct_to_uncertain_weight": pair.get("C->U", 0),
                                    "wrong_to_correct_weight": pair.get("W->C", 0),
                                    "uncertain_to_correct_weight": pair.get("U->C", 0),
                                    "all_transitions_json": json.dumps(pair, sort_keys=True)})
    result = []
    overall = defaultdict(list)
    for (dataset, observer, condition, stratum), cases in sorted(summary.items()):
        overall[dataset, observer, condition].extend(cases)
        ser_cases = [(c, b, w) for c, b, w, _, _ in cases]
        sar_cases = [(c, b, u) for c, _, _, b, u in cases]
        ser, weight, complete = weighted_excess(ser_cases)
        sar, _, _ = weighted_excess(sar_cases)
        result.append({"dataset": dataset, "observer": observer,
                       "condition": condition, "lesion_size_group": stratum,
                       "cases_total": len(cases), "cases_complete": complete,
                       "sum_c": weight, "excess_ser_w": ser,
                       "ser_bootstrap_95ci": paired_bootstrap(ser_cases),
                       "excess_sar_u": sar,
                       "sar_bootstrap_95ci": paired_bootstrap(sar_cases),
                       "original_c0": sum(c == 0 for c, *_ in cases),
                       "original_c05": sum(c == .5 for c, *_ in cases),
                       "original_c1": sum(c == 1 for c, *_ in cases)})
    write_csv(out / "multiscale_ser_sar.csv", result)
    overall_rows = []
    for (dataset, observer, condition), cases in sorted(overall.items()):
        ser_cases = [(c, b, w) for c, b, w, _, _ in cases]
        sar_cases = [(c, b, u) for c, _, _, b, u in cases]
        ser, weight, complete = weighted_excess(ser_cases)
        sar, _, _ = weighted_excess(sar_cases)
        overall_rows.append({
            "dataset": dataset, "observer": observer, "condition": condition,
            "cases_complete": complete, "sum_c": weight,
            "excess_ser_w": ser, "ser_bootstrap_95ci": paired_bootstrap(ser_cases),
            "excess_sar_u": sar, "sar_bootstrap_95ci": paired_bootstrap(sar_cases),
        })
    write_csv(out / "multiscale_ser_sar_overall.csv", overall_rows)
    write_csv(out / "multiscale_cwu_transitions.csv", transitions)
    with pixel_common_path.open(newline="", encoding="utf-8") as stream:
        pixel_rows = list(csv.DictReader(stream))
    common_cases = {
        (r["dataset"], r["case_id"], int(r["low_size"]))
        for r in pixel_rows if r["all_three_ge_095"] == "True"
    }
    method_ssim_column = {
        "sk_bspline5": "sk_ssim", "bicubic": "bicubic_ssim",
        "lanczos": "lanczos_ssim",
    }
    method_high_cases = {
        (r["dataset"], r["case_id"], int(r["low_size"]), method)
        for r in pixel_rows for method, column in method_ssim_column.items()
        if float(r[column]) >= .95
    }
    classification = []
    for (dataset, observer, condition, stratum), counts in sorted(condition_counts.items()):
        positive = LABELS[dataset][0]
        valid = counts["C"] + counts["W"] + counts["U"]
        classification.append({"dataset": dataset, "observer": observer,
                               "condition": condition, "lesion_size_group": stratum,
                               "reference_class": positive if stratum != "negative"
                               else LABELS[dataset][1],
                               "C": counts["C"], "W": counts["W"],
                               "U": counts["U"], "T": counts["T"],
                               "valid_answers": valid,
                               "detection_or_negative_correct_rate": counts["C"] / valid
                               if valid else None})
    write_csv(out / "multiscale_classification_rates.csv", classification)
    paired = []
    high_summary = []
    all_method_cases = defaultdict(dict)
    for (dataset, observer, stratum, size), cases in method_cases.items():
        for case_method, values in cases.items():
            all_method_cases[dataset, observer, size][case_method] = values
    for (dataset, observer, stratum, size), cases in sorted(method_cases.items()):
        all_ids = {case_id for case_id, _ in cases}
        for subset in ("all_cases", "common_ssim_ge_095"):
            case_ids = sorted(
                case_id for case_id in all_ids
                if subset == "all_cases" or (dataset, case_id, size) in common_cases
            )
            if subset == "common_ssim_ge_095":
                for method in METHODS:
                    values = [cases[case_id, method] for case_id in case_ids
                              if (case_id, method) in cases]
                    for kind, base, target in (("SER_W", 1, 2), ("SAR_U", 3, 4)):
                        weighted = [(v[0], v[base], v[target]) for v in values]
                        value, weight, complete = weighted_excess(weighted)
                        high_summary.append({
                            "dataset": dataset, "observer": observer,
                            "lesion_size_group": stratum, "low_size": size,
                            "method": method, "metric": kind,
                            "pixel_eligible_cases": sum(
                                (dataset, case_id, size) in common_cases
                                and identity[dataset, case_id][2] == stratum
                                for ds, case_id in identity if ds == dataset
                            ),
                            "complete_cases": complete, "sum_c": weight,
                            "excess_value": value,
                            "bootstrap_95ci": paired_bootstrap(weighted),
                        })
            for comparator in METHODS[1:]:
                matched = [(cases[case_id, "sk_bspline5"], cases[case_id, comparator])
                           for case_id in case_ids
                           if (case_id, "sk_bspline5") in cases
                           and (case_id, comparator) in cases]
                for kind, position in (("SER_W", 2), ("SAR_U", 4)):
                    weighted = []
                    for sk, comp in matched:
                        if sk[0] != comp[0] or sk[1] != comp[1] or sk[3] != comp[3]:
                            raise ValueError("paired methods have different Original A/B weights")
                        weighted.append((sk[0], comp[position], sk[position]))
                    difference, weight, complete = weighted_excess(weighted)
                    paired.append({"dataset": dataset, "observer": observer,
                                   "lesion_size_group": stratum, "low_size": size,
                                   "subset": subset,
                                   "comparison": f"sk_bspline5_minus_{comparator}",
                                   "metric": kind, "cases": complete, "sum_c": weight,
                                   "paired_difference": difference,
                                   "bootstrap_95ci": paired_bootstrap(weighted)})
    for (dataset, observer, size), cases in sorted(all_method_cases.items()):
        eligible = {case_id for ds, case_id, low_size in common_cases
                    if ds == dataset and low_size == size}
        for method in METHODS:
            values = [value for (case_id, current_method), value in cases.items()
                      if case_id in eligible and current_method == method]
            for kind, base, target in (("SER_W", 1, 2), ("SAR_U", 3, 4)):
                weighted = [(v[0], v[base], v[target]) for v in values]
                excess, weight, complete = weighted_excess(weighted)
                high_summary.append({
                    "dataset": dataset, "observer": observer,
                    "lesion_size_group": "all", "low_size": size,
                    "method": method, "metric": kind,
                    "pixel_eligible_cases": len(eligible),
                    "complete_cases": complete, "sum_c": weight,
                    "excess_value": excess,
                    "bootstrap_95ci": paired_bootstrap(weighted),
                })
    write_csv(out / "multiscale_method_paired_differences.csv", paired)
    write_csv(out / "multiscale_high_ssim_ser_sar.csv", high_summary)
    per_method_high = []
    for (dataset, observer, size), cases in sorted(all_method_cases.items()):
        for method in METHODS:
            eligible = {
                case_id for ds, case_id, low_size, current_method in method_high_cases
                if ds == dataset and low_size == size and current_method == method
            }
            values = [value for (case_id, current_method), value in cases.items()
                      if case_id in eligible and current_method == method]
            for kind, base, target in (("SER_W", 1, 2), ("SAR_U", 3, 4)):
                weighted = [(v[0], v[base], v[target]) for v in values]
                excess, weight, complete = weighted_excess(weighted)
                per_method_high.append({
                    "dataset": dataset, "observer": observer,
                    "lesion_size_group": "all", "low_size": size,
                    "method": method, "metric": kind,
                    "pixel_eligible_cases": len(eligible),
                    "complete_cases": complete, "sum_c": weight,
                    "excess_value": excess,
                    "bootstrap_95ci": paired_bootstrap(weighted),
                })
    write_csv(out / "multiscale_per_method_high_ssim_ser_sar.csv", per_method_high)
    interactions = []
    strata_pair = {"kits23": ("small", "large"), "luna16": ("small", "medium")}
    for dataset, (small, larger) in strata_pair.items():
        observers = {key[1] for key in method_cases if key[0] == dataset}
        sizes = {key[3] for key in method_cases if key[0] == dataset}
        for observer in sorted(observers):
            for size in sorted(sizes):
                for comparator in METHODS[1:]:
                    for kind, position in (("SER_W", 2), ("SAR_U", 4)):
                        samples = []
                        for stratum in (small, larger):
                            values = method_cases.get((dataset, observer, stratum, size), {})
                            case_ids = {case_id for case_id, _ in values}
                            samples.append([
                                (values[case_id, "sk_bspline5"][0],
                                 values[case_id, comparator][position],
                                 values[case_id, "sk_bspline5"][position])
                                for case_id in sorted(case_ids)
                                if (case_id, "sk_bspline5") in values
                                and (case_id, comparator) in values
                            ])
                        a, _, _ = weighted_excess(samples[0])
                        b, _, _ = weighted_excess(samples[1])
                        interactions.append({
                            "dataset": dataset, "observer": observer, "low_size": size,
                            "comparison": f"sk_bspline5_minus_{comparator}",
                            "metric": kind, "stratum_contrast": f"{small}_minus_{larger}",
                            "first_cases": len(samples[0]), "second_cases": len(samples[1]),
                            "difference_of_paired_differences": a - b
                            if a is not None and b is not None else None,
                            "bootstrap_95ci": interaction_ci(samples[0], samples[1]),
                        })
    write_csv(out / "multiscale_size_interaction.csv", interactions)
    return {"input_judgments": len(rows), "case_observer_groups": len(grouped),
            "ser_sar_rows": len(result), "overall_rows": len(overall_rows),
            "transition_rows": len(transitions),
            "classification_rows": len(classification), "paired_rows": len(paired),
            "high_ssim_rows": len(high_summary),
            "per_method_high_ssim_rows": len(per_method_high),
            "size_interaction_rows": len(interactions),
            "technical_states": Counter(r["cwut"] for r in rows).get("T", 0),
            "api_requests": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pixel-common", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.judgments, args.out, args.pixel_common), sort_keys=True))
