"""Render the frozen common high-SSIM table from its verified source CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def render(rows: list[dict[str, str]]) -> str:
    if len(rows) != 12 or any(row["cases"] != "71" for row in rows):
        raise ValueError("Table 2 requires 12 rows and 71 cases per dataset/observer")
    lines = [
        "% Requires \\usepackage{booktabs}; values are percentage points.",
        "\\begin{table}[t]", "\\centering",
        "\\caption{Baseline-corrected semantic changes in the fixed common high-similarity subset.}",
        "\\label{tab:high-similarity}", "\\small", "\\setlength{\\tabcolsep}{3.2pt}",
        "\\begin{tabular}{lrlcc}", "\\toprule",
        "Dataset / observer & $\\Sigma c_i$ & Method & Excess SER-W [95\\% CI] & Excess SAR-U [95\\% CI] \\\\",
        "\\midrule",
    ]
    for index, row in enumerate(rows):
        if index and index % 3 == 0:
            lines.append("\\addlinespace[2pt]")
        ser = (f"{float(row['ser_pp']):+.2f} "
               f"[{float(row['ser_ci_low_pp']):+.2f}, {float(row['ser_ci_high_pp']):+.2f}]")
        sar = (f"{float(row['sar_pp']):+.2f} "
               f"[{float(row['sar_ci_low_pp']):+.2f}, {float(row['sar_ci_high_pp']):+.2f}]")
        label = f"{row['dataset']} / {row['observer']}" if index % 3 == 0 else ""
        weight = f"{float(row['sum_c']):.1f}" if index % 3 == 0 else ""
        lines.append(f"{label} & {weight} & {row['method']} & {ser} & {sar} " + "\\\\")
    lines.extend([
        "\\bottomrule", "\\end{tabular}",
        "\\par\\smallskip\\footnotesize $n=71$ per dataset and observer; the same patients are used for all three methods. CI: 2,000 patient-level bootstrap resamples.",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("figure_data/table2_high_similarity_data.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/table2_high_similarity.tex"))
    args = parser.parse_args()
    with args.source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(rows), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
