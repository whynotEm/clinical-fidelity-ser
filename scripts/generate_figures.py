#!/usr/bin/env python3
"""Regenerate the final-v2 paper figures from lightweight source tables and local CTs.

Figures 2 and 4 need only public aggregate CSVs. Figure 3 additionally requires
four original/reconstructed official CT PNGs that match the frozen SHA-256 values.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

DATASETS = ("kits23", "luna16")
DS_LABEL = {"kits23": "KiTS23", "luna16": "LUNA16"}
SCALES = (455, 256, 171, 128)
METHODS = ("sk_bspline5", "bicubic", "lanczos")
METHOD_LABEL = {"sk_bspline5": "SK", "bicubic": "Bicubic", "lanczos": "Lanczos"}
COLORS = {"sk_bspline5": "#4C78A8", "bicubic": "#E19A47", "lanczos": "#459989"}
TICKS = ("1.125×", "2×", "2.994×", "4×")
OUT = Path("outputs/figures")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("low_size", "psnr_mean", "ssim_mean", "ssim_median",
                    "excess_ser_w_pp", "ser_ci_low_pp", "ser_ci_high_pp",
                    "excess_sar_u_pp", "sar_ci_low_pp", "sar_ci_high_pp",
                    "paired_difference_pp"):
            if key in row:
                row[key] = int(row[key]) if key == "low_size" else float(row[key])
    return rows


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def plot_figure2(pixels: list[dict], semantic: list[dict]) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 2, figsize=(7.35, 8.6), sharex="col")
    fig.subplots_adjust(left=.105, right=.985, top=.945, bottom=.15, hspace=.27, wspace=.19)
    x = np.arange(4)
    for col, ds in enumerate(DATASETS):
        for method in METHODS:
            p = [next(r for r in pixels if r["dataset"] == ds and r["low_size"] == low
                      and r["method"] == method) for low in SCALES]
            c = COLORS[method]
            axes[0, col].plot(x, [r["psnr_mean"] for r in p], color=c, marker="o", ms=4, lw=1.5)
            axes[1, col].plot(x, [r["ssim_mean"] for r in p], color=c, marker="o", ms=3.5, lw=1.5)
            axes[1, col].plot(x, [r["ssim_median"] for r in p], color=c, marker="s", ms=3.2,
                              lw=1.1, ls="--", alpha=.85)
            for obs in ("No-RAG", "RAG"):
                s = [next(r for r in semantic if r["dataset"] == ds and r["low_size"] == low
                          and r["method"] == method and r["observer"] == obs) for low in SCALES]
                offset = -.045 if obs == "No-RAG" else .045
                for row_index, key, lo, hi in (
                    (2, "excess_ser_w_pp", "ser_ci_low_pp", "ser_ci_high_pp"),
                    (3, "excess_sar_u_pp", "sar_ci_low_pp", "sar_ci_high_pp"),
                ):
                    y = np.array([r[key] for r in s])
                    lowerr = np.maximum(0, y - np.array([r[lo] for r in s]))
                    higherr = np.maximum(0, np.array([r[hi] for r in s]) - y)
                    axes[row_index, col].errorbar(x + offset, y, yerr=np.vstack([lowerr, higherr]),
                                                  color=c, marker="o" if obs == "No-RAG" else "D",
                                                  mfc="white" if obs == "No-RAG" else c,
                                                  mec=c, ms=3.7, lw=1.15,
                                                  ls="--" if obs == "No-RAG" else "-",
                                                  capsize=1.5, elinewidth=.8, zorder=3)
        axes[0, col].set_title(f"{DS_LABEL[ds]}  (n={112 if ds == 'kits23' else 111})", fontsize=10)
        axes[1, col].axhline(.95, color="#555555", lw=.85, ls=":")
        axes[2, col].axhline(0, color="#555555", lw=.85)
        axes[3, col].axhline(0, color="#555555", lw=.85)
        for ri in range(4):
            axes[ri, col].text(-.014, 1.035, f"({chr(ord('a') + ri * 2 + col)})",
                               transform=axes[ri, col].transAxes, ha="right", va="bottom",
                               fontsize=8.5, fontweight="bold", clip_on=False)
            axes[ri, col].grid(axis="y", color="#e4e4e4", lw=.45)
            axes[ri, col].set_xlim(-.15, 3.15)
            axes[ri, col].set_xticks(x, TICKS)
        axes[3, col].set_xlabel("Reconstruction scale")
    for ri, label in enumerate(("PSNR (dB)", "SSIM", "Excess SER-W (pp)", "Excess SAR-U (pp)")):
        axes[ri, 0].set_ylabel(label)
        ymin = min(ax.get_ylim()[0] for ax in axes[ri])
        ymax = max(ax.get_ylim()[1] for ax in axes[ri])
        axes[ri, 0].set_ylim(ymin, ymax)
        axes[ri, 1].set_ylim(ymin, ymax)
    method_handles = [Line2D([0], [0], color=COLORS[m], lw=1.8,
                             label=METHOD_LABEL[m]) for m in METHODS]
    style_handles = [
        Line2D([0], [0], color="#333", marker="o", ls="-", label="Pixel mean"),
        Line2D([0], [0], color="#333", marker="s", ls="--", label="SSIM median"),
        Line2D([0], [0], color="#333", marker="o", mfc="white", ls="--", label="No-RAG"),
        Line2D([0], [0], color="#333", marker="D", ls="-", label="RAG"),
    ]
    fig.legend(handles=method_handles, loc="lower center", bbox_to_anchor=(.5, .057),
               ncol=3, frameon=False, handlelength=2.5, columnspacing=2.4, fontsize=8.4)
    fig.legend(handles=style_handles, loc="lower center", bbox_to_anchor=(.5, .008),
               ncol=4, frameon=False, handlelength=2.3, columnspacing=1.45, fontsize=8.4)
    fig.savefig(OUT / "figure2_multiscale_fidelity.png", dpi=600)
    fig.savefig(OUT / "figure2_multiscale_fidelity.pdf")
    plt.close(fig)


def plot_figure4(rows: list[dict]) -> None:
    lim = max(abs(float(r["paired_difference_pp"])) for r in rows)
    lim = max(15, 5 * math.ceil(lim / 5))
    cmap = plt.get_cmap("RdBu")
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 6.7))
    fig.subplots_adjust(left=.18, right=.89, top=.93, bottom=.12, hspace=.42, wspace=.38)
    for panel_index, (ax, (ds, obs)) in enumerate(
        zip(axes.flat, ((d, o) for d in DATASETS for o in ("No-RAG", "RAG")), strict=True)
    ):
        strata = ("small", "medium", "large") if ds == "kits23" else ("small", "medium")
        if ds == "kits23":
            stratum_label = {"small": "Small", "medium": "Intermediate", "large": "Large"}
        else:
            stratum_label = {"small": "Small (3–<6 mm)", "medium": "Larger (6–10 mm)"}
        ylabels = [f"{stratum_label[group]}\nSK−{other}"
                   for group in strata for other in ("Bicubic", "Lanczos")]
        a = np.zeros((len(ylabels), 4))
        for i, group in enumerate(strata):
            for j, other in enumerate(("Bicubic", "Lanczos")):
                for x, low in enumerate(SCALES):
                    found = [r for r in rows if r["dataset"] == ds and r["observer"] == obs
                             and r["lesion_size_group"] == group and r["low_size"] == low
                             and r["comparison"] == f"SK minus {other}"]
                    if len(found) != 1:
                        raise ValueError("Figure 4 has an incomplete paired comparison grid")
                    a[2 * i + j, x] = found[0]["paired_difference_pp"]
        im = ax.imshow(a, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(4), TICKS)
        ax.set_yticks(range(len(ylabels)), ylabels if obs == "No-RAG" else [""] * len(ylabels))
        ax.tick_params(length=0, labelsize=8)
        ax.set_title(f"({chr(ord('a') + panel_index)}) {DS_LABEL[ds]} · {obs}",
                     fontsize=9.3, loc="left")
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                value = a[i, j]
                label = "0" if abs(value) < 1e-9 else f"{value:+.1f}"
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if abs(value) > lim * .63 else "#222222", fontsize=8)
        ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(ylabels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=.8)
        ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=.026, pad=.025)
    cbar.set_label("Detection-rate difference (pp)", fontsize=8)
    fig.savefig(OUT / "figure4_lesion_size_dependence.png", dpi=600)
    fig.savefig(OUT / "figure4_lesion_size_dependence.pdf")
    plt.close(fig)



def plot_figure3(cases: list[dict], image_root: Path) -> None:
    if len(cases) != 4 or [row["panel"] for row in cases] != list("abcd"):
        raise ValueError("four ordered frozen case rows are required")
    fig = plt.figure(figsize=(7.45, 8.0), layout="constrained")
    subfigs = fig.subfigures(2, 2, wspace=.025, hspace=.055)
    events = ("Recognition loss", "Recognition loss", "Recognition recovery", "New uncertainty")
    for row, event, subfig in zip(cases, events, subfigs.flat, strict=True):
        ds, case = row["dataset"], row["case_id"]
        original = image_root / row["original_image_path"]
        reconstructed = image_root / row["reconstructed_image_path"]
        if not original.exists():
            original = image_root / "data" / "inputs" / ds / f"{case}.png"
        if not reconstructed.exists():
            name = {"SK": "sk_bspline5", "Bicubic": "bicubic", "Lanczos": "lanczos"}[row["method"]]
            reconstructed = image_root / "data" / "reconstructions" / ds / "low_455" / f"{case}_{name}.png"
        if sha(original) != row["original_image_hash"] or sha(reconstructed) != row["reconstructed_image_hash"]:
            raise ValueError(f"frozen Figure 3 PNG hash differs: {case}")
        images = []
        for path in (original, reconstructed):
            with Image.open(path) as handle:
                image = np.asarray(handle.convert("L"))
            if image.shape != (512, 512):
                raise ValueError(f"Figure 3 image dimensions differ: {case}")
            images.append(image)
        x0, y0, x1, y1 = ast.literal_eval(row["roi_xyxy"])
        if (x1-x0, y1-y0) != (96, 96):
            raise ValueError(f"frozen Figure 3 ROI differs: {case}")
        subfig.suptitle(
            f"({row['panel']}) {event}\n{DS_LABEL[ds]} {case}  ·  "
            f"{float(row['lesion_size']):.2f} {row['lesion_unit']}  ·  {row['observer']}",
            x=.01, ha="left", fontsize=9.0, fontweight="bold", linespacing=1.1,
        )
        axes = subfig.subplots(2, 2, gridspec_kw={"height_ratios": [1, .50], "hspace": 0, "wspace": .04})
        for column, image in enumerate(images):
            ax = axes[0, column]
            ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec="#e6b23d", lw=.9))
            ax.set_xlim(0, 512)
            ax.set_ylim(512, 0)
            ax.axis("off")
            ax.set_title("Original A/B" if column == 0 else f"1.125× {row['method']}", fontsize=8.6, pad=2)
            crop = axes[1, column]
            crop.imshow(image[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            crop.set_xticks([])
            crop.set_yticks([])
            for spine in crop.spines.values():
                spine.set_visible(True)
                spine.set_color("#e6b23d")
                spine.set_linewidth(.8)
        axes[1, 0].set_xlabel(f"A: {row['original_a']}\nB: {row['original_b']}", fontsize=8.4, labelpad=1)
        axes[1, 1].set_xlabel(
            f"Reconstructed: {row['reconstructed']}\n"
            f"{float(row['psnr']):.2f} dB · SSIM {float(row['ssim']):.4f}",
            fontsize=8.4, labelpad=1,
        )
    fig.savefig(OUT / "figure3_high_similarity_cases.png", dpi=600)
    fig.savefig(OUT / "figure3_high_similarity_cases.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, default=Path("figure_data"))
    parser.add_argument("--image-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("outputs/figures"))
    parser.add_argument("--include-ct-cases", action="store_true")
    args = parser.parse_args()
    global OUT
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    plot_figure2(read_csv(args.source_data / "figure2_pixel_summary.csv"),
                 read_csv(args.source_data / "figure2_semantic_summary.csv"))
    plot_figure4(read_csv(args.source_data / "figure4_detection_paired_differences.csv"))
    if args.include_ct_cases:
        plot_figure3(read_csv(args.source_data / "figure3_case_data.csv"), args.image_root)
    print(f"Exported final-v2 figures to {OUT}")


if __name__ == "__main__":
    main()
