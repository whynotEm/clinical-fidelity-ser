# Beyond Pixel Similarity: Semantic Fidelity of CT Image Reconstruction for Multimodal AI Agents

This repository contains the research code for a baseline-adjusted semantic fidelity evaluation of CT image reconstruction. High numerical image similarity does not necessarily ensure stable recognition by a multimodal AI observer. The final v2 experiment used 223 full axial CT slices, four reconstruction scales, three reconstruction methods, two observers, and two independent judgments per condition. Its archived matrix contains 12,488 valid classifications after seven separately documented technical recoveries.

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/` | Sanitized final settings, official scan/slice list, and frozen request fingerprints |
| `src/clinical_fidelity/reconstruction/` | Area downsampling, SK B5, Bicubic, and Lanczos |
| `src/clinical_fidelity/agent/` | Exact final No-RAG and forced native tool-call request builders and parsers |
| `src/clinical_fidelity/rag/` | Source-attributed BM25 retrieval and atlas selection |
| `src/clinical_fidelity/evaluation/` | Pixel metrics and weighted SER/SAR calculations |
| `resources/` | Medical text/index and atlas **metadata only**; no third-party image bytes |
| `figure_data/` | Small aggregate source tables for the final paper figures |
| `scripts/` | Data export, reconstruction, one-observation evaluation, analysis, and figure generation |
| `tests/` | Offline checks with synthetic inputs |

Some `v1`–`v4` module names remain as **code dependencies** of the final forced-RAG builder: they supply its frozen task wording, JSON schemas, image encoding, and response parsing. They are not additional observers in the final v2 matrix.

## Installation

Use Python 3.12. From this repository's root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

The tested numerical stack is pinned in `pyproject.toml`. The final figure layout was verified with Matplotlib 3.11.0. No API credentials are required for data export, reconstruction, statistical analysis, or Figures 2 and 4.

## Official data and the frozen cohort

Obtain KiTS23 imaging and masks from the [official challenge repository](https://github.com/neheller/kits23) and LUNA16 MetaImage volumes and annotations from the [official challenge](https://luna16.grand-challenge.org/Data/) or [Zenodo archive](https://zenodo.org/records/3723295). LUNA16 is derived from [LIDC-IDRI at TCIA](https://www.cancerimagingarchive.net/collection/lidc-idri/). Follow each source's attribution and reuse terms. KiTS23 imaging has noncommercial, share-alike terms; LUNA16 and its underlying LIDC-IDRI images have their own Creative Commons attribution terms. This repository does **not** redistribute their volumes, masks, slice PNGs, or patient mappings.

`configs/formal_cases.csv` provides 112 KiTS23 and 111 LUNA16 neutral sample IDs, public official scan identifiers, zero-based axial slice indices, reference groups, and expected PNG hashes. It deliberately omits patient IDs, study identifiers, target coordinates, and masks. KiTS23 includes 56 target-positive and 56 reference-negative slices; its 56 positive slices are sorted by current-slice two-dimensional tumor area into 19 small, 19 intermediate, and 18 large cases. LUNA16 includes 37 cases each in the 3–<6 mm, 6–10 mm, and reference-negative groups. The LUNA16 diameter is a reference annotation, not an exact two-dimensional segmentation. The cohort table is for **offline** data preparation and scoring; never place it in a model request.

Run `.venv/bin/python scripts/validate_cohort.py` to check the published sample and stratum inventory. It deliberately reports `PATIENT_LINKAGE_UNVERIFIED` unless supplied with a separate private `--patient-map` CSV (`dataset,official_scan_id,patient_key`). This keeps patient linkage out of the public repository while allowing an authorized holder to verify one patient per sample.

Organize the official data locally as follows (or provide equivalent roots):

```text
data/official/kits23/case_XXXXX/imaging.nii.gz
data/official/luna16/<SeriesInstanceUID>.mhd
data/official/luna16/<matching raw file>
```

Export the original 512×512 grayscale PNGs:

```bash
.venv/bin/python scripts/prepare_data.py --dataset kits23 --source-root data/official/kits23
.venv/bin/python scripts/prepare_data.py --dataset luna16 --source-root data/official/luna16
```

The KiTS23 exporter uses canonical RAS source orientation, the frozen display transpose/vertical flip, WL 40 HU / WW 400 HU, and 8-bit rounding. LUNA16 uses the native SimpleITK axial slice, WL −600 HU / WW 1500 HU, and 8-bit rounding. The exporter rejects any PNG whose SHA-256 differs from the frozen cohort table. The originally selected negative slices were checked against relevant official annotations and excluded findings; that selection QA and patient linkage need to be independently verified from the official data before creating a new cohort.

## Reconstruction and pixel metrics

```bash
.venv/bin/python scripts/reconstruct_images.py \
  --input-root data/inputs --output-root data/reconstructions \
  --metrics results/pixel_metrics.csv
```

The four low-resolution widths are 455, 256, 171, and 128 pixels from 512×512 originals, corresponding to actual factors 1.125275×, 2×, 2.994152×, and 4×. Every method receives the same area-mean low-resolution array. The integer 2× and 4× conditions retain the historical block-mean summation order. SK uses the centered B-spline order 5, support parameter `w=5`, cell-centered coordinates, and edge extension. Bicubic and Lanczos use Pillow's float-image resampling on the same output grid. All results use `rint`, clipping to 0–255, and lossless grayscale PNG. MSE, PSNR, and SSIM use the 8-bit data range 255.

Original A and Original B are **the same PNG bytes** but separate model contexts. Each observer has two independent judgments per condition.

## Multimodal observers

The frozen model identifier is `gpt-6.1-terra`, with image detail `original`, reasoning effort `none`, temperature `1.0`, maximum output 384 tokens, and `store=false`. `configs/final_v2_fingerprints.json` records prompt/schema/tool hashes from the original frozen configuration. The public prompt source yields the same initial prompt SHA-256 values. No-RAG sends the current unmarked CT in one request. The final RAG observer, `single_task_agentic_rag_forced_v1`, requires one native `retrieve_medical_evidence` call, searches source-attributed BM25 medical text, receives one or two selected teaching atlas images, and makes a separate final classification after a matching `call_id` tool response. With `store=false`, the Stage 2 input replays the original target CT, Stage 1 output, and native function output. The target label and location are never included.

`scripts/run_evaluation.py` is a portable **single-observation** entry point. Its default mode checks the request without network access; `--send` explicitly makes a paid request, stores request/response/usage under ignored `outputs/`, and refuses to resend a started request with unknown charge status. It has no automatic POST retry. For example, after preparing `KB001.png`, take its exact SHA-256 from the cohort CSV and run:

```bash
.venv/bin/python scripts/run_evaluation.py --dataset kits23 --observer norag \
  --case-id KB001 --condition Original_A --repeat 1 \
  --image data/inputs/kits23/KB001.png --sha256 SHA256_FROM_COHORT_CSV \
  --config configs/kits23_final_v2.json
```

For a paid run, set `OPENAI_API_KEY` **outside this repository** and append `--send`. Changing `--observer norag` to `--observer rag` uses the frozen forced tool-call builder. A RAG run requires the exact licensed atlas image files named in `resources/` and the private patient-isolation proof for the AirRC-derived teaching image. These assets are not included here; the loader fails closed if they are missing or fail hash/provenance checks. Do not substitute reference images while claiming a byte-exact rerun. The published code includes the request construction and validation, but the original guarded project-wide budget scheduler and its private run ledger are intentionally not distributed.

## Offline semantic analysis

The judgment CSV accepted by `scripts/analyze_results.py` needs `dataset`, `case_id`, `patient_id`, `observer`, `condition`, `repeat_id`, `reference_class`, `prediction`, `cwut`, and `lesion_size_group`. `C`, `W`, `U`, and technical missing are separate states. The CSV and any raw responses stay local under `results/` or `outputs/`.

The seven post-hoc technical recoveries were merged into the v2 matrix without overwriting the original failed requests. To reproduce that step with the original private CSVs, use `scripts/merge_recoveries.py --base ... --recoveries ... --out ... --expect-seven`; it checks task keys, image SHA-256, response linkage, score consistency, and the final frozen state counts. The recovery input must first be verified against its saved raw response; this repository does not publish those private responses.

Compute the high-SSIM selection and final semantic tables from local records:

```bash
.venv/bin/python scripts/build_high_ssim.py --pixels results/pixel_metrics.csv --out results/high_ssim.csv
.venv/bin/python scripts/analyze_results.py --judgments results/judgments_v2.csv \
  --pixel-common results/high_ssim.csv --out results/analysis
```

For each case, `cᵢ` is the Original A correct fraction, `bᵢ` the Original B explicit wrong fraction, and `wᵢ(m)` the reconstructed explicit wrong fraction. `Excess SER-W(m) = Σ cᵢ[wᵢ(m)−bᵢ] / Σ cᵢ`. `Excess SAR-U` substitutes uncertain fractions. Zero original-correct weight gives `NA`, not zero. Intervals use 2,000 patient-level bootstrap draws with seed 20261119. The high-SSIM threshold is 0.95. Four combinations of two original and two reconstructed responses are descriptive transition weights, not four extra model calls.

## Reproduce the final figures

`figure_data/` contains small verified **aggregate** source tables, not raw judgments or medical images. Figures 2 and 4 and the high-similarity table can be regenerated immediately:

```bash
.venv/bin/python scripts/generate_figures.py --out outputs/figures
.venv/bin/python scripts/generate_table2.py --out outputs/figures/table2_high_similarity.tex
```

Figure 3 requires the four official CT pairs listed in `figure_data/figure3_case_data.csv`, exported at the frozen slice and reconstructed with matching PNG hashes. Its 96×96 display ROIs were verified against an official KiTS23 mask or LUNA16 center and were **never** model inputs. Once the images are in the documented local paths, use `scripts/generate_figures.py --include-ct-cases --image-root .`. Figure 3 refuses images with different hashes. Publication captions are not bundled as a manuscript draft; the plotting source controls panel labels, metrics, and color conventions.

## Reproducibility boundary and citation

The publication directory excludes patient images, source volumes, raw API requests and responses, private linkage evidence, third-party teaching-image binaries, full result logs, and the manuscript. Consequently, it can reproduce methods and regenerate the aggregate figures from included tables, but it **cannot reproduce the paper's exact 12,488 predictions or Figure 3 images without the original datasets and private response records**. A new model run is an independent replication; the remote model's future outputs may differ even with the same request body.

Please cite the paper title above when a formal bibliographic record becomes available, and cite the official KiTS23 and LUNA16/LIDC-IDRI sources when using their data. No DOI or publication status is asserted here. No software license has been assigned by the authors in this repository; a public release requires an explicit licensing decision. Dataset and atlas licenses remain separate from any future software license.
