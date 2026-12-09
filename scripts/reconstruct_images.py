"""Rebuild the four frozen multiscale conditions from full-slice 8-bit PNGs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from clinical_fidelity.evaluation.metrics import mse, psnr, ssim
from clinical_fidelity.reconstruction.bicubic import reconstruct_bicubic
from clinical_fidelity.reconstruction.lanczos import reconstruct_lanczos
from clinical_fidelity.reconstruction.multiscale import downsample_area_mean, reconstruct_sk_cached
from clinical_fidelity.reconstruction.sampling import downsample_block_mean

SIZES = (455, 256, 171, 128)
METHODS = {
    "sk_bspline5": reconstruct_sk_cached,
    "bicubic": reconstruct_bicubic,
    "lanczos": reconstruct_lanczos,
}
FIELDS = (
    "dataset", "case_id", "low_resolution_width", "actual_scale", "reconstruction_method",
    "mse", "psnr", "ssim", "original_image_path", "reconstructed_image_path",
    "original_image_hash", "reconstructed_image_hash", "low_resolution_input_hash",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_bytes(pixels: np.ndarray) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(stream, format="PNG")
    return stream.getvalue()


def reconstruct(original: np.ndarray, size: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if original.shape != (512, 512) or original.dtype != np.uint8 or size not in SIZES:
        raise ValueError("frozen input requires a 512x512 8-bit image and listed scale")
    low = downsample_area_mean(original, (size, size))
    if size in (128, 256):
        block = downsample_block_mean(original, 512 // size)
        if not np.allclose(low, block, atol=1e-12):
            raise ValueError("area and integer-block means disagree")
        low = block  # Frozen summation order for the 2x and 4x conditions.
    images = {
        name: np.clip(np.rint(fn(low, original.shape)), 0, 255).astype(np.uint8)
        for name, fn in METHODS.items()
    }
    return low, images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/formal_cases.csv"))
    parser.add_argument("--input-root", type=Path, default=Path("data/inputs"))
    parser.add_argument("--output-root", type=Path, default=Path("data/reconstructions"))
    parser.add_argument("--metrics", type=Path, default=Path("results/pixel_metrics.csv"))
    parser.add_argument("--dataset", choices=("kits23", "luna16", "all"), default="all")
    args = parser.parse_args()
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        cases = [r for r in csv.DictReader(handle) if args.dataset in ("all", r["dataset"])]
    rows = []
    for case in cases:
        source = args.input_root / case["dataset"] / f"{case['sample_id']}.png"
        source_bytes = source.read_bytes()
        if sha256(source_bytes) != case["png_sha256"]:
            raise ValueError(f"frozen original PNG hash differs: {case['sample_id']}")
        with Image.open(io.BytesIO(source_bytes)) as image:
            if image.mode != "L" or image.size != (512, 512):
                raise ValueError("expected full unmarked grayscale CT")
            original = np.asarray(image).copy()
        for size in SIZES:
            low, images = reconstruct(original, size)
            low_hash = sha256(np.ascontiguousarray(low, dtype="<f8").tobytes())
            for name, pixels in images.items():
                destination = (
                    args.output_root / case["dataset"] / f"low_{size}"
                    / f"{case['sample_id']}_{name}.png"
                )
                payload = png_bytes(pixels)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists() and destination.read_bytes() != payload:
                    raise ValueError(f"existing reconstruction differs: {destination}")
                if not destination.exists():
                    destination.write_bytes(payload)
                rows.append(dict(zip(FIELDS, (
                    case["dataset"], case["sample_id"], size, 512 / size, name,
                    mse(original, pixels), psnr(original, pixels, data_range=255),
                    ssim(original, pixels, data_range=255), str(source), str(destination),
                    case["png_sha256"], sha256(payload), low_hash,
                ), strict=True)))
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} reconstructions and wrote {args.metrics}")


if __name__ == "__main__":
    main()
