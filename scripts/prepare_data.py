"""Export the frozen full-slice, unmarked CT inputs from official source volumes.

The public cohort table contains official dataset identifiers, not patient IDs.
Only files obtained under the source datasets' terms should be placed in --source-root.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from PIL import Image


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def window_kits23(hu: np.ndarray) -> np.ndarray:
    """Frozen WL 40 / WW 400, preserving the original banker's rounding."""
    return np.clip(np.rint((np.clip(hu, -160, 240) + 160) * 255 / 400), 0, 255).astype(
        np.uint8
    )


def window_luna16(hu: np.ndarray) -> np.ndarray:
    """Frozen WL -600 / WW 1500 in source float32 precision."""
    return np.rint((np.clip(hu.astype(np.float32), -1350, 150) + 1350) * 255 / 1500).astype(
        np.uint8
    )


def export_one(row: dict[str, str], source_root: Path) -> bytes:
    source_id = row["official_scan_id"]
    z = int(row["slice_index_zero_based"])
    if row["dataset"] == "kits23":
        path = source_root / source_id / "imaging.nii.gz"
        image = nib.as_closest_canonical(nib.load(str(path)))
        if not 0 <= z < image.shape[2]:
            raise ValueError(f"slice outside KiTS23 source volume: {source_id}")
        hu = np.flipud(np.asarray(image.dataobj[:, :, z], dtype=np.float64).T)
        pixels = window_kits23(hu)
    elif row["dataset"] == "luna16":
        path = source_root / f"{source_id}.mhd"
        image = sitk.ReadImage(str(path))
        volume = sitk.GetArrayFromImage(image)
        if not 0 <= z < volume.shape[0]:
            raise ValueError(f"slice outside LUNA16 source volume: {source_id}")
        pixels = window_luna16(volume[z])
    else:
        raise ValueError("unsupported dataset")
    if pixels.shape != (512, 512):
        raise ValueError(f"non-frozen image dimensions: {source_id}: {pixels.shape}")
    stream = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(stream, format="PNG")
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/formal_cases.csv"))
    parser.add_argument("--dataset", choices=("kits23", "luna16"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/inputs"))
    args = parser.parse_args()
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["dataset"] == args.dataset]
    if len(rows) != (112 if args.dataset == "kits23" else 111):
        raise ValueError("public cohort table is incomplete")
    target_dir = args.output_root / args.dataset
    target_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        payload = export_one(row, args.source_root)
        if sha256(payload) != row["png_sha256"]:
            raise ValueError(f"source export differs from the frozen PNG: {row['sample_id']}")
        destination = target_dir / f"{row['sample_id']}.png"
        if destination.exists() and destination.read_bytes() != payload:
            raise ValueError(f"existing input differs: {destination}")
        if not destination.exists():
            destination.write_bytes(payload)
    print(f"Verified {len(rows)} frozen {args.dataset} PNGs in {target_dir}")


if __name__ == "__main__":
    main()
