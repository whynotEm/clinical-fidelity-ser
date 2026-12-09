"""Float-image Lanczos baseline on Pillow's pixel-center output grid."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image


def reconstruct_lanczos(
    low_resolution: ArrayLike, output_shape: tuple[int, int]
) -> NDArray[np.float64]:
    """Resize the same low-resolution array used by draft SK and bicubic."""
    image = np.asarray(low_resolution, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 1 or not np.all(np.isfinite(image)):
        raise ValueError("expected a finite, non-empty 2-D image")
    if len(output_shape) != 2 or any(int(n) != n or n < 1 for n in output_shape):
        raise ValueError("output_shape must contain two positive integers")
    result = Image.fromarray(image).resize(
        (output_shape[1], output_shape[0]), resample=Image.Resampling.LANCZOS
    )
    return np.asarray(result, dtype=np.float64)
