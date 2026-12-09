"""Shared, exact block-average downsampling for synthetic comparisons."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def downsample_block_mean(image: ArrayLike, factor: int) -> NDArray[np.float64]:
    source = np.asarray(image, dtype=np.float64)
    if source.ndim != 2 or not np.all(np.isfinite(source)):
        raise ValueError("expected a finite 2-D image")
    if not isinstance(factor, int) or factor < 1:
        raise ValueError("factor must be a positive integer")
    height, width = source.shape
    if height == 0 or width == 0 or height % factor or width % factor:
        raise ValueError("image dimensions must be nonzero and divisible by factor")
    return source.reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3))
