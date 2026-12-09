"""Image quality metrics for 2-D arrays with an explicit intensity data range."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from skimage.metrics import structural_similarity


def _pair(
    reference: ArrayLike, candidate: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(candidate, dtype=np.float64)
    if left.ndim != 2 or left.shape != right.shape or left.size == 0:
        raise ValueError("metrics require two non-empty 2-D arrays of equal shape")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("metric inputs must be finite")
    return left, right


def mse(reference: ArrayLike, candidate: ArrayLike) -> float:
    left, right = _pair(reference, candidate)
    return float(np.mean((left - right) ** 2))


def psnr(reference: ArrayLike, candidate: ArrayLike, *, data_range: float) -> float:
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")
    error = mse(reference, candidate)
    return math.inf if error == 0 else 10.0 * math.log10(data_range**2 / error)


def ssim(reference: ArrayLike, candidate: ArrayLike, *, data_range: float) -> float:
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")
    left, right = _pair(reference, candidate)
    if min(left.shape) < 7:
        raise ValueError("SSIM requires each image dimension to be at least 7")
    return float(structural_similarity(left, right, data_range=data_range))
