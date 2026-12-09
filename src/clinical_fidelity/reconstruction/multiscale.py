"""Area-exact multiscale input and cached frozen B5 reconstruction.

This module leaves the historical integer-grid implementation untouched.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix

from clinical_fidelity.reconstruction.sk_bspline import _centered_edge_axis_weights


@lru_cache(maxsize=32)
def area_axis_weights(source_size: int, target_size: int) -> csr_matrix:
    """Return exact pixel-interval overlap fractions for one axis."""
    if source_size < 1 or target_size < 1 or target_size > source_size:
        raise ValueError("area downsampling requires 1 <= target <= source")
    step = source_size / target_size
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for row in range(target_size):
        left, right = row * step, (row + 1) * step
        for column in range(int(np.floor(left)), min(source_size, int(np.ceil(right)))):
            overlap = min(right, column + 1) - max(left, column)
            if overlap > 0:
                rows.append(row)
                columns.append(column)
                values.append(overlap / step)
    weights = csr_matrix((values, (rows, columns)), shape=(target_size, source_size))
    if not np.allclose(np.asarray(weights.sum(axis=1)).ravel(), 1, atol=1e-13):
        raise ArithmeticError("area weights do not sum to one")
    return weights


def downsample_area_mean(image: ArrayLike, output_shape: tuple[int, int]) -> NDArray[np.float64]:
    """Average full-extent source pixel areas into an arbitrary smaller grid."""
    source = np.asarray(image, dtype=np.float64)
    if source.ndim != 2 or not source.size or not np.all(np.isfinite(source)):
        raise ValueError("expected a finite nonempty 2-D image")
    if len(output_shape) != 2:
        raise ValueError("output_shape must be two-dimensional")
    height, width = output_shape
    wy = area_axis_weights(source.shape[0], height)
    wx = area_axis_weights(source.shape[1], width)
    return np.asarray(wx @ np.asarray(wy @ source).T).T


@lru_cache(maxsize=32)
def _sk_axis_weights(source_size: int, target_size: int, w: int) -> NDArray[np.float64]:
    return _centered_edge_axis_weights(source_size, target_size, w)


def reconstruct_sk_cached(
    low_resolution: ArrayLike, output_shape: tuple[int, int], *, w: int = 5
) -> NDArray[np.float64]:
    """Frozen SK operator with only its deterministic axis weights memoized."""
    image = np.asarray(low_resolution, dtype=np.float64)
    if image.ndim != 2 or not image.size or not np.all(np.isfinite(image)):
        raise ValueError("expected a finite nonempty 2-D image")
    if len(output_shape) != 2 or min(output_shape) < 1 or w != 5:
        raise ValueError("invalid frozen SK settings")
    wy = _sk_axis_weights(image.shape[0], output_shape[0], w)
    wx = _sk_axis_weights(image.shape[1], output_shape[1], w)
    return wy @ image @ wx.T
