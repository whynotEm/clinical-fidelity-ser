"""Versioned 2-D sampling Kantorovich operator with a central order-5 B-spline.

Costarelli, Seracini & Vinti (2020), Eqs. (1)--(3). This is a specified
finite-image realization, not a claim to reproduce the paper's unpublished
digital coordinate convention or the 2023 renal SKA implementation.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

ORDER = 5
PAPER_EXAMPLE_W = 5
PAPER_REFERENCE_VERSION = "SK_B5_w5_zero_left_reference_v1"
ENGINEERING_VERSION = "SK_B5_w5_cell_centered_edge_v1"


def central_bspline5(distance: ArrayLike) -> NDArray[np.float64]:
    """Paper Eq. (2): beta^5, supported on [-5/2, 5/2]."""
    x = np.asarray(distance, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("finite spline arguments required")
    result = np.zeros_like(x)
    inside = np.abs(x) < ORDER / 2
    z = x[inside]
    for i in range(ORDER + 1):
        result[inside] += (
            (-1) ** i * math.comb(ORDER, i) * np.maximum(ORDER / 2 + z - i, 0.0) ** (ORDER - 1)
        )
    result[inside] /= math.factorial(ORDER - 1)
    # The analytic kernel is nonnegative. Ignore only floating cancellation at
    # compact-support endpoints, without changing appreciable negative values.
    if np.any(result < -1e-12):
        raise ArithmeticError("B-spline evaluation lost nonnegativity")
    return np.maximum(result, 0.0)


def _validate(
    low_resolution: ArrayLike, output_shape: tuple[int, int], w: int
) -> NDArray[np.float64]:
    image = np.asarray(low_resolution, dtype=np.float64)
    if image.ndim != 2 or not image.size or not np.all(np.isfinite(image)):
        raise ValueError("expected a finite nonempty 2-D low-resolution image")
    if (
        len(output_shape) != 2
        or any(not isinstance(n, int) or n < 1 for n in output_shape)
        or not isinstance(w, int)
        or w < 1
    ):
        raise ValueError("output shape and w must be positive integers")
    return image


def _paper_axis_weights(source_size: int, target_size: int, w: int) -> NDArray[np.float64]:
    """Integrate each 1/w cell of a piecewise constant observed pixel exactly.

    The image function equals low[j] on [j,j+1). Its w subcells all have
    mean low[j]; the kernel is evaluated at each subcell's LEFT index k.
    Physical output samples are pixel centers (n+1/2)*source/target.
    Missing image cells are zero; there is no finite-row renormalization.
    """
    x = (np.arange(target_size, dtype=np.float64) + 0.5) * source_size / target_size
    k = (
        w * np.arange(source_size, dtype=np.float64)[:, None]
        + np.arange(w, dtype=np.float64)[None, :]
    )
    return central_bspline5(w * x[:, None, None] - k[None, :, :]).sum(axis=2)


def _centered_edge_axis_weights(source_size: int, target_size: int, w: int) -> NDArray[np.float64]:
    """Cell-center shift plus edge-replicated piecewise constant source."""
    x = (np.arange(target_size, dtype=np.float64) + 0.5) * source_size / target_size
    k = np.arange(-w, w * (source_size + 1), dtype=np.int64)
    source_pixel = np.clip(k // w, 0, source_size - 1)
    subcell_weights = central_bspline5(w * x[:, None] - k[None, :] - 0.5)
    result = np.zeros((target_size, source_size), dtype=np.float64)
    np.add.at(result, (np.arange(target_size)[:, None], source_pixel[None, :]), subcell_weights)
    return result


def reconstruct_sk_bspline5_paper(
    low_resolution: ArrayLike, output_shape: tuple[int, int], *, w: int = PAPER_EXAMPLE_W
) -> NDArray[np.float64]:
    """Paper-formula realization with exact cell means and zero image extension.

    The source is the *observed low-resolution array only*. A separate common
    4x area downsampler creates that array; factor=4 is not the operator w=5.
    """
    image = _validate(low_resolution, output_shape, w)
    wy = _paper_axis_weights(image.shape[0], output_shape[0], w)
    wx = _paper_axis_weights(image.shape[1], output_shape[1], w)
    return wy @ image @ wx.T


def reconstruct_sk_b5_w5_cell_centered_edge(
    low_resolution: ArrayLike, output_shape: tuple[int, int], *, w: int = PAPER_EXAMPLE_W
) -> NDArray[np.float64]:
    """Prospective engineering candidate; distinct from the zero-edge paper form.

    Means are still exact for the piecewise-constant observed low pixels.
    Relative to Eq. (1), the kernel is shifted by half a 1/w cell and the
    finite image is continued by its nearest edge pixel, avoiding dark borders.
    Neither change is asserted to have been used by the 2020 or 2023 authors.
    """
    image = _validate(low_resolution, output_shape, w)
    wy = _centered_edge_axis_weights(image.shape[0], output_shape[0], w)
    wx = _centered_edge_axis_weights(image.shape[1], output_shape[1], w)
    return wy @ image @ wx.T


def bspline5_paper_reference(
    low_resolution: ArrayLike, output_shape: tuple[int, int], *, w: int = PAPER_EXAMPLE_W
) -> NDArray[np.float64]:
    """Independent slow scalar Eq. (1) implementation for small test arrays."""
    image = _validate(low_resolution, output_shape, w)

    def spline_scalar(t: float) -> float:
        if abs(t) >= 2.5:
            return 0.0
        return (
            sum((-1) ** i * math.comb(5, i) * max(2.5 + t - i, 0.0) ** 4 for i in range(6)) / 24.0
        )

    result = np.zeros(output_shape, dtype=np.float64)
    for y in range(output_shape[0]):
        uy = (y + 0.5) * image.shape[0] / output_shape[0]
        for x in range(output_shape[1]):
            ux = (x + 0.5) * image.shape[1] / output_shape[1]
            value = 0.0
            for j in range(image.shape[0]):
                for i in range(image.shape[1]):
                    # Exact integral average over all w*w cells belonging to
                    # the observed low pixel [j,j+1) x [i,i+1).
                    for ky in range(w * j, w * (j + 1)):
                        wy = spline_scalar(w * uy - ky)
                        for kx in range(w * i, w * (i + 1)):
                            value += image[j, i] * wy * spline_scalar(w * ux - kx)
            result[y, x] = value
    return result


def bspline5_centered_edge_reference(
    low_resolution: ArrayLike, output_shape: tuple[int, int], *, w: int = PAPER_EXAMPLE_W
) -> NDArray[np.float64]:
    """Slow scalar reference independent of the vectorized edge-weight builder."""
    image = _validate(low_resolution, output_shape, w)

    def spline_scalar(t: float) -> float:
        if abs(t) >= 2.5:
            return 0.0
        return (
            sum((-1) ** i * math.comb(5, i) * max(2.5 + t - i, 0.0) ** 4 for i in range(6)) / 24.0
        )

    result = np.zeros(output_shape, dtype=np.float64)
    for y in range(output_shape[0]):
        uy = (y + 0.5) * image.shape[0] / output_shape[0]
        for x in range(output_shape[1]):
            ux = (x + 0.5) * image.shape[1] / output_shape[1]
            value = 0.0
            for ky in range(-w, w * (image.shape[0] + 1)):
                iy = min(max(ky // w, 0), image.shape[0] - 1)
                wy = spline_scalar(w * uy - ky - 0.5)
                if wy == 0:
                    continue
                for kx in range(-w, w * (image.shape[1] + 1)):
                    ix = min(max(kx // w, 0), image.shape[1] - 1)
                    value += image[iy, ix] * wy * spline_scalar(w * ux - kx - 0.5)
            result[y, x] = value
    return result
