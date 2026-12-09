"""Frozen SER/SAR arithmetic for future multiscale model observations.

No model request or result is created here. Technical states remain missing.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np

STATES = frozenset({"C", "W", "U", "T"})


def rate(answers: Iterable[str], state: str) -> float | None:
    values = list(answers)
    if len(values) != 2 or any(value not in STATES for value in values):
        raise ValueError("exactly two valid C/W/U/T repeats required")
    if "T" in values:
        return None
    return values.count(state) / 2


def weighted_excess(
    cases: Iterable[tuple[float | None, float | None, float | None]],
) -> tuple[float | None, float, int]:
    """Return Σ c*(target−Original B)/Σ c, Σ c, and complete case count."""
    complete = [
        (c, baseline, target)
        for c, baseline, target in cases
        if c is not None and baseline is not None and target is not None
    ]
    weight = sum(c for c, _, _ in complete)
    if weight == 0:
        return None, 0.0, len(complete)
    return (
        sum(c * (target - baseline) for c, baseline, target in complete) / weight,
        weight,
        len(complete),
    )


def paired_bootstrap(
    cases: list[tuple[float | None, float | None, float | None]],
    *,
    draws: int = 2000,
    seed: int = 20261119,
) -> tuple[float, float] | None:
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.default_rng(seed)
    if not cases:
        return None
    values = []
    for _ in range(draws):
        picked = [cases[i] for i in rng.integers(0, len(cases), len(cases))]
        estimate, _, _ = weighted_excess(picked)
        if estimate is not None:
            values.append(estimate)
    return (
        (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
        if len(values) >= 100
        else None
    )


def expected_transitions(original: Iterable[str], target: Iterable[str]) -> dict[str, float] | None:
    """Two independent repeats per condition form four descriptive pairs, each weight 1/4."""
    first, second = list(original), list(target)
    if len(first) != 2 or len(second) != 2 or any(x not in STATES for x in first + second):
        raise ValueError("two repeats required per condition")
    if "T" in first + second:
        return None
    return {
        f"{a}->{b}": count / 4
        for (a, b), count in Counter((a, b) for a in first for b in second).items()
    }
