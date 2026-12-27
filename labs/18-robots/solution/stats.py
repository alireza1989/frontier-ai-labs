"""Intervals and smoothness: the small numbers every result in this lab is reported with."""

from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson score interval for `successes` out of `n` episodes, as fractions.

    The plain interval p +- 1.96 * sqrt(p (1 - p) / n) has width zero at p = 0 and p = 1 and
    can leave [0, 1]; the Wilson interval does neither, which matters here because a policy
    trained for a few minutes often scores 0 out of 50.
    """
    # BEGIN SOLUTION
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
    # END SOLUTION


def normal_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The brief's rough interval p +- 1.96 * sqrt(p (1 - p) / n), clipped to [0, 1]."""
    p = successes / n
    half = z * math.sqrt(p * (1 - p) / n)
    return max(0.0, p - half), min(1.0, p + half)


def mean_interval(values: list[float], z: float = 1.96) -> tuple[float, float]:
    """Mean of `values` with a normal-approximation 95% interval of the mean."""
    x = np.asarray(values, dtype=float)
    half = z * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return float(x.mean() - half), float(x.mean() + half)


def smoothness(actions: np.ndarray) -> float:
    """How jerky an executed action sequence is: the mean size of its second difference.

    `actions` is (steps, 2), the target positions sent to the arm, in the environment's pixel
    units (the arena is 512 by 512). A straight line or a constant speed scores 0; every
    sudden change of direction or speed adds to it. Lower is smoother. Sequences shorter than
    3 steps score 0.
    """
    # BEGIN SOLUTION
    a = np.asarray(actions, dtype=float)
    if len(a) < 3:
        return 0.0
    second = a[2:] - 2 * a[1:-1] + a[:-2]
    return float(np.linalg.norm(second, axis=1).mean())
    # END SOLUTION
