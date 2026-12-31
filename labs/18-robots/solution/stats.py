"""Intervals, smoothness and a paired test: the numbers every result in this lab comes with."""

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


def paired_success_test(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test for two policies run on the same starting positions.

    `a[i]` and `b[i]` say whether each policy succeeded from starting position i. Episodes
    where both succeed or both fail say nothing about which policy is better; the test looks
    only at the others. If the policies were equally good, each of those discordant episodes
    would be a coin flip, so the two-sided p-value is the chance that a fair coin gives a split
    at least as uneven as the one observed. Returns the two discordant counts and the p-value
    (1.0 when there are no discordant episodes).
    """
    # BEGIN SOLUTION
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
        p_value = min(1.0, 2 * tail)
    return {"only_a": only_a, "only_b": only_b, "p_value": p_value}
    # END SOLUTION
