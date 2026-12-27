# Same as solution/fidelity.py: nothing to write in this file.
"""Scores for step 4: how often the simulator matches the real database, and the success."""

from __future__ import annotations

import math

from .sqlworld import QueryResult, Task, same_result


def exact_match_report(tasks: list[Task], real: list[QueryResult], sim: list[QueryResult]) -> dict:
    """Exact-match rate overall and by difficulty level, with how the simulator failed.

    A pair matches if both ran and have the same rows (row order counts only for tasks whose
    gold query has ORDER BY). Also reported: how often the simulator returned an error or an
    unparseable reply, and how often it got the number of rows right.
    """

    def rate(idx: list[int], f) -> float:
        return sum(f(i) for i in idx) / len(idx) if idx else float("nan")

    match = lambda i: same_result(real[i], sim[i], tasks[i].ordered)  # noqa: E731
    out = {
        "n": len(tasks),
        "exact_match": rate(range(len(tasks)), match),
        "matches": sum(match(i) for i in range(len(tasks))),
        "simulator_errors": rate(range(len(tasks)), lambda i: not sim[i].ok),
        "same_row_count": rate(
            range(len(tasks)),
            lambda i: sim[i].ok and real[i].ok and len(sim[i].rows) == len(real[i].rows),
        ),
        "by_level": {},
        "by_ordered": {},
    }
    for level in ("easy", "medium", "hard"):
        idx = [i for i, t in enumerate(tasks) if t.level == level]
        out["by_level"][level] = {"n": len(idx), "exact_match": rate(idx, match)}
    for flag in (False, True):
        idx = [i for i, t in enumerate(tasks) if t.ordered == flag]
        out["by_ordered"][str(flag)] = {"n": len(idx), "exact_match": rate(idx, match)}
    return out


def pearson(x: list[float], y: list[float]) -> float:
    """Pearson correlation, NaN if either list is constant."""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / math.sqrt(sxx * syy)


def ranks(x: list[float]) -> list[float]:
    """1-based ranks, with the average rank for ties."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    out = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(ranks(x), ranks(y))


def success_agreement(real_rate: list[float], sim_rate: list[float]) -> dict:
    """Does the simulator's per-task success predict the real one?

    Returns the Pearson and Spearman correlations of the per-task success rates, the mean of
    each, and how often both sides land on the same side of 50% (a task is 'solved' at 0.5
    or more).
    """
    same = [(r >= 0.5) == (s >= 0.5) for r, s in zip(real_rate, sim_rate, strict=True)]
    return {
        "tasks": len(real_rate),
        "mean_real": sum(real_rate) / len(real_rate),
        "mean_sim": sum(sim_rate) / len(sim_rate),
        "pearson": pearson(real_rate, sim_rate),
        "spearman": spearman(real_rate, sim_rate),
        "same_side_of_half": sum(same) / len(same),
    }
