# Same as solution/shared.py: nothing to write in this file.
"""Sizes and small helpers the steps share."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

SMALL = os.environ.get("FLAB_SMALL") == "1"
LAB = Path(__file__).resolve().parents[1]
WORK = LAB / "outputs" / ("work-small" if SMALL else "work")  # caches, ignored by git
SEED = 0

N_SAMPLES = 4 if SMALL else 16  # samples per problem for the N-sample loops
NS = tuple(n for n in (4, 8, 16) if n <= N_SAMPLES)
TEMP, TOP_P = 0.7, 0.95
MAX_TOKENS = 768  # cap on one non-thinking reply
BUDGETS = (256, 512, 1024)
ANSWER_TOKENS = 384  # cap on the answer written after the thinking
REFINE_ROUNDS = 2


def pick_problems(problems: list) -> list:
    """All 200, or every tenth (20) for a small run."""
    return problems[::10] if SMALL else problems


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval for a share of `n`, as fractions."""
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(name: str, correct: list[bool], tokens: list[float], sources: list[str]) -> dict:
    """Accuracy with its interval, mean tokens per problem, and accuracy per source."""
    n = len(correct)
    lo, hi = wilson(sum(correct), n)
    per_source = {}
    for s in sorted(set(sources)):
        idx = [i for i, x in enumerate(sources) if x == s]
        per_source[s] = sum(correct[i] for i in idx) / len(idx)
    return {
        "method": name,
        "accuracy": sum(correct) / n,
        "ci95": [lo, hi],
        "mean_tokens": sum(tokens) / n,
        "accuracy_by_source": per_source,
        "problems": n,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
