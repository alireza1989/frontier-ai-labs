"""Recall@k, reciprocal rank fusion and a paired comparison of two systems."""

from __future__ import annotations

import random
from collections.abc import Sequence


def recall_at_k(ranked_pages: Sequence[Sequence[str]], gold: Sequence[str], k: int) -> list[bool]:
    """For each question, whether its gold page is among the pages of the top k results.

    `ranked_pages[i]` is question i's results, best first, each result given as the id of
    the page its chunk came from (so a page can appear more than once). A chunk from the
    right page counts as a hit. Returns one True or False per question; the recall is
    their mean.
    """
    # BEGIN SOLUTION
    return [gold[i] in ranked_pages[i][:k] for i in range(len(gold))]
    # END SOLUTION


def rrf(rankings: Sequence[Sequence[int]], k: int = 60, top: int | None = None) -> list[int]:
    """Reciprocal rank fusion of several rankings of the same items.

    Each ranking lists item ids, best first. An item's fused score is the sum, over the
    rankings that contain it, of 1 / (k + rank), with rank starting at 1. Returns item ids
    ordered by fused score, best first; ties go to the item that appears first in the
    earlier ranking. `top` keeps only that many.
    """
    # BEGIN SOLUTION
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # sorted() is stable, and dicts keep insertion order, so ties keep first-seen order.
    fused = sorted(scores, key=lambda item: -scores[item])
    return fused[:top] if top is not None else fused
    # END SOLUTION


def paired_gain(
    hits_a: Sequence[bool], hits_b: Sequence[bool], rounds: int = 10_000, seed: int = 0
):
    """How system B compares with system A on the same questions.

    Returns (gained, lost, low, high): questions B gets right and A gets wrong, the
    reverse, and a 95% bootstrap interval for the difference in recall (B minus A),
    resampling questions with replacement.
    """
    gained = sum(b and not a for a, b in zip(hits_a, hits_b, strict=True))
    lost = sum(a and not b for a, b in zip(hits_a, hits_b, strict=True))
    n = len(hits_a)
    diffs = [int(b) - int(a) for a, b in zip(hits_a, hits_b, strict=True)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(rounds))
    return gained, lost, means[int(0.025 * rounds)], means[int(0.975 * rounds)]
