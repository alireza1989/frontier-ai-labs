"""Scoring for steps 7 and 8, the same automatic checks as step 5, plus summaries per question.

A question's gold is a list of hops, and each hop a list of the pages that answer it: the 100
questions have one hop with one page, the multi-hop questions two hops. An answer covers a hop
when it cites a chunk from one of that hop's pages. Whether the answer is right is a separate,
by-hand check (results/step7_hand_check.md and results/step8_hand_check.md).
"""

from __future__ import annotations

import random
import statistics

from .answer import cited_ids


def pages_of(ids: list[str]) -> list[str]:
    """The page ids of chunk ids, in order, without repeats."""
    out: list[str] = []
    for i in ids:
        page = i.split("#")[0]
        if page not in out:
            out.append(page)
    return out


def score(answer: str, gold: list[list[str]], shown: list[str]) -> dict:
    """The automatic checks for one answer.

    `gold` is the list of hops (each a list of acceptable page ids) and `shown` the chunk ids the
    model was shown (the five chunks for the fixed pipeline, every chunk a tool showed for the
    agent). Returns {"cited": chunk ids cited, in order; "cited_only_shown": every cited id was
    shown; "hops_cited": how many hops have a cited chunk from one of their pages; "hops_shown":
    how many hops have a shown chunk from one of their pages}.
    """
    # BEGIN SOLUTION
    cited = cited_ids(answer)
    cited_pages, shown_pages = set(pages_of(cited)), set(pages_of(shown))
    return {
        "cited": cited,
        "cited_only_shown": all(c in shown for c in cited),
        "hops_cited": sum(any(p in cited_pages for p in hop) for hop in gold),
        "hops_shown": sum(any(p in shown_pages for p in hop) for hop in gold),
    }
    # END SOLUTION


def summarize(rows: list[dict]) -> dict:
    """Mean, median, largest and total of the per-question costs: tokens, dollars and seconds."""
    out = {}
    for key in ("input_tokens", "output_tokens", "cost_usd", "seconds"):
        values = [r[key] for r in rows]
        out[key] = {
            "mean": statistics.fmean(values) if values else 0.0,
            "median": statistics.median(values) if values else 0.0,
            "max": max(values) if values else 0.0,
            "total": sum(values),
        }
    return out


def hand_check_ids(questions: list[dict], n: int = 30) -> list[str]:
    """The ids of the answers to check by hand: the same random 30 as step 5's hand check."""
    return [questions[i]["id"] for i in sorted(random.Random(0).sample(range(len(questions)), n))]
