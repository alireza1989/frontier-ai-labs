"""Numbers computed from samples: pass@k, majority vote, the training curves, and step 10's verdict.

Everything here is plain Python over lists of counts and records, so the tests check it on made-up
data with known answers.
"""

from __future__ import annotations

import random
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """The unbiased estimate of pass@k from `n` samples of which `c` are right (Chen et al. 2021).

    pass@k = 1 - C(n - c, k) / C(n, k): one minus the chance that k samples drawn without
    replacement from the n are all wrong. It is 1 when fewer than k samples are wrong, and 0
    when c is 0. Raise ValueError unless 0 <= c <= n and 1 <= k <= n.
    """
    # BEGIN SOLUTION
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)
    # END SOLUTION


def pass_curve(correct_counts: list[int], n: int, ks: list[int]) -> list[float]:
    """Mean pass@k over problems, for each k in `ks`. `correct_counts[i]` is problem i's c."""
    return [sum(pass_at_k(n, c, k) for c in correct_counts) / len(correct_counts) for k in ks]


def bootstrap_diff(
    a: list[int], b: list[int], n: int, k: int, reps: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """pass@k of `b` minus pass@k of `a` (both lists of per-problem correct counts over the same
    problems), with a 95% interval from resampling the problems with replacement."""
    pa = [pass_at_k(n, c, k) for c in a]
    pb = [pass_at_k(n, c, k) for c in b]
    m = len(pa)
    diff = (sum(pb) - sum(pa)) / m
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        idx = [rng.randrange(m) for _ in range(m)]
        stats.append(sum(pb[i] - pa[i] for i in idx) / m)
    stats.sort()
    return diff, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def verdict(d1: tuple[float, float, float], dk: tuple[float, float, float], k: int) -> str:
    """One sentence on whether RL sharpened or expanded the model, from two differences (RL minus
    base, with 95% intervals): `d1` at k = 1 and `dk` at the largest k.

    - sharpened: RL is better at k = 1 (interval above 0) and not better at k (interval reaches
      0 or below), the pattern Yue et al. report;
    - expanded: RL is better at both;
    - otherwise the data don't support either reading, and the sentence says what they show.
    """
    up1, upk = d1[1] > 0, dk[1] > 0
    fmt = "{:+.1f} points (95% interval {:+.1f} to {:+.1f})"
    s1 = fmt.format(*(100 * x for x in d1))
    sk = fmt.format(*(100 * x for x in dk))
    if up1 and not upk:
        kind = "RL sharpened the model"
    elif up1 and upk:
        kind = "RL expanded the model"
    elif not up1 and dk[2] < 0:
        kind = "RL lost coverage without gaining at k = 1"
    else:
        kind = "the samples don't show a difference RL made"
    return f"{kind}: RL minus base is {s1} at pass@1 and {sk} at pass@{k}."


def majority_correct(answers: list[str | None], gold: str) -> bool:
    """Self-consistency over these answers (the Tier 0 vote: equivalent answers are grouped by
    the verifier, ties go to the first; no answer doesn't vote), scored against `gold`."""
    from .loops import Sample, vote
    from .verifier import is_equivalent

    samples = [Sample("", 0, 0.0, a, False) for a in answers]
    return is_equivalent(vote(samples).answer, gold)


# --- the training curves (steps 7 to 9) --------------------------------------------------------


def dedupe_rollouts(lines: list[dict]) -> list[dict]:
    """One record per rollout step, the last one written: a resumed run repeats the rollout it
    was interrupted in, and the later record is the one the trained model saw."""
    by_step = {}
    for line in lines:
        by_step[line["step"]] = line
    return [by_step[s] for s in sorted(by_step)]


def summarise_rollout(step: int, rewards, correct, formatted, lengths, checks, truncated) -> dict:
    """The three curves of step 8 for one rollout (plus correctness and format separately)."""
    n = len(rewards)
    return {
        "step": step,
        "n": n,
        "reward_mean": sum(rewards) / n,
        "correct_rate": sum(correct) / n,
        "format_rate": sum(formatted) / n,
        "length_mean": sum(lengths) / n,
        "length_max": max(lengths),
        "self_check_rate": sum(checks) / n,
        "truncated_rate": sum(truncated) / n,
    }


def window_mean(values: list[float], start: int, stop: int) -> float | None:
    part = values[start:stop]
    return sum(part) / len(part) if part else None


def curve_summary(rollouts: list[dict], window: int = 3) -> dict:
    """First and last few rollouts' means of each curve, and the change between them."""
    out = {}
    for key in ("reward_mean", "correct_rate", "length_mean", "self_check_rate"):
        values = [r[key] for r in rollouts]
        first = window_mean(values, 0, window)
        last = window_mean(values, max(0, len(values) - window), len(values))
        out[key] = {
            "first": first,
            "last": last,
            "change": None if first is None or last is None else last - first,
        }
    return out


def roughness(values: list[float]) -> float | None:
    """Mean absolute change between neighbouring rollouts: how jumpy a curve is."""
    if len(values) < 2:
        return None
    return sum(abs(b - a) for a, b in zip(values, values[1:], strict=False)) / (len(values) - 1)
