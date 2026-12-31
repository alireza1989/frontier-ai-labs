"""The arithmetic of steps 6 to 8, kept apart from the GPU code so tests can check it on a CPU.

- `rank_knobs` (step 6): which knob moved which metric by more than the run-to-run spread.
- `spec_crossover` (step 7): the concurrency at which speculative decoding stops helping.
- `step4_prediction`, `fit_bandwidth_and_overhead` (step 8): the cost model's TPOT next to
  the measured one, and a fit of the two parameters a decode step's time depends on.
"""

from __future__ import annotations

import math
import statistics as st
from dataclasses import replace

import numpy as np

from .costmodel import decode_work, tpot
from .roofline import Hardware, ModelSpec, step_bytes

# Step 6's metrics and which way is better for each.
METRICS = {
    "goodput_req_per_s": "higher",
    "output_tokens_per_s": "higher",
    "ttft_p50_s": "lower",
    "ttft_p99_s": "lower",
    "tpot_p50_s": "lower",
    "tpot_p99_s": "lower",
    "prefix_hit_share": "higher",
}


def rank_knobs(runs: dict[str, list[dict]], baseline: str = "baseline") -> dict:
    """Compare each knob's runs with the baseline's, metric by metric.

    `runs` maps a knob's label to the summaries of its repeats (loadgen.summarize). A change
    counts only if the difference of the means is larger than the run-to-run spread: the
    larger of the two configurations' ranges (highest minus lowest repeat). A knob's score is
    the largest |log(knob mean / baseline mean)| over the metrics it really moved, so a halving
    and a doubling weigh the same; knobs are ranked by score, and a knob that moved nothing
    scores 0. Returns {"ranking": [labels, best first], "knobs": {label: details}}.
    """
    # BEGIN SOLUTION
    base = runs[baseline]
    knobs = {}
    for label, reps in runs.items():
        if label == baseline:
            continue
        metrics, score, top = {}, 0.0, None
        for m, better in METRICS.items():
            b = [r[m] for r in base if m in r]
            k = [r[m] for r in reps if m in r]
            if not b or not k:
                continue
            b_mean, k_mean = st.mean(b), st.mean(k)
            spread = max(max(b) - min(b), max(k) - min(k))
            matters = abs(k_mean - b_mean) > spread
            ratio = math.log(max(k_mean, 1e-9) / max(b_mean, 1e-9))
            improved = (k_mean > b_mean) == (better == "higher")
            metrics[m] = {
                "baseline_mean": b_mean,
                "knob_mean": k_mean,
                "relative_change": k_mean / b_mean - 1 if b_mean else None,
                "spread": spread,
                "matters": matters,
                "better": improved if matters else None,
            }
            if matters and abs(ratio) > score:
                score, top = abs(ratio), m
        knobs[label] = {"score": score, "top_metric": top, "metrics": metrics}
    ranking = sorted(knobs, key=lambda k: knobs[k]["score"], reverse=True)
    return {"ranking": ranking, "knobs": knobs}
    # END SOLUTION


def spec_crossover(rows: list[dict], baseline: str = "none") -> dict:
    """Where speculative decoding stops paying, per drafter and prompt set.

    `rows` hold one measurement each: "config", "prompts", "concurrency", "repeat" and
    "tpot_median_s". At a given concurrency a drafter pays when even its slowest repeat beats
    the baseline's fastest one; it has stopped paying at the first concurrency (going up)
    where that fails. The speedup is the baseline's mean TPOT over the drafter's.
    """
    out: dict = {}
    configs = sorted({r["config"] for r in rows} - {baseline})
    for prompts in sorted({r["prompts"] for r in rows}):
        for cfg in configs:
            points = []
            for c in sorted({r["concurrency"] for r in rows if r["prompts"] == prompts}):
                pick = [r for r in rows if r["prompts"] == prompts and r["concurrency"] == c]
                b = [r["tpot_median_s"] for r in pick if r["config"] == baseline]
                s = [r["tpot_median_s"] for r in pick if r["config"] == cfg]
                if not b or not s:
                    continue
                points.append(
                    {
                        "concurrency": c,
                        "speedup": st.mean(b) / st.mean(s),
                        "pays": max(s) < min(b),
                        "baseline_tpot_s": b,
                        "drafter_tpot_s": s,
                    }
                )
            stops = next((p["concurrency"] for p in points if not p["pays"]), None)
            out[f"{cfg}, {prompts}"] = {"points": points, "stops_paying_at": stops}
    return out


def step4_prediction(step4: dict, weights: str, context: int) -> dict[int, float]:
    """Predicted TPOT in seconds by batch size, read from step 4's result file.
    `weights` is "bf16" or "fp8 weights", as the file names them."""
    rows = step4["h100_prediction"][weights][str(context)]["rows"]
    return {r["batch"]: r["tpot_ms"] / 1000 for r in rows}


def fit_bandwidth_and_overhead(
    model: ModelSpec, hw: Hardware, points: list[tuple[int, int, float]]
) -> Hardware:
    """Fit the share of bandwidth (`mbu`) and the fixed time per step (`overhead_s`) to
    measured decode steps, keeping everything else in `hw`.

    `points` are (batch, context, measured step seconds) for decode steps that the roofline
    calls memory-bound. For those, step time = bytes / (bandwidth x mbu) + overhead, a straight
    line in the bytes the step reads. The slope gives the bandwidth the engine really reaches,
    and the intercept the time a step costs whatever it reads (scheduling, kernel launches,
    sampling). Both have a physical meaning, which is why these two are the ones to fit.
    """
    # BEGIN SOLUTION
    if len({(b, c) for b, c, _ in points}) < 2:
        raise ValueError("need at least two different decode steps to fit a line")
    x = np.array([step_bytes(model, decode_work(b, c)) for b, c, _ in points])
    y = np.array([t for _, _, t in points])
    slope, intercept = np.polyfit(x, y, 1)
    return replace(hw, mbu=float(1 / (slope * hw.bandwidth)), overhead_s=float(intercept))
    # END SOLUTION


def errors(model: ModelSpec, hw: Hardware, points: list[tuple[int, int, float]]) -> list[float]:
    """Predicted over measured TPOT, minus 1, for each (batch, context, measured) point."""
    return [tpot(model, hw, b, c) / t - 1 for b, c, t in points]
