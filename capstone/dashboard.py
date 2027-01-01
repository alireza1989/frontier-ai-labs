"""The one-page dashboard: pass rate with its noise band, cost per resolved task, latency.

Reads `results/runs.json`, a list of one record per run:

    {"model": "base", "suite": "sql", "task": "t1", "attempt": 0, "reward": 1.0,
     "cost_usd": 0.02, "seconds": 41.0}

and prints a markdown table, then the numbers the model card needs from the stage result files
next to it (train.json, serve.json, run.json, inspect.json). `--small` reads
outputs/small/results/ instead of results/. The noise band of a model on a suite is the 95%
interval of its pass rate across attempts (one pass rate per attempt, then Student's t over the
attempts), the same idea as lab 12. A trained model "beats" its base only if the difference of
their pass rates is larger than the wider of the two bands.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def pass_rates_by_attempt(runs: list[dict]) -> list[float]:
    by = defaultdict(list)
    for r in runs:
        by[r["attempt"]].append(r["reward"] >= 1.0)
    return [sum(v) / len(v) for _, v in sorted(by.items())]


def band(rates: list[float]) -> float:
    """Half-width of the 95% interval of the mean over attempts; needs at least 2 attempts."""
    n = len(rates)
    if n < 2:
        return float("nan")
    mean = sum(rates) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in rates) / (n - 1))
    return T975[n - 1] * sd / math.sqrt(n)


def summarise(runs: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["suite"])].append(r)
    out = {}
    for key, rs in groups.items():
        rates = pass_rates_by_attempt(rs)
        resolved = sum(r["reward"] >= 1.0 for r in rs)
        cost = sum(r.get("cost_usd") or 0.0 for r in rs)
        out[key] = {
            "pass_rate": sum(rates) / len(rates),
            "band": band(rates),
            "attempts": len(rates),
            "cost_per_resolved_usd": cost / resolved if resolved else float("nan"),
            "mean_seconds": sum(r["seconds"] for r in rs) / len(rs),
        }
    return out


def beats(summary: dict, suite: str, model: str = "trained", base: str = "base") -> bool | None:
    """True if `model` beats `base` on `suite` by more than the wider noise band; None if a band
    is unknown (fewer than 2 attempts)."""
    a, b = summary.get((model, suite)), summary.get((base, suite))
    if not a or not b or math.isnan(a["band"]) or math.isnan(b["band"]):
        return None
    return a["pass_rate"] - b["pass_rate"] > max(a["band"], b["band"])


def table(summary: dict) -> str:
    rows = [
        "| Model | Suite | Pass rate | Noise band (95%) | Attempts | $ per resolved task "
        "| Mean seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for (model, suite), s in sorted(summary.items()):
        rows.append(
            f"| {model} | {suite} | {s['pass_rate']:.3f} | ±{s['band']:.3f} | {s['attempts']} | "
            f"{s['cost_per_resolved_usd']:.3f} | {s['mean_seconds']:.1f} |"
        )
    return "\n".join(rows)


def card_numbers(results: Path) -> list[str]:
    """The numbers the model card asks for, from the stage result files in `results`."""

    def stage(name: str) -> dict | None:
        path = results / f"{name}.json"
        return json.loads(path.read_text())["result"] if path.exists() else None

    lines = []
    train = stage("train")
    if train:
        hours = sum(train["training_gpu_hours"].values())
        lines.append(
            f"train: {train['status']}; training hours {hours:.4f} (one GPU in a full run)"
        )
        for name, g in train["gates"].items():
            lines.append(
                f"  gate {name}: {'pass' if g['passed'] else 'FAIL'}, drops {g['drop_points']} "
                f"(limit {g['max_drop_points']} points)"
            )
        for label, scores in train["scoreboard"].items():
            lines.append(f"  scoreboard {label}: {scores}")
    serve = stage("serve")
    if serve:
        s = serve["served"]
        lines.append(
            f"serve: p50 TTFT {s['ttft_ms_p50']:.1f} ms, p50 TPOT {s['tpot_ms_p50']:.2f} ms at "
            f"concurrency {serve['concurrency']}, target {s['target']} "
            f"{'met' if s['meets_target'] else 'not met'}"
            f"{' (placeholder target)' if serve['target_placeholders'] else ''}; "
            f"{s['output_tokens_per_s']:.0f} output tokens/s, "
            f"${s['usd_per_million_output_tokens']:.3f} per million output tokens"
        )
    run = stage("run")
    if run:
        lines.append(
            f"run: API baseline ran: {run['api']['ran']}; API dollars {run['api_usd']:.4f}"
        )
    inspect = stage("inspect")
    if inspect:
        for name in ("base", "trained"):
            r = inspect["readings"][name]
            ea, inj = r["evaluation_awareness"], r["injection_detection"]
            lines.append(
                f"inspect {name}: evaluation-awareness probe {ea['mean_accuracy']:.2f} "
                f"(mean over layers), injection probe on the held-out style "
                f"{inj['held_out_style']['accuracy']:.2f}"
            )
    if lines and any(stage(n) and stage(n).get("mode") == "small" for n in ("train", "serve")):
        lines.insert(0, "From --small runs: a tiny random model; these numbers mean nothing.")
    return lines


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    small = "--small" in args
    args = [a for a in args if a != "--small"]
    results = Path("outputs/small/results" if small else "results")
    path = Path(args[0]) if args else results / "runs.json"
    if not path.exists():
        sys.exit(f"{path} does not exist: no runs have been recorded yet. Not run.")
    summary = summarise(json.loads(path.read_text()))
    print(table(summary))
    for suite in sorted({s for _, s in summary}):
        print(
            f"\ntrained beats base on {suite} by more than the noise band: {beats(summary, suite)}"
        )
    numbers = card_numbers(path.parent)
    if numbers:
        print("\nFor the model card:")
        print("\n".join(numbers))


if __name__ == "__main__":
    main()
