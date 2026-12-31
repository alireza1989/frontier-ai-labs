# Same as solution/step5.py: nothing to write in this file.
"""Step 5: one scoreboard. Every finished stage on GSM8K, MATH-500 and IFEval, with GPU-hours.

Ran on 31 December 2026 on one NVIDIA H100 80 GB (Google Cloud spot); README.md has the results.

Run with ./run.sh step5 on the GPU machine after step 4 (and again after steps 6 and 7, which add
the distilled and the LoRA models; scores already saved are reused). ./run.sh step5 --smoke runs
it on the tiny models of step 4's smoke run.

Rows: the base model, then each stage that has finished: sft, dpo, grpo (step 4), grpo_lora
(step 7) and distill (step 6). Every row uses the same prompts, greedy decoding and answer
extraction (scoreboard.py), and the table refuses to mix rows scored with different settings.
GPU-hours are the training time of each stage on one GPU, alone and summed from the base model,
and the time spent generating and scoring the benchmarks.

Writes step5_scoreboard.json: the table, each benchmark's settings and fuller scores, and the
config. The replies themselves stay in outputs/.
"""

from __future__ import annotations

import argparse
import json

from flab import write_result

from . import config as C
from .scoreboard import (
    ROWS,
    benchmarks_for,
    eval_path,
    model_ref,
    run_eval,
    table,
    wilson_interval,
)


def print_table(lines: list[dict], benchmarks) -> None:
    head = ["stage", *benchmarks, "train GPU-h", "cumulative GPU-h"]
    print("  ".join(f"{h:>16}" for h in head))
    for line in lines:
        cells = [line["stage"]]
        cells += ["-" if line[b] is None else f"{100 * line[b]:.1f}" for b in benchmarks]
        cells += [f"{line['train_gpu_hours']:.2f}", f"{line['cumulative_gpu_hours']:.2f}"]
        print("  ".join(f"{c:>16}" for c in cells))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--smoke", action="store_true", help="tiny random models (tier1.toml [smoke])")
    p.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    a = p.parse_args()
    cfg = C.load(smoke=a.smoke)
    root, out = C.root(__package__, a.smoke), C.results(__package__, a.smoke)
    benchmarks = benchmarks_for(cfg)
    for row in a.rows:
        ref = model_ref(row, cfg, root)
        if ref is None:
            print(f"== {row}: not trained yet, left off the table")
            continue
        print(f"== {row}", flush=True)
        run_eval(row, ref, cfg, root, __package__, benchmarks)

    lines = table(cfg, root, a.rows)
    print_table(lines, benchmarks)
    details = {}
    for line in lines:
        details[line["stage"]] = {
            b: json.loads(eval_path(root, line["stage"], b).read_text())["summary"]
            for b in benchmarks
        }
    intervals = {}  # 95% Wilson intervals of each headline score, from its counts
    for stage, summaries in details.items():
        intervals[stage] = {}
        for b, summary in summaries.items():
            n = summary["n"]
            k = summary["correct"] if "correct" in summary else round(summary["prompt_strict"] * n)
            intervals[stage][b] = wilson_interval(k, n)
    first = lines[0]["stage"]
    result = {
        "table": lines,
        "headline": {"gsm8k": "accuracy", "math500": "accuracy", "ifeval": "prompt_strict"},
        "intervals_95": intervals,
        "settings": {
            b: json.loads(eval_path(root, first, b).read_text())["settings"] for b in benchmarks
        },
        "details": details,
        "config": cfg,
    }
    print(f"wrote {write_result(out / 'step5_scoreboard.json', result)}")


if __name__ == "__main__":
    main()
