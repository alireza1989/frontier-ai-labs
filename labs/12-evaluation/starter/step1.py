# Same as solution/step1.py: nothing to write in this file.
"""Step 1: install Harbor and run a 30-task Terminal-Bench 2 subset with mini-SWE-agent.

Run with ./run.sh step1        picks the tasks and records versions and limits (free)
         ./run.sh step1 --yes   also runs the 30 tasks once with FLAB_API_MODEL (paid)

Status of the paid run: not run yet. The free part writes tasks30.json (the 30 task names, fixed
from then on) and results/step1_setup.json (versions, limits, dataset size).

The brief's command uses `-d terminal-bench@2.0`. In Harbor 0.31.0's registry the dataset is
called terminal-bench/terminal-bench-2 (89 tasks), so this step downloads that one.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench, stats

OUT = results_dir(__package__)


def summarise(job_dir) -> dict:
    trials = stats.read_job(job_dir)
    solved = [t for t in trials.values() if t["reward"] >= 1.0]
    cost = sum(t["cost_usd"] or 0.0 for t in trials.values())
    tokens = sum((t["input_tokens"] or 0) + (t["output_tokens"] or 0) for t in trials.values())
    return {
        "trials": len(trials),
        "errored": sum(t["errored"] for t in trials.values()),
        "pass_rate": len(solved) / len(trials),
        "total_tokens": tokens,
        "total_cost_usd": cost,
        "tokens_per_solved_task": tokens / len(solved) if solved else None,
        "usd_per_solved_task": cost / len(solved) if solved else None,
    }


def main() -> None:
    dataset_dir = bench.download_dataset()
    if not bench.SUBSET_FILE.exists():
        names = bench.pick_subset(dataset_dir)
        bench.SUBSET_FILE.write_text(
            json.dumps(
                {"dataset": bench.DATASET, "seed": bench.SUBSET_SEED, "tasks": names}, indent=1
            )
            + "\n"
        )
    tasks = bench.subset()
    limits = {t: bench.task_limits(dataset_dir / t) for t in tasks}
    result = {
        "dataset": bench.DATASET,
        "dataset_tasks_total": sum(1 for d in dataset_dir.iterdir() if d.is_dir()),
        "subset": tasks,
        "container_limits_by_task": limits,
        "versions": bench.versions(),
        "agent": bench.AGENT,
        "paid_run": "not run yet",
    }
    print(f"{len(tasks)} tasks; versions {result['versions']}")
    if "--yes" in sys.argv:
        model = bench.need_api()
        job = bench.run_job("run1", tasks, model)
        result["model"] = model
        result["paid_run"] = summarise(job)
        print(result["paid_run"])
    else:
        print("paid run skipped: pass --yes (and set FLAB_API_MODEL) to run the 30 tasks once")
    print(f"wrote {write_result(OUT / 'step1_setup.json', result)}")


if __name__ == "__main__":
    main()
