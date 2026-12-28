# Same as solution/step2.py: nothing to write in this file.
"""Step 2: a baseline on 20 Terminal-Bench 2 tasks, this loop against mini-SWE-agent.

Run with ./run.sh step2 --yes   (paid: 40 trials, the course says $20-50 for all of Tier 0)

Status: not run yet. Without --yes it picks the 20 tasks (free) and stops. Both agents get the
same tasks and the same FLAB_API_MODEL. The loop should land within 10 points of mini-SWE-agent.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import ablation, bench

OUT = results_dir(__package__)


def main() -> None:
    dataset = bench.download_dataset()
    if not bench.SUBSET_FILE.exists():
        bench.SUBSET_FILE.write_text(
            json.dumps(
                {"dataset": bench.DATASET, "seed": bench.SEED, "tasks": bench.pick_subset(dataset)},
                indent=1,
            )
            + "\n"
        )
    tasks = json.loads(bench.SUBSET_FILE.read_text())["tasks"]
    result = {"tasks": tasks, "paid_runs": "not run yet"}
    if "--yes" in sys.argv:
        model = bench.need_api()
        loop_job = bench.run_job(bench.LOOP_AGENT, "loop-baseline", tasks, model, "baseline")
        mini_job = bench.run_job(bench.MINI, "mini-swe-agent", tasks, model)
        result["model"] = model
        result["loop"] = ablation.summarise(ablation.read_trials(loop_job))
        result["mini_swe_agent"] = ablation.summarise(ablation.read_trials(mini_job))
        gap = result["mini_swe_agent"]["pass_rate"] - result["loop"]["pass_rate"]
        result["gap_points"] = 100 * gap
        print(result)
    else:
        print(f"picked {len(tasks)} tasks; pass --yes (and set FLAB_API_MODEL) for the paid runs")
        return  # nothing was measured, so no result file
    print(f"wrote {write_result(OUT / 'step2_baseline.json', result)}")


if __name__ == "__main__":
    main()
