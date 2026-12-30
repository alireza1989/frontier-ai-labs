# Same as solution/step2.py: nothing to write in this file.
"""Step 2: repeat the 30 tasks five times with nothing changed, and compute the noise band.

Run with ./run.sh step2 --yes   (paid: four more runs of step 1's 30 tasks; set FLAB_API_MODEL)

Status: not run yet. Without --yes this prints what it needs and stops.
"""

from __future__ import annotations

import sys

from flab import results_dir, write_result

from . import bench, stats

OUT = results_dir(__package__)


def main() -> None:
    if "--yes" not in sys.argv:
        print(
            f"needs {bench.REPEATS} runs of the 30 tasks with a paid API: "
            "pass --yes, with FLAB_API_MODEL set. Not run."
        )
        return
    model, tasks = bench.need_api(), bench.subset()
    runs = [bench.run_job(f"run{i}", tasks, model) for i in range(1, bench.REPEATS + 1)]
    jobs = [stats.read_job(r) for r in runs]
    assert all(len(j) == len(tasks) for j in jobs), "a run has missing trials; run step 2 again"
    scores = [sum(t["reward"] >= 1.0 for t in j.values()) / len(j) for j in jobs]
    band = stats.noise_band(scores)
    cost = sum(t["cost_usd"] or 0.0 for j in jobs for t in j.values())
    print(f"pass rate per run {[round(s, 3) for s in scores]}; band {band}")
    result = {
        "model": model,
        "runs": len(runs),
        "pass_rate_per_run": scores,
        "noise_band": band,
        # a trial that errors (for example the agent's install failing) counts as not solved
        "errored_per_run": [sum(t["errored"] for t in j.values()) for j in jobs],
        "total_cost_usd": cost,
        "versions": bench.versions(),
    }
    print(f"wrote {write_result(OUT / 'step2_noise.json', result)}")


if __name__ == "__main__":
    main()
