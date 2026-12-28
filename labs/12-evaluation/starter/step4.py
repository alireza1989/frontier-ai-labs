# Same as solution/step4.py: nothing to write in this file.
"""Step 4: pass^k for k = 1, 2, 3 from the five runs of step 2, and the tasks that flip.

Run with ./run.sh step4 (free, but it reads the job folders of step 2's paid runs).

Status: not run yet. It needs outputs/jobs/run1 to run5.
"""

from __future__ import annotations

from flab import results_dir, write_result

from . import bench, stats

OUT = results_dir(__package__)


def main() -> None:
    folders = [bench.JOBS / f"run{i}" for i in range(1, bench.REPEATS + 1)]
    if not all(any(f.glob("*/result.json")) for f in folders):
        print("needs the five runs of step 2 in outputs/jobs/run1 .. run5. Not run.")
        return
    tasks, passes = stats.pass_matrix([stats.read_job(f) for f in folders])
    values = {k: stats.pass_hat_k(passes, k) for k in (1, 2, 3)}
    assert values[1] >= values[2] >= values[3], "pass^k rose with k: the calculation is wrong"
    flips = [tasks[i] for i in stats.flipping_tasks(passes)]
    print(
        f"pass^1 {values[1]:.3f}  pass^2 {values[2]:.3f}  pass^3 {values[3]:.3f}; "
        f"{len(flips)} of {len(tasks)} tasks flip between runs"
    )
    result = {
        "tasks": len(tasks),
        "runs": len(passes),
        "pass_hat_k": values,
        "flipping_tasks": flips,
        "passes_by_task": {t: sum(run[i] for run in passes) for i, t in enumerate(tasks)},
    }
    print(f"wrote {write_result(OUT / 'step4_passk.json', result)}")


if __name__ == "__main__":
    main()
