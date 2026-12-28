# Same as solution/step4.py: nothing to write in this file.
"""Step 4: the ablation table, and which ingredient bought the most per dollar.

Run with ./run.sh step4 (free; reads the job folders of steps 2 and 3).

Status: not run yet. It needs outputs/jobs/loop-baseline, loop-baseline-rerun and loop-<variant>.
"""

from __future__ import annotations

from flab import results_dir, write_result

from . import ablation, bench
from .harbor_agent import VARIANTS

OUT = results_dir(__package__)


def main() -> None:
    table = {}
    for variant in VARIANTS:
        name = "loop-baseline" if variant == "baseline" else f"loop-{variant}"
        folder = bench.JOBS / name
        if not any(folder.glob("*/result.json")):
            print(f"needs {folder}: run steps 2 and 3 first. Not run.")
            return
        table[variant] = ablation.summarise(ablation.read_trials(folder))
    rerun = ablation.summarise(ablation.read_trials(bench.JOBS / "loop-baseline-rerun"))
    best = ablation.best_per_dollar(table)
    for name, row in table.items():
        print(
            f"{name:12} pass {row['pass_rate']:.2f}  $/solved {row['cost_per_solved_usd']}  "
            f"tokens/task {row['tokens_per_task']:.0f}  s/task {row['seconds_per_task']}"
        )
    print(f"baseline rerun pass rate {rerun['pass_rate']:.2f}; best per dollar: {best}")
    result = {"table": table, "baseline_rerun": rerun, "best_per_dollar": best}
    print(f"wrote {write_result(OUT / 'step4_table.json', result)}")


if __name__ == "__main__":
    main()
