# Same as solution/step3.py: nothing to write in this file.
"""Step 3: add the five ingredients one at a time, rerunning the 20 tasks after each.

Run with ./run.sh step3 --yes   (paid: 6 more runs of 20 tasks; needs step 2's task file)

Status: ran on 31 December 2026 with claude-haiku-5-5. The variants are in harbor_agent.VARIANTS:
baseline (a second run, to see how much the score moves with no change), done_check, progress,
evaluator, compaction, guardrails. In these runs compaction never triggered and the guardrails
never blocked a command or reached their dollar cap (step 4's audit counts this), so those two
variants ran the same loop as the baseline.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import ablation, bench
from .harbor_agent import VARIANTS

OUT = results_dir(__package__)


def main() -> None:
    if "--yes" not in sys.argv or not bench.SUBSET_FILE.exists():
        print("needs step 2's task file and --yes for the paid runs. Not run.")
        return
    model, tasks = bench.need_api(), json.loads(bench.SUBSET_FILE.read_text())["tasks"]
    table = {}
    for variant in VARIANTS:
        name = "loop-baseline-rerun" if variant == "baseline" else f"loop-{variant}"
        job = bench.run_job(bench.LOOP_AGENT, name, tasks, model, variant)
        table[variant] = ablation.summarise(ablation.read_trials(job))
        print(variant, table[variant])
    result = {"model": model, "variants": table}
    print(f"wrote {write_result(OUT / 'step3_variants.json', result)}")


if __name__ == "__main__":
    main()
