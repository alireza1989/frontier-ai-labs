# Same as solution/step3.py: nothing to write in this file.
"""Step 3: instrument everything. Cache hit rate and cost per solved task from the runs of step 2.

Run with ./run.sh step3 (free; reads outputs/jobs/noise-default-1..3).

Status: not run yet. The harness logs tokens, cache-read tokens (from the API's usage fields),
cost, tool calls, tool errors and steps for every task (harbor_agent.py and metrics.py).
"""

from __future__ import annotations

import os

from flab import results_dir, write_result

from . import bench
from .metrics import read_job, summarise

OUT = results_dir(__package__)


def main() -> None:
    runs = []
    for i in range(1, 4):
        folder = bench.JOBS / f"noise-default-{i}"
        if not any(folder.glob("*/result.json")):
            print("needs the runs of step 2. Not run.")
            return
        runs.append(summarise(read_job(folder)))
    for r in runs:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    result = {"model": os.environ.get("FLAB_API_MODEL"), "runs": runs}
    print(f"wrote {write_result(OUT / 'step3_instrumented.json', result)}")


if __name__ == "__main__":
    main()
