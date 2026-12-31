# Same as solution/step3.py: nothing to write in this file.
"""Step 3: change only the container (half the memory) and compare with the noise band.

Run with ./run.sh step3 --yes   (paid: three runs of the 30 tasks; needs step 2's band)

Status: not run yet. The memory limit of every task in the subset is 2,048 MB, so this runs them
with --override-memory-mb 1024.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench, stats

OUT = results_dir(__package__)


def main() -> None:
    band_file = OUT / "step2_noise.json"
    if "--yes" not in sys.argv or not band_file.exists():
        print(
            "needs step 2's noise band (results/step2_noise.json) and --yes for the paid "
            "runs. Not run."
        )
        return
    model, tasks = bench.need_api(), bench.subset()
    band = json.loads(band_file.read_text())["result"]["noise_band"]
    runs = [
        bench.run_job(f"half{i}", tasks, model, memory_mb=1024)
        for i in range(1, bench.HALVED_RUNS + 1)
    ]
    jobs = [stats.read_job(r) for r in runs]
    scores = [sum(t["reward"] >= 1.0 for t in j.values()) / len(j) for j in jobs]
    mean = sum(scores) / len(scores)
    outside = stats.outside_band(scores, band)
    print(
        f"half memory: {[round(s, 3) for s in scores]} mean {mean:.3f}; baseline "
        f"{band['mean']:.3f} +- {band['half_width']:.3f}; outside the band: {outside}"
    )
    result = {
        "model": model,
        "memory_mb": 1024,
        "pass_rate_per_run": scores,
        "mean": mean,
        "baseline_band": band,
        "shift": mean - band["mean"],
        "outside_band": outside,
        "errored": sum(t["errored"] for j in jobs for t in j.values()),
        "total_cost_usd": sum(t["cost_usd"] or 0.0 for j in jobs for t in j.values()),
    }
    print(f"wrote {write_result(OUT / 'step3_memory.json', result)}")


if __name__ == "__main__":
    main()
