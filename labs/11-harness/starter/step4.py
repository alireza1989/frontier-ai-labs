# Same as solution/step4.py: nothing to write in this file.
"""Step 4: the context changes one at a time. Each rung of the ladder adds one change.

Run with ./run.sh step4 --yes   (paid: 6 more runs of 30 dev tasks; needs step 2's noise band)

Status: not run yet. The rungs are in harbor_agent.LADDER: naive (the start), a_stable_prefix,
b_offload, c_todo, d_phase_compaction, e_explore. A change counts only if its pass rate beats the
rung below by more than the noise band (the half-width of step 2's interval at the default
setting, or the spread, whichever is larger).
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench
from .harbor_agent import LADDER
from .metrics import read_job, summarise

OUT = results_dir(__package__)
RUNGS = [name for name, _ in LADDER if name != "f_fixit_hints"]


def counts(gain: float, band_points: float) -> bool:
    """A gain counts only if it is larger than the noise band (both in points)."""
    return gain > band_points


def main() -> None:
    noise_file = OUT / "step2_noise.json"
    if "--yes" not in sys.argv or not noise_file.exists():
        print("needs step 2's noise band and --yes for the paid runs. Not run.")
        return
    model, dev = bench.need_api(), json.loads(bench.SPLIT_FILE.read_text())["dev"]
    noise = json.loads(noise_file.read_text())["result"]["settings"]["default"]
    band_points = max(noise["spread_points"], 100 * noise["band"]["half_width"])
    table, previous = {}, None
    for rung in RUNGS:
        row = summarise(
            read_job(bench.run_job(bench.LOOP_AGENT, f"ladder-{rung}", dev, model, rung))
        )
        if previous is not None:
            row["gain_points"] = 100 * (row["pass_rate"] - previous["pass_rate"])
            row["counts"] = counts(row["gain_points"], band_points)
        table[rung] = previous = row
        print(rung, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    result = {"model": model, "noise_band_points": band_points, "ladder": table}
    print(f"wrote {write_result(OUT / 'step4_ladder.json', result)}")


if __name__ == "__main__":
    main()
