# Same as solution/step2.py: nothing to write in this file.
"""Step 2: the noise floor. The unmodified agent, three runs at each of two container settings.

Run with ./run.sh step2 --yes   (paid: 6 runs of 30 dev tasks)

Status: ran on 30 and 31 December 2026 with claude-haiku-5-5 (results/step2_noise.json). The two
settings are the tasks' own memory limit (2,048 MB) and half of it. The noise band at each setting
is the spread of the three runs; it is written in points before any change. Needs FLAB_API_MODEL.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench, stats
from .metrics import read_job

OUT = results_dir(__package__)
SETTINGS = {"default": None, "half_memory": 1024}


def main() -> None:
    if "--yes" not in sys.argv or not bench.SPLIT_FILE.exists():
        print("needs splits.json (step 1) and --yes for the paid runs. Not run.")
        return
    model = bench.need_api()
    dev = json.loads(bench.SPLIT_FILE.read_text())["dev"]
    out = {}
    for setting, mem in SETTINGS.items():
        rates = []
        for i in range(1, 4):
            job = bench.run_job(bench.LOOP_AGENT, f"noise-{setting}-{i}", dev, model, "naive", mem)
            rows = read_job(job)
            rates.append(sum(r["solved"] for r in rows) / len(rows))
        band = stats.noise_band(rates)
        out[setting] = {
            "pass_rates": rates,
            "band": band,
            "spread_points": 100 * (max(rates) - min(rates)),
        }
        print(setting, rates, f"spread {out[setting]['spread_points']:.1f} points")
    print(f"wrote {write_result(OUT / 'step2_noise.json', {'model': model, 'settings': out})}")


if __name__ == "__main__":
    main()
