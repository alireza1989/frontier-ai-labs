# Same as solution/step8.py: nothing to write in this file.
"""Step 8: open the sealed split. Hand-tuned harness against the best searched one.

Run with ./run.sh step8 --yes   (paid: runs of the 30 sealed tasks)

Status: ran on 31 December 2026 with claude-haiku-5-5, b_offload (the best rung on dev) against
search version v02. Neither dev-to-sealed drop is larger than the noise band. The 10 private tasks
were not run. Run only after step 7 is finished: this is the one time the sealed tasks run. The
dev-to-test drop of each harness is compared with the noise band; a drop larger than the band means
the harness was tuned to the dev split.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir, write_result

from . import bench, meta
from .metrics import read_job, summarise

OUT = results_dir(__package__)


def main() -> None:
    if "--yes" not in sys.argv or "--tuned" not in sys.argv or "--searched" not in sys.argv:
        print("usage: step8 --yes --tuned <rung> --searched <search version>. Not run.")
        return
    tuned = sys.argv[sys.argv.index("--tuned") + 1]
    searched = sys.argv[sys.argv.index("--searched") + 1]
    model, spec = bench.need_api(), json.loads(bench.SPLIT_FILE.read_text())
    band = json.loads((OUT / "step2_noise.json").read_text())["result"]["settings"]["default"]
    band_points = max(band["spread_points"], 100 * band["band"]["half_width"])
    out = {}
    for label, variant, dev_job in (
        ("tuned", tuned, f"ladder-{tuned}"),
        ("searched", searched, f"search-{searched}"),
    ):
        dev_rate = summarise(read_job(bench.JOBS / dev_job))["pass_rate"]
        settings = None if label == "tuned" else str(meta.SEARCH / variant / "harness.json")
        job = bench.run_job(
            bench.LOOP_AGENT,
            f"sealed-{label}",
            spec["sealed"],
            model,
            None if settings else variant,
            settings_file=settings,
        )
        sealed = summarise(read_job(job))
        out[label] = {
            "harness": variant,
            "dev": dev_rate,
            "sealed": sealed["pass_rate"],
            **meta.overfit(dev_rate, sealed["pass_rate"], band_points),
        }
        print(label, out[label])
    path = write_result(
        OUT / "step8_sealed.json",
        {"model": model, "noise_band_points": band_points, "harnesses": out},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
