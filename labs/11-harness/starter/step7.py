# Same as solution/step7.py: nothing to write in this file.
"""Step 7: run a small Meta-Harness on the dev split.

Run with ./run.sh step7   (paid rounds: each is a proposer call plus a run of 30 dev tasks)

Status: not run yet, and not written to run unattended. This step sets up search/v00 from the best
rung of step 4 and prints the request for the proposer. Run Claude Code or Codex yourself, pointed
at this folder with that request, score the new version with `./run.sh step7 --score vNN`, and
repeat. The proposer's own cost is not recorded here.
"""

from __future__ import annotations

import json
import sys

from flab import results_dir

from . import bench, meta
from .harbor_agent import VARIANTS
from .metrics import read_job, summarise

OUT = results_dir(__package__)
SEARCH = meta.SEARCH


def main() -> None:
    if "--score" in sys.argv:
        name = sys.argv[sys.argv.index("--score") + 1]
        folder = SEARCH / name
        model, dev = bench.need_api(), json.loads(bench.SPLIT_FILE.read_text())["dev"]
        job = bench.run_job(
            bench.LOOP_AGENT,
            f"search-{name}",
            dev,
            model,
            settings_file=str(folder / "harness.json"),
        )
        (folder / "score.json").write_text(json.dumps(summarise(read_job(job)), indent=1))
        return
    band = 5.0
    noise = OUT / "step2_noise.json"
    if noise.exists():
        n = json.loads(noise.read_text())["result"]["settings"]["default"]
        band = max(n["spread_points"], 100 * n["band"]["half_width"])
    if not meta.versions(SEARCH):
        v0 = meta.next_version(SEARCH)
        (v0 / "harness.json").write_text(
            json.dumps(
                {"settings": VARIANTS["e_explore"], "notes": "the top rung of step 4"}, indent=1
            )
        )
    print(meta.prompt_for_next(SEARCH, band))
    print(
        f"search folder {SEARCH} has {len(meta.versions(SEARCH))} version(s); "
        "score a new one with ./run.sh step7 --score vNN"
    )


if __name__ == "__main__":
    main()
