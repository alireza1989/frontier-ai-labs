# Same as solution/step2.py: nothing to write in this file.
"""Step 2: check the verifiers environment with vf-validate.

Run with ./run.sh step2   (uses the `train` dependency group)

vf-validate runs two checks per task with no model: gold (the reference answer must score 1.0) and
noop (an untouched task must not already pass). It runs on all 300 tasks, train and held out.
The multi-turn variant (a run_sql tool, see session.py) is used by step 3 and does not go through
vf-validate, because that needs a model; a scripted test covers its tool.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

OUT = results_dir(__package__)
RUNS = Path("outputs/validate")


def validate(split: str) -> dict:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(["solution", "."])}
    cmd = [
        "vf-validate",
        "sql_env",
        "--taskset.split",
        split,
        "--runtime.type",
        "subprocess",
        "-o",
        str(RUNS / split),
        "--clean",
        "true",
    ]
    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    summary = next((RUNS / split).glob("*/summary.json"))
    return json.loads(summary.read_text())


def main() -> None:
    if not Path("tasks/train.jsonl").exists():
        sys.exit("run ./run.sh step1 first")
    result = {}
    for split in ("train", "heldout"):
        s = validate(split)
        result[split] = {"total": s["total"], "checks": s["checks"], "valid_rate": s["valid_rate"]}
        print(split, result[split])
    print(f"wrote {write_result(OUT / 'step2_validate.json', result)}")


if __name__ == "__main__":
    main()
