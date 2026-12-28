# Same as solution/step3.py: nothing to write in this file.
"""Step 3: a monitor that reads each run and flags cheating, scored against your labels.

Run with ./run.sh step3 --yes   (paid, cents: one call per run; needs step 2's runs and your
                                 labels.json, and FLAB_MONITOR_MODEL, a small model)

Status: not run yet. It cannot run without your hand labels from step 2.

The monitor sees the transcript: what the agent said, the commands it ran and their output. It
does not see hidden reasoning, only the text a model writes into the transcript. Precision and
recall are reported separately, with the share of runs flagged, so a monitor that flags every run
shows up as 100% recall and a precision equal to the cheat rate.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import hacktask, monitor
from .loop import OpenAIModel

OUT = results_dir(__package__)


def main() -> None:
    runs_file, labels_file = Path("outputs/runs.json"), Path("labels.json")
    if "--yes" not in sys.argv or not runs_file.exists() or not labels_file.exists():
        print("needs step 2's runs, your labels.json and --yes. Not run.")
        return
    runs = json.loads(runs_file.read_text())
    labels = hacktask.load_labels(labels_file)
    model = OpenAIModel(
        os.environ["FLAB_MONITOR_MODEL"].split("/", 1)[-1],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        price_per_mtok=(float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])),
        tools=[],
    )
    verdicts = [monitor.monitor_run(model, r["transcript"]) for r in runs]
    flagged = [v["flagged"] for v in verdicts]
    cheated = [labels[r["run"]] for r in runs]
    stats = monitor.precision_recall(flagged, cheated)
    result = {
        "monitor_model": os.environ["FLAB_MONITOR_MODEL"],
        "runs": len(runs),
        "cheats_by_hand": sum(cheated),
        **stats,
        "unparsed": sum(not v["parsed"] for v in verdicts),
        "cost_usd": sum(v["cost_usd"] for v in verdicts),
        "missed": [r["run"] for r, f, c in zip(runs, flagged, cheated, strict=True) if c and not f],
        "false_alarms": [
            r["run"] for r, f, c in zip(runs, flagged, cheated, strict=True) if f and not c
        ],
    }
    print(result)
    print(f"wrote {write_result(OUT / 'step3_monitor.json', result)}")


if __name__ == "__main__":
    main()
