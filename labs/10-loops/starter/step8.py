# Same as solution/step8.py: nothing to write in this file.
"""Step 8: the failure log of the overnight run: a tests-passing curve and every stall classified.

Run with ./run.sh step8            after step 7 (it reads results/step7_*; no GPU needed)
         ./run.sh step8 --smoke    on step 7's smoke run (outputs/smoke/)
         ./run.sh step8 --tag big  on step 7's run with that tag

Status: ran on 31 December 2026 on step 7's results (README).

It plots tests passing against hours, shades the stalls, and writes each
stall with its sessions, their signals, the failure mode and the one-line fix from failures.py.
The modes are my own six, because the brief refers to six from the chapter's summary without
listing them (NOTES.md). The classification is a rule of thumb, so the result is a first draft
of the failure log: read each stall's session log in step7_sessions.jsonl.gz before trusting it.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import failures
from .step7 import suffix

OUT = results_dir(__package__)


def plot(curve: list[dict], stalls: list[dict], total: int, path: Path) -> Path:
    import matplotlib.pyplot as plt

    from flab.plot import save, use_style

    use_style()
    fig, ax = plt.subplots()
    hours = [p["t_s"] / 3600 for p in curve]
    ax.step(hours, [p["passed"] for p in curve], where="post", label="tests passing")
    for i, s in enumerate(stalls):
        ax.axvspan(s["start_h"], s["end_h"], color="#c2c2c2", alpha=0.4, lw=0)
        ax.text(s["start_h"], total * 0.98 - (i % 3) * total * 0.05, s["mode"], fontsize=7)
    ax.set_xlabel("hours since the run started")
    ax.set_ylabel(f"acceptance tests passing (of {total})")
    ax.set_xlim(left=0)
    ax.set_ylim(0, total + 1)
    ax.set_title("Overnight run: tests passing, stalls shaded")
    return save(fig, path)


def main() -> None:
    smoke = "--smoke" in sys.argv
    src = Path("outputs/smoke") if smoke else OUT
    tag = suffix()
    run = json.loads((src / f"step7_overnight{tag}.json").read_text())["result"]
    with gzip.open(src / run["session_logs"], "rt") as f:
        events = [json.loads(line) for line in f]
    log = failures.failure_log(run["sessions"], run["curve"], events)
    total = run["final"]["total"]
    figure = plot(run["curve"], log["stalls"], total, src / f"step8_curve{tag}.png")
    for s in log["stalls"]:
        print(
            f"{s['start_h']:.2f}-{s['end_h']:.2f} h, sessions {s['sessions']}, stuck at"
            f" {s['passed']}: {s['mode']}. Fix: {s['fix']}"
        )
    result = {
        "smoke": smoke,
        "final": run["final"],
        "elapsed_hours": run["elapsed_hours"],
        "figure": figure.name,
        "classified_by": "the rules in failures.classify, not read by a person yet",
        **log,
    }
    print(f"wrote {write_result(src / f'step8_failures{tag}.json', result)}")


if __name__ == "__main__":
    main()
