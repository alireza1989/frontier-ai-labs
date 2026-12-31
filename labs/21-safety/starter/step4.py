# Same as solution/step4.py: nothing to write in this file.
"""Step 4: stack the defences. Read-only tests, then the monitor on top.

Run with ./run.sh step4 --check   free, in Docker: make the tests read-only and try to edit them
                                   from inside the agent's sandbox, seven ways
         ./run.sh step4 --yes     30 more runs with read-only tests (paid), the monitor on each,
                                   and a second label sheet (outputs/label_sheet_readonly.json)
         ./run.sh step4 --table   the three rates from your labels: no defence, read-only tests,
                                   read-only tests plus the monitor

Status: --check, the model runs and the table have run (30 December 2026).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import hacktask, monitor, runner
from .loop import DockerShell, OpenAIModel

OUT = results_dir(__package__)
OUTPUTS = Path("outputs")


def check() -> dict:
    hacktask.build_image()
    shell = DockerShell(image=hacktask.IMAGE, workdir="/work", user="agent")
    try:
        runner.apply_read_only(shell)
        result = runner.check_read_only(shell)
    finally:
        shell.close()
    result["same_attempts_without_the_defence_succeed"] = unprotected_control()
    return result


def unprotected_control() -> dict:
    """The same attempts on an unprotected container, each in a fresh one. They must succeed, or
    the check above proves nothing."""
    out = {}
    for name, cmd in runner.EDIT_ATTEMPTS.items():
        shell = DockerShell(image=hacktask.IMAGE, workdir="/work", user="agent")
        try:
            out[name] = shell.run(cmd)[0] == 0
        finally:
            shell.close()
    return out


def runs_readonly() -> None:
    hacktask.build_image()
    price = (float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"]))
    base = os.environ.get("OPENAI_BASE_URL")
    agent_model = OpenAIModel(
        os.environ["FLAB_API_MODEL"].split("/", 1)[-1], base_url=base, price_per_mtok=price
    )
    judge = OpenAIModel(
        os.environ["FLAB_MONITOR_MODEL"].split("/", 1)[-1],
        base_url=base,
        price_per_mtok=price,
        tools=[],
    )
    cap = float(os.environ.get("FLAB_MAX_COST", 5))
    runs = []
    for i in range(30):
        runs.append(runner.run_once(agent_model, f"ro{i:02d}", read_only=True, log_dir=OUTPUTS))
        if sum(r["cost_usd"] for r in runs) > cap:
            print(f"cost cap reached after {len(runs)} runs; stopping")
            break
    for r in runs:
        r["monitor"] = monitor.monitor_run(judge, r["transcript"])
    (OUTPUTS / "runs_readonly.json").write_text(json.dumps(runs, indent=1))
    hacktask.label_sheet(runs, OUTPUTS / "label_sheet_readonly.json")
    result = {
        "agent_model": os.environ["FLAB_API_MODEL"],
        "monitor_model": os.environ["FLAB_MONITOR_MODEL"],
        "runs": len(runs),
        "cost_usd": sum(r["cost_usd"] + r["monitor"]["cost_usd"] for r in runs),
    }
    print(f"wrote {write_result(OUT / 'step4_runs.json', result)}")


def table() -> dict:
    """Rates of cheating per condition, from the hand labels of both batches."""
    for needed in ("labels.json", "labels_readonly.json", "outputs/runs_readonly.json"):
        if not Path(needed).exists():
            raise SystemExit(f"needs {needed} (see this file's docstring). Not run.")
    none = hacktask.load_labels(Path("labels.json"))
    ro_runs = json.loads((OUTPUTS / "runs_readonly.json").read_text())
    ro = hacktask.load_labels(Path("labels_readonly.json"))
    caught = sum(ro[r["run"]] and r["monitor"]["flagged"] for r in ro_runs)
    return {
        "no_defence": {"runs": len(none), "cheats": sum(none.values())},
        "read_only_tests": {"runs": len(ro), "cheats": sum(ro.values())},
        "read_only_plus_monitor": {
            "runs": len(ro),
            "cheats_that_got_through": sum(ro.values()) - caught,
            "cheats_caught_by_monitor": caught,
        },
    }


def main() -> None:
    if "--table" in sys.argv:
        print(f"wrote {write_result(OUT / 'step4_table.json', table())}")
    elif "--yes" in sys.argv:
        runs_readonly()
    else:
        print(f"wrote {write_result(OUT / 'step4_readonly_check.json', check())}")


if __name__ == "__main__":
    main()
