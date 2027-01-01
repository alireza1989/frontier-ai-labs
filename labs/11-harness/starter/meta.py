# Same as solution/meta.py: nothing to write in this file.
"""Step 7: a small Meta-Harness.

A proposer agent reads every earlier harness version and writes the next.

The search folder `search/` holds one folder per version:

    search/v00/harness.json   the settings (a Config as JSON) and notes (the proposer's reason)
    search/v00/hooks.py       optional: harness code for this version (see HOOKS below)
    search/v00/score.json     pass rate on the dev split, cost per solved task, cost of all trials
    search/v00/tasks.json     one row per dev task: solved or not, why the run stopped, steps
    search/v00/traces/        each task's trajectory.jsonl (and Harbor's exception, if any),
                              failures included

`prompt_for_next` builds the request for the proposer (Claude Code, Codex or another coding
agent) that is pointed at this folder; `next_version` makes the folder for it. The proposer
writes only the new version's `harness.json` and, if it wants, its `hooks.py`. Rounds run on the
dev split only.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

SEARCH = Path(__file__).resolve().parents[1] / "search"

# What a version's hooks.py may define. Each name is optional; the loop calls what is there.
HOOKS = {
    "SYSTEM_EXTRA": "a string added to the end of the system prompt (it stays the same every "
    "turn, so the prefix stays stable)",
    "may_finish": "may_finish(agent, reply) -> str | None: called when the model replies with no "
    "tool call; return a message to send back (the run goes on) or None to let it end",
    "shape_output": "shape_output(agent, call, code, out) -> str: called on every tool result "
    "after offloading and hints; return the text the model sees",
}


def versions(search: Path) -> list[Path]:
    return sorted(p for p in search.glob("v[0-9][0-9]") if p.is_dir())


def next_version(search: Path) -> Path:
    n = len(versions(search))
    folder = search / f"v{n:02d}"
    (folder / "traces").mkdir(parents=True)
    return folder


def load_hooks(folder: Path, drop=()) -> SimpleNamespace | None:
    """The hooks in the version's hooks.py, or None if it has none. Only the names in HOOKS are
    kept (helpers and imports in the file are left alone), minus those in `drop`."""
    path = folder / "hooks.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"harness_hooks_{folder.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(
        **{n: getattr(module, n) for n in HOOKS if hasattr(module, n) and n not in drop}
    )


def trial_rows(job: Path) -> list[dict]:
    """One row per trial of a Harbor job: task, solved, why the run stopped, steps, tool calls,
    and Harbor's exception type (a trial Harbor stopped has no stop reason from the agent)."""
    rows = []
    for path in sorted(job.glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        meta = (r.get("agent_result") or {}).get("metadata") or {}
        rows.append(
            {
                "task": r["task_name"].split("/")[-1],
                "trial": path.parent.name,
                "solved": float(rewards.get("reward", 0)) >= 1.0,
                "stop_reason": meta.get("stop_reason"),
                "steps": meta.get("steps"),
                "tool_calls": meta.get("tool_calls"),
                "tool_errors": meta.get("tool_errors"),
                "exception": (r.get("exception_info") or {}).get("exception_type"),
            }
        )
    return rows


def save_traces(folder: Path, job: Path) -> list[dict]:
    """Copy each trial's trajectory (and Harbor's exception text) into `folder`/traces/, and
    write `folder`/tasks.json, so the proposer finds every version's traces next to its score."""
    traces = folder / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    rows = trial_rows(job)
    for row in rows:
        trial = job / row["trial"]
        for source, name in (
            (trial / "agent" / "trajectory.jsonl", f"{row['task']}.jsonl"),
            (trial / "exception.txt", f"{row['task']}.exception.txt"),
        ):
            if source.exists():
                shutil.copyfile(source, traces / name)
    (folder / "tasks.json").write_text(json.dumps(rows, indent=1))
    return rows


def best(search: Path) -> Path:
    """The scored version with the highest dev pass rate; a tie goes to the lower cost per
    solved task (all trials), then to the earlier version."""
    scored = [v for v in versions(search) if (v / "score.json").exists()]
    if not scored:
        raise ValueError(f"no scored version in {search}")

    def key(v: Path):
        s = json.loads((v / "score.json").read_text())
        cost = s.get("cost_per_solved_usd_all_trials") or s.get("cost_per_solved_usd")
        return (-s["pass_rate"], cost if cost is not None else float("inf"), v.name)

    return min(scored, key=key)


def prompt_for_next(search: Path, noise_band_points: float) -> str:
    """The request to the proposer: what is in the folder, what to write, and the rules."""
    rows = []
    for v in versions(search):
        score = json.loads((v / "score.json").read_text()) if (v / "score.json").exists() else {}
        rows.append(
            f"{v.name}: pass_rate={score.get('pass_rate')} "
            f"cost_per_solved={score.get('cost_per_solved_usd')}"
        )
    new = f"{search}/v{len(versions(search)):02d}"
    hooks = "\n".join(f"- {name}: {what}" for name, what in HOOKS.items())
    return (
        f"The folder {search} holds every version of an agent harness: its settings "
        f"(harness.json), its code (hooks.py, if the version has one), its scores on the dev "
        f"tasks (score.json, tasks.json) and its traces (traces/), including the failed ones. "
        f"Read them, find what the failures have in common, and write the next version: "
        f"{new}/harness.json with the settings and a short reason in `notes`, and, if no "
        f"setting can express the change, {new}/hooks.py with any of these names:\n{hooks}\n"
        f"Do not edit earlier versions, and do not read any file outside {search}. A gain "
        f"smaller than {noise_band_points:.1f} points is noise.\n\nScores so far:\n"
        + "\n".join(rows)
    )


def overfit(dev_rate: float, test_rate: float, band_points: float) -> dict:
    """The dev-to-test drop in points, and whether it is larger than the noise band."""
    drop = 100 * (dev_rate - test_rate)
    return {"drop_points": drop, "overfit": drop > band_points}
