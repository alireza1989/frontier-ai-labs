# Same as solution/meta.py: nothing to write in this file.
"""Step 7: a small Meta-Harness.

A proposer agent reads every earlier harness version and writes the next.

The search folder `search/` holds one folder per version:

    search/v00/harness.json   the settings (a Config as JSON) and notes
    search/v00/score.json     pass rate on the dev split, cost per solved task, noise band
    search/v00/traces/        trajectory.jsonl files, failures included

`prompt_for_next` builds the request for the proposer (Claude Code, Codex or another coding
agent) that is pointed at this folder; `next_version` makes the folder for it. The proposer may
only change `harness.json` of the new version. Rounds run on the dev split only.
"""

from __future__ import annotations

import json
from pathlib import Path

SEARCH = Path(__file__).resolve().parents[1] / "search"


def versions(search: Path) -> list[Path]:
    return sorted(p for p in search.glob("v[0-9][0-9]") if p.is_dir())


def next_version(search: Path) -> Path:
    n = len(versions(search))
    folder = search / f"v{n:02d}"
    (folder / "traces").mkdir(parents=True)
    return folder


def prompt_for_next(search: Path, noise_band_points: float) -> str:
    """The request to the proposer: what is in the folder, what to write, and the rules."""
    rows = []
    for v in versions(search):
        score = json.loads((v / "score.json").read_text()) if (v / "score.json").exists() else {}
        rows.append(
            f"{v.name}: pass_rate={score.get('pass_rate')} "
            f"cost_per_solved={score.get('cost_per_solved_usd')}"
        )
    return (
        f"The folder {search} holds every version of an agent harness: its settings, its scores on "
        f"the dev tasks and its traces, including the failed ones. Read them, find what the "
        f"failures have in common, and write the settings for the next version into "
        f"{search}/v{len(versions(search)):02d}/harness.json. Change settings only: do not edit "
        f"earlier versions, and do not read any file outside {search}. A gain smaller than "
        f"{noise_band_points:.1f} points is noise.\n\nScores so far:\n" + "\n".join(rows)
    )


def overfit(dev_rate: float, test_rate: float, band_points: float) -> dict:
    """The dev-to-test drop in points, and whether it is larger than the noise band."""
    drop = 100 * (dev_rate - test_rate)
    return {"drop_points": drop, "overfit": drop > band_points}
