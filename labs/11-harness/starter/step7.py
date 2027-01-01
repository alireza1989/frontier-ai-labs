# Same as solution/step7.py: nothing to write in this file.
"""Step 7: run a small Meta-Harness on the dev split.

Run with ./run.sh step7               set up search/v00 and print the request for the proposer
         ./run.sh step7 --score vNN   (paid: 30 dev tasks) score a version the proposer wrote
         ./run.sh step7 --summary     writes results/step7_search.json: every version's settings,
                                      code, notes and score (search/ itself is not committed)

Status: ran on 31 December 2026 and 1 January 2027 with claude-haiku-5-5: v00 (the top rung of step
4) and 14 proposed versions, v01 to v14. Each proposed version's settings, code (hooks.py) and notes
were written by a language model acting as the proposer, not by me. No version beat another by more
than the noise band; v06 was the best on dev (21 of 30). It is not written to run
unattended. This step sets up search/v00 from the top rung of step 4 and prints the request for
the proposer. Run Claude Code or Codex yourself, pointed at this folder with that request, score
the new version with `./run.sh step7 --score vNN`, and repeat. Scoring copies every trial's
trajectory into the version's traces/ and writes its tasks.json, so the next proposal can read
them. The proposer's own cost is not recorded here.
"""

from __future__ import annotations

import json
import os
import sys

from flab import results_dir, write_result

from . import bench, meta
from .harbor_agent import VARIANTS
from .metrics import read_job, summarise
from .step3 import audit_job

OUT = results_dir(__package__)
SEARCH = meta.SEARCH
PROPOSER = "a language model acting as the proposer (a coding agent pointed at search/)"


def noise_band_points() -> float:
    noise = OUT / "step2_noise.json"
    if not noise.exists():
        return 5.0
    n = json.loads(noise.read_text())["result"]["settings"]["default"]
    return max(n["spread_points"], 100 * n["band"]["half_width"])


def score(folder) -> dict:
    """Pass rate and the rest from Harbor's record, plus the cost of all trials (step 3's
    audit: a trial Harbor stopped has its cost taken from the agent's own log)."""
    job = bench.JOBS / f"search-{folder.name}"
    out = summarise(read_job(job))
    audit = audit_job(job)
    out["cost_usd_recorded_by_harbor"] = audit["cost_usd_recorded_by_harbor"]
    out["cost_usd_all_trials"] = audit["cost_usd"]
    out["cost_per_solved_usd_all_trials"] = audit["cost_per_solved_usd"]
    out["trials_with_no_recorded_usage"] = audit["trials_with_no_recorded_usage"]
    return out


def estimate_usd(n_tasks: int) -> float | None:
    """A guess at one run's cost: the mean cost per task (all trials) of the scored versions."""
    costs = []
    for v in meta.versions(SEARCH):
        s = json.loads((v / "score.json").read_text()) if (v / "score.json").exists() else {}
        if s.get("cost_usd_all_trials") is not None:
            costs.append(s["cost_usd_all_trials"] / s["tasks"])
    return n_tasks * sum(costs) / len(costs) if costs else None


def summary() -> dict:
    versions = []
    for folder in meta.versions(SEARCH):
        s = folder / "score.json"
        hooks = folder / "hooks.py"
        tasks = folder / "tasks.json"
        rows = json.loads(tasks.read_text()) if tasks.exists() else []
        stops: dict[str, int] = {}
        for r in rows:
            why = r["stop_reason"] or f"harbor: {r['exception']}"
            stops[why] = stops.get(why, 0) + 1
        versions.append(
            {
                "version": folder.name,
                **json.loads((folder / "harness.json").read_text()),
                "hooks_py": hooks.read_text() if hooks.exists() else None,
                "score": json.loads(s.read_text()) if s.exists() else None,
                "solved_tasks": sorted(r["task"] for r in rows if r["solved"]),
                "stop_reasons": dict(sorted(stops.items())),
            }
        )
    best = meta.best(SEARCH).name if any(v["score"] for v in versions) else None
    return {
        "model": os.environ.get("FLAB_API_MODEL"),
        "proposer": PROPOSER,
        "noise_band_points": noise_band_points(),
        "best_on_dev": best,
        "versions": versions,
    }


def main() -> None:
    if "--summary" in sys.argv:
        print(f"wrote {write_result(OUT / 'step7_search.json', summary())}")
        return
    if "--score" in sys.argv:
        name = sys.argv[sys.argv.index("--score") + 1]
        folder = SEARCH / name
        model, dev = bench.need_api(), json.loads(bench.SPLIT_FILE.read_text())["dev"]
        guess = estimate_usd(len(dev))
        if guess is not None and not (bench.JOBS / f"search-{name}").exists():
            print(
                f"estimate: about ${guess:.2f} for {len(dev)} dev tasks (the mean so far)",
                flush=True,
            )
        job = bench.run_job(
            bench.LOOP_AGENT,
            f"search-{name}",
            dev,
            model,
            settings_file=str(folder / "harness.json"),
        )
        meta.save_traces(folder, job)
        result = score(folder)
        (folder / "score.json").write_text(json.dumps(result, indent=1))
        print(
            f"{name}: {result['pass_rate']:.1%} on dev, "
            f"${result['cost_usd_all_trials']:.2f} for all trials"
        )
        return
    band = noise_band_points()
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
