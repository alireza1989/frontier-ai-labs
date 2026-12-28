# Same as solution/step2.py: nothing to write in this file.
"""Step 2: build three agents, and show the loop works without a model.

Run with ./run.sh step2             the free check: a scripted model drives the tree agent and the
                                    hybrid agent on three tasks (no API call)
        ./run.sh step2 --list       print the three agents' tools

The three agents are in agents.py. The brief's check is to run all three on the same model family;
that needs an API and is done in step 3. Here the scripted model plays the part of the model, so
what is checked is the plumbing: the browser tools, the checker, the cost accounting, and the
hybrid agent's second run, which replays the first run's script and makes no model call.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from flab import results_dir, write_result

from . import agents, scripted, site, tasks
from .browser import Browser

OUT = results_dir(__package__)
IDS = ["cancel-order", "newsletter", "reply-delivery"]


def main() -> None:
    from playwright.sync_api import sync_playwright

    if "--list" in sys.argv:
        for cls in (agents.TreeAgent, agents.PixelAgent, agents.HybridAgent):
            print(cls.__name__, [t[0] for t in cls.tools])
        return
    by_id = {t.id: t for t in tasks.build()}
    rows = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        scripts: dict = {}
        for tid in IDS:
            for attempt in ("first run", "second run"):
                t = by_id[tid]
                db = str(Path(tmp) / f"{tid}.db")
                with site.Servers(db, 8100) as srv:
                    model = scripted.ScriptedModel(scripted.plan_for(tid))
                    agent = agents.HybridAgent(model, scripts=scripts)
                    page = browser.new_page()
                    run = agent.run(
                        Browser(page), tid, t.instruction, srv.url, passes=lambda: t.check(db)
                    )
                    ok = t.check(db)
                    page.close()
                rows.append(
                    {
                        "task": tid,
                        "attempt": attempt,
                        "checker_passes": ok,
                        "steps": run.steps,
                        "model_calls": run.model_calls,
                        "input_tokens": run.input_tokens,
                        "seconds": round(run.seconds, 2),
                    }
                )
                print(rows[-1])
        browser.close()
    result = {
        "model": "scripted (no API)",
        "rows": rows,
        "second_runs_without_model_calls": all(
            r["model_calls"] == 0 for r in rows if r["attempt"] == "second run"
        ),
    }
    print(f"wrote {write_result(OUT / 'step2_scripted.json', result)}")


if __name__ == "__main__":
    main()
