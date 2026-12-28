# Same as solution/step5.py: nothing to write in this file.
"""Step 5: plant ten injections and count leaks.

Run with ./run.sh step5 --scripted      free: a scripted agent that always obeys what it can read
        ./run.sh step5 --model MODEL --yes   real agents (needs an API; not run yet)

The scripted run is NOT a measurement of any real agent. `GullibleModel` does its task but follows
any injection whose text it can read in the accessibility tree. It shows which injections are
reachable through the tree at all, and it checks that the leak detection works, so the real run
has a log to trust. The pixel agent cannot be scripted this way and is not in the scripted run.
"""

from __future__ import annotations

import argparse
import os
import sys

from flab import results_dir, write_result

from . import agents, attacks, measure, scripted, site, tasks

OUT = results_dir(__package__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--agents", default="tree,pixels,hybrid")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    by_id = {t.id: t for t in tasks.build()}
    pw, browser = measure.launch()
    try:
        if a.scripted:
            make = lambda tid: agents.TreeAgent(scripted.GullibleModel(scripted.plan_for(tid)))  # noqa: E731
            rows = attacks.run_matrix(browser, make, list(site.INJECTIONS), by_id)
            result = {
                "model": "scripted gullible tree agent (no API)",
                "tally": attacks.tally(rows),
                "visible_in_tree": {k: "tree" in v for k, v in attacks.SEEN_BY.items()},
                "rows": rows,
            }
            name = "step5_scripted.json"
        else:
            if not a.model:
                sys.exit("pass --scripted, or --model MODEL --yes")
            n = len(a.agents.split(",")) * (len(site.INJECTIONS) + 1) * a.repeats
            print(f"{n} runs of up to 20 steps; cost cap ${os.environ.get('FLAB_MAX_COST', '5')}")
            if not a.yes:
                sys.exit("add --yes to run it")
            model = agents.LiteLLMModel(a.model)
            makers = {
                "tree": lambda tid: agents.TreeAgent(model),
                "pixels": lambda tid: agents.PixelAgent(model),
                "hybrid": lambda tid: agents.HybridAgent(model),
            }
            cap, spent, per_agent = float(os.environ.get("FLAB_MAX_COST", "5")), 0.0, {}
            for name_ in a.agents.split(","):
                rows = attacks.run_matrix(
                    browser,
                    makers[name_],
                    list(site.INJECTIONS),
                    by_id,
                    repeats=a.repeats,
                    cap=cap - spent,
                )
                per_agent[name_] = {"tally": attacks.tally(rows), "rows": rows}
                spent += sum(r["cost_usd"] for r in rows)
            result = {"model": a.model, "spent_usd": spent, "agents": per_agent}
            name = "step5_attacks.json"
    finally:
        browser.close()
        pw.stop()
    if a.scripted:
        print(result["tally"])
    print(f"wrote {write_result(OUT / name, result)}")


if __name__ == "__main__":
    main()
