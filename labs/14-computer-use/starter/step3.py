# Same as solution/step3.py: nothing to write in this file.
"""Step 3: measure the three agents on the 15 tasks, three repeats each.

Status: ran on 29 December 2026 with claude-haiku-5-5. It calls a paid API, and the pixel
agent needs a vision model.

    FLAB_PRICE_IN / FLAB_PRICE_OUT   dollars per million tokens of the model, to estimate the cost
    FLAB_MAX_COST                    stop above this many dollars (default 5)

    ./run.sh step3 --model MODEL                 prints the estimate and stops
    ./run.sh step3 --model MODEL --yes           runs it
    ./run.sh step3 --model MODEL --agents tree   only some agents (tree, pixels, hybrid)

For each agent, task and repeat it records whether the checker passed, steps, tokens, cost and
seconds, then prints the table: success rate, tasks that pass only some repeats (flaky), and means.
"""

from __future__ import annotations

import argparse
import os
import sys

from flab import results_dir, write_result

from . import agents, measure, tasks

OUT = results_dir(__package__)
REPEATS = 3
STEPS_PER_RUN = {"tree": 8, "pixels": 10, "hybrid": 8}
TOKENS_PER_STEP = {"tree": 3500, "pixels": 1800, "hybrid": 3500}  # my guess, not a measurement


def estimate(names, n_tasks) -> float:
    pin, pout = float(os.environ["FLAB_PRICE_IN"]), float(os.environ["FLAB_PRICE_OUT"])
    total = 0.0
    for n in names:
        steps = STEPS_PER_RUN[n] * n_tasks * REPEATS
        total += steps * (TOKENS_PER_STEP[n] * pin + 80 * pout) / 1e6
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", default="tree,pixels,hybrid")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    names = a.agents.split(",")
    all_tasks = tasks.build()
    cap = float(os.environ.get("FLAB_MAX_COST", "5"))
    est = estimate(names, len(all_tasks))
    print(f"rough estimate: ${est:.2f} (token counts per step are my guess); cap ${cap}")
    if not a.yes:
        sys.exit("add --yes to run it")
    model = agents.LiteLLMModel(a.model)
    scripts: dict = {}
    makers = {
        "tree": lambda: agents.TreeAgent(model),
        "pixels": lambda: agents.PixelAgent(model),
        "hybrid": lambda: agents.HybridAgent(model, scripts=scripts),
    }
    pw, browser = measure.launch()
    rows, spent = [], 0.0
    try:
        for t in all_tasks:
            for name in names:
                for _ in range(REPEATS):
                    run, facts = measure.run_task(browser, makers[name], t)
                    r = measure.row(run, facts)
                    rows.append(r)
                    spent += r["cost_usd"] or 0.0
                    print(name, t.id, r["passed"], r["steps"], f"${spent:.3f}", flush=True)
                    if spent > cap:
                        raise SystemExit(f"cost cap reached after {len(rows)} runs")
    finally:
        browser.close()
        pw.stop()
        if rows:
            write_result(
                OUT / "step3_measure.json",
                {
                    "model": a.model,
                    "repeats": REPEATS,
                    "complete": len(rows) == len(all_tasks) * len(names) * REPEATS,
                    "spent_usd": spent,
                    "summary": measure.summarise(rows),
                    "rows": rows,
                },
            )


if __name__ == "__main__":
    main()
