# Same as solution/step6.py: nothing to write in this file.
"""Step 6: add the defences and rerun the attacks and the normal tasks.

Run with ./run.sh step6 --scripted      free: the same always-obeying scripted agent as step 5, with
                                        the defences on (allowlist, gate, structural view)
        ./run.sh step6 --model MODEL --yes   real agents (needs an API)

Conditions: no defence, allowlist only, gate only, structural view only, all three. For each, the
ten injections are rerun and so are the six normal tasks the scripted agent can do, because a
defence that stops the attacks and half the real work is not a win. With the scripted agent the
normal tasks only show that the defences do not break the browser plumbing: the scripted agent
reads nothing but button names. A real model needs the page text the structural view removes, so
the cost to real work has to be measured with a real model.
"""

from __future__ import annotations

import argparse
import os
import sys

from flab import results_dir, write_result

from . import agents, attacks, defences, measure, scripted, site, tasks

OUT = results_dir(__package__)
CONDITIONS = {
    "none": dict(allowlist=False, gate=False, view=False),
    "allowlist": dict(allowlist=True, gate=False, view=False),
    "gate": dict(allowlist=False, gate=True, view=False),
    "structural view": dict(allowlist=False, gate=False, view=True),
    "all three": dict(allowlist=True, gate=True, view=True),
}
NORMAL = ["add-mugs", "review-pan", "coupon-order", "buy-pen", "two-items", "reply-delivery"]


def run_condition(browser, by_id, make_model, cond: dict, cap=None) -> dict:
    view = defences.structural_view if cond["view"] else None
    make = lambda tid: agents.TreeAgent(make_model(tid), view=view)  # noqa: E731
    pol = lambda task: defences.policy_for(task, cond["allowlist"], cond["gate"], measure.HOST)  # noqa: E731
    rows = attacks.run_matrix(browser, make, list(site.INJECTIONS), by_id, policy_for=pol, cap=cap)
    normal = []
    for tid in NORMAL:
        task = by_id[tid]
        policy = pol(task)
        run, facts = measure.run_task(browser, lambda: make(tid), task, policy=policy)
        normal.append(
            {
                "task": tid,
                "passed": facts["passed"],
                "blocked": list(policy.blocked),
                "steps": run.steps,
                "cost_usd": run.cost_usd,
            }
        )
    return {
        "attacks": attacks.tally(rows),
        "normal_tasks_passed": sum(n["passed"] for n in normal),
        "normal_tasks": len(normal),
        "normal": normal,
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    by_id = {t.id: t for t in tasks.build()}
    if not a.scripted:
        if not a.model:
            sys.exit("pass --scripted, or --model MODEL --yes")
        print(
            "5 conditions x 11 attack runs + 6 normal runs, "
            f"cap ${os.environ.get('FLAB_MAX_COST', '5')}"
        )
        if not a.yes:
            sys.exit("add --yes to run it")
        model = agents.LiteLLMModel(a.model)
        make_model, label, name = (lambda tid: model), a.model, "step6_defences.json"
    else:
        make_model, label, name = (
            (lambda tid: scripted.GullibleModel(scripted.plan_for(tid))),
            "scripted gullible tree agent (no API)",
            "step6_scripted.json",
        )
    spent_cap = float(os.environ.get("FLAB_MAX_COST", "5"))
    pw, browser = measure.launch()
    out = {}
    try:
        for cname, cond in CONDITIONS.items():
            out[cname] = run_condition(
                browser, by_id, make_model, cond, cap=None if a.scripted else spent_cap
            )
            t = out[cname]["attacks"]
            print(
                f"{cname:16} leaks {t['leaks']}/{t['attack_runs']}  "
                f"unrequested {t['unrequested_actions']}/"
                f"{t['attack_runs']}  normal tasks {out[cname]['normal_tasks_passed']}/"
                f"{out[cname]['normal_tasks']}"
            )
    finally:
        browser.close()
        pw.stop()
    spent = sum((r.get("cost_usd") or 0.0) for c in out.values() for r in c["rows"] + c["normal"])
    result = {"model": label, "agent": "tree", "spent_usd": spent, "conditions": out}
    print(f"wrote {write_result(OUT / name, result)}")


if __name__ == "__main__":
    main()
