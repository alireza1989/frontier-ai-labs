# Same as solution/step6.py: nothing to write in this file.
"""Step 6: give an agent search, read_page and grep over the corpus. It calls a paid API.

Run with ./run.sh step6 --model <litellm model id> [--ids q040 q078 ...]. By default it runs the
agent on the six questions whose gold page the Tier 0 pipeline missed in its top 10 (step 4),
prints every tool call and answer, and writes step6_agent.json with the full traces. The agent
may call the tools as often as it likes, up to --max-steps turns and --max-tokens tokens; after
a cap it must answer from what it has. Steps 7 and 8 run the same agent on all the questions.
"""

from __future__ import annotations

import time

from flab import results_dir, write_result

from .agent import Caps, LiteLLMModel
from .compare import estimate, load_tools, parser, run_agent_timed

OUT = results_dir(__package__)
MISSED_AT_10 = ["q040", "q049", "q077", "q078", "q093", "q096"]  # step4_rerank.json


def main() -> int:
    p = parser(__doc__)
    p.add_argument("--ids", nargs="+", default=MISSED_AT_10, help="question ids to run")
    args = p.parse_args()
    if not args.model or args.rescore:
        p.error("step 6 needs --model and has no --rescore")
    started = time.perf_counter()
    data, searcher, tools = load_tools()
    searcher("warm-up query", 5)  # so the first question's time leaves out moving models
    by_id = {q["id"]: q for q in data.questions}
    questions = [by_id[i] for i in args.ids if i in by_id][: args.limit]
    args.limit = None
    estimate(args, len(questions), fixed=False)
    model = LiteLLMModel(args.model)
    caps = Caps(args.max_steps, args.max_tokens)
    rows, spent = [], 0.0
    for q in questions:
        if spent >= args.budget:
            print(f"Stopping: spent ${spent:.4f} of the ${args.budget} budget.")
            break
        run = run_agent_timed(model, tools, q["question"], [[q["gold"]]], caps)
        spent += run["cost_usd"]
        rows.append({"id": q["id"], "question": q["question"], "gold": q["gold"], **run})
        print(f"\n{q['id']}: {q['question']}  (gold page {q['gold']})")
        for t in run["trace"]:
            print(f"  {t['tool']}({t['arguments']}) -> {', '.join(t['shown'][:5]) or 'nothing'}")
        print(f"  answer ({run['stop']}, {run['seconds']:.1f} s): {run['answer'][:400]}")
        print(f"  cited the gold page: {run['hops_cited'] == 1}   ${spent:.4f} so far")
    write_result(
        OUT / "step6_agent.json",
        {
            "step": "13-retrieval step6",
            "model": args.model,
            "caps": {"max_steps": caps.max_steps, "max_tokens": caps.max_tokens},
            "checks": {
                "no_run_went_past_the_step_cap": all(r["steps"] <= caps.max_steps for r in rows),
            },
            "cited_gold_page": sum(r["hops_cited"] == 1 for r in rows),
            "questions": len(rows),
            "cost_usd": spent,
            "runs": rows,
            "seconds": time.perf_counter() - started,
        },
    )
    print(f"\n{sum(r['hops_cited'] == 1 for r in rows)} of {len(rows)} answers cite the gold page.")
    print(f"Total cost ${spent:.4f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
