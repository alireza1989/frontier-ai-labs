# Same as solution/step7.py: nothing to write in this file.
"""Step 7: the fixed pipeline against the agent on the same 100 questions. It calls a paid API.

Run with ./run.sh step7 --model <litellm model id>. Use step 5's model, so the only difference is
retrieval; the step checks that the id matches step5_answers.json. For each question it runs the
fixed pipeline (the top 5 chunks and one answer call, as in step 5), then the agent, and records
both answers, the chunks each was shown, the tokens, the dollars and the seconds from question
to answer. It writes step7_compare.json after every question, and stops once the running cost
reaches --budget. With --limit it is a dry run and writes to outputs/dry/ instead. With
--rescore it recomputes the checks of the saved file from its answers, with no API calls.

Accuracy is graded as in step 5: automatically, whether the answer cites a chunk of the gold page
(a lower bound, since other pages can also answer), and by hand for the same 30 random
questions as step 5's hand check, in results/step7_hand_check.md.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from flab import results_dir, write_result

from .compare import check_args, estimate, parser, rescore, run_both, summary
from .grade import hand_check_ids
from .shared import load_questions

OUT = results_dir(__package__)
STEP5 = OUT / "step5_answers.json"


def main() -> int:
    p = parser(__doc__)
    args = p.parse_args()
    check_args(p, args)
    started = time.perf_counter()
    questions = load_questions()
    types = {q["id"]: q["type"] for q in questions}
    if args.rescore:
        rescore(OUT / "step7_compare.json", 1, types)
        return 0
    step5 = json.loads(STEP5.read_text())["result"] if STEP5.exists() else None
    if step5 and step5["model"] != args.model:
        print(f"Note: step 5 used {step5['model']}, not {args.model}; the check below will fail.")
    out = OUT if args.limit is None else Path("outputs") / "dry"
    estimate(args, len(questions[: args.limit]))

    def save(rows, spent):
        shown5 = {a["id"]: a["shown"] for a in step5["answers"]} if step5 else {}
        write_result(
            out / "step7_compare.json",
            {
                "step": "13-retrieval step7",
                "model": args.model,
                "caps": {"max_steps": args.max_steps, "max_tokens": args.max_tokens},
                "checks": {
                    "same_model_as_step5": bool(step5) and step5["model"] == args.model,
                    "both_approaches_ran_every_question": len(rows) == len(questions),
                },
                "fixed_top5_same_as_step5": sum(
                    r["fixed"]["shown"] == shown5.get(r["id"]) for r in rows
                ),
                "hand_check_ids": hand_check_ids(questions),
                "summary": summary(rows, 1, types),
                "cost_usd": spent,
                "rows": rows,
                "seconds": time.perf_counter() - started,
            },
        )

    rows, spent = run_both(args, questions, lambda q: [[q["gold"]]], save)
    s = summary(rows, 1)
    for side in ("fixed", "agent"):
        x = s[side]
        pq = x["per_question"]
        print(
            f"{side:>5}: {x['all_hops_cited']} of {x['answers']} cite the gold page; per question "
            f"{pq['input_tokens']['mean']:,.0f} input and "
            f"{pq['output_tokens']['mean']:,.0f} output tokens, ${pq['cost_usd']['mean']:.5f}, "
            f"{pq['seconds']['median']:.1f} s median"
        )
    print(f"Total cost ${spent:.4f}. Now hand-check the 30 answers listed under hand_check_ids.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
