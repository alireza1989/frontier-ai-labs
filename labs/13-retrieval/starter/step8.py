# Same as solution/step8.py: nothing to write in this file.
"""Step 8: 20 questions that need two pages, for the fixed pipeline and the agent. Paid API.

Run with ./run.sh step8 --model <litellm model id> (step 5's model). The questions are in
gold/multihop.jsonl, written by a language model from the corpus; each names the pages that
answer each of its two parts (its hops), an evidence phrase for each hop, and a reference answer.
No single page contains both evidence phrases (tests/test_gold.py checks this).

For each question it runs both approaches as step 7 does and records, per answer, how many of the
two hops it cites a page for and how many the model was shown. Whether the answer is right is
checked by hand against the reference answer, in results/step8_hand_check.md. It writes
step8_multihop.json (outputs/dry/ with --limit). --rescore recomputes the checks of the saved
file from its answers, with no API calls.
"""

from __future__ import annotations

import time
from pathlib import Path

from flab import results_dir, write_result

from .compare import check_args, estimate, parser, rescore, run_both, summary
from .shared import load_multihop

OUT = results_dir(__package__)


def main() -> int:
    p = parser(__doc__)
    args = p.parse_args()
    check_args(p, args)
    started = time.perf_counter()
    questions = load_multihop()
    types = {q["id"]: q["type"] for q in questions}
    if args.rescore:
        rescore(OUT / "step8_multihop.json", 2, types)
        return 0
    out = OUT if args.limit is None else Path("outputs") / "dry"
    estimate(args, len(questions[: args.limit]))

    def save(rows, spent):
        write_result(
            out / "step8_multihop.json",
            {
                "step": "13-retrieval step8",
                "model": args.model,
                "caps": {"max_steps": args.max_steps, "max_tokens": args.max_tokens},
                "checks": {"both_approaches_ran_every_question": len(rows) == len(questions)},
                "summary": summary(rows, 2, types),
                "cost_usd": spent,
                "rows": rows,
                "seconds": time.perf_counter() - started,
            },
        )

    rows, spent = run_both(args, questions, lambda q: q["gold"], save)
    s = summary(rows, 2)
    for side in ("fixed", "agent"):
        x = s[side]
        print(
            f"{side:>5}: cites pages for both hops in {x['all_hops_cited']} of {x['answers']}, "
            f"was shown both in {x['all_hops_shown']}; hops cited {x['hops_cited_counts']}"
        )
    print(f"Total cost ${spent:.4f}. Now check the answers against the reference answers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
