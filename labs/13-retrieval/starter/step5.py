# Same as solution/step5.py: nothing to write in this file.
"""Step 5: answer from the top 5 chunks and cite them. NOT RUN: it calls a paid API.

Run with ./run.sh step5 --model <litellm model id> [--limit N]. It needs the matching API key
in the environment (for example ANTHROPIC_API_KEY). It writes step5_answers.json with every
answer, the chunk ids it cited, and the tokens and cost per call, and stops once the running cost
reaches --budget (default $5); the call in flight can go a little over. The file is rewritten
after every answer, so a crash keeps what was already paid for.

The automatic check is only that every cited id was one of the five chunks shown. Whether an
answer is correct needs a person: read 30 of them against the cited chunks and record the
verdicts in results/step5_hand_check.md. Without that file the step is not finished.
"""

from __future__ import annotations

import argparse
import time

import torch

from flab import results_dir, write_result

from .answer import ask, cited_ids
from .shared import DATA, final_rankings, load_data

OUT = results_dir(__package__)
WORK = DATA.parent / "work" / (__package__ or "script")


def save(args, rows, spent, started) -> None:
    ok = all(r["cited_only_shown"] for r in rows)
    write_result(
        OUT / "step5_answers.json",
        {
            "step": "13-retrieval step5",
            "model": args.model,
            "checks": {"every_cited_id_was_one_of_the_five_chunks_shown": ok},
            "cost_usd": spent,
            "answers": rows,
            "seconds": time.perf_counter() - started,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", required=True, help="a litellm model id, for example a small hosted model"
    )
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--budget", type=float, default=5.0, help="stop before spending more (USD)")
    args = parser.parse_args()
    started = time.perf_counter()
    data = load_data(WORK)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rankings = final_rankings(data, device, WORK)
    rows, spent = [], 0.0
    for q, ranking in list(zip(data.questions, rankings, strict=True))[: args.limit]:
        if spent >= args.budget:
            print(f"Stopping: spent ${spent:.4f} of the ${args.budget} budget.")
            break
        shown = [data.chunks[i] for i in ranking[:5]]
        answer, usage = ask(args.model, q["question"], shown)
        spent += usage["cost_usd"]
        cited = cited_ids(answer)
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "gold": q["gold"],
                "shown": [c["id"] for c in shown],
                "answer": answer,
                "cited": cited,
                "cited_only_shown": all(c in {s["id"] for s in shown} for c in cited),
                "cited_gold_page": any(c.split("#")[0] == q["gold"] for c in cited),
                **usage,
            }
        )
        print(f"{q['id']}: cited {cited}  (${spent:.4f} so far)")
        save(args, rows, spent, started)
    ok = all(r["cited_only_shown"] for r in rows)
    print(f"{sum(r['cited_gold_page'] for r in rows)} of {len(rows)} answers cite the gold page.")
    print(f"Total cost ${spent:.4f}. Now hand-check 30 answers; see the docstring.")
    save(args, rows, spent, started)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
