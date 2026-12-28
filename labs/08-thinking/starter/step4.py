# Same as solution/step4.py: nothing to write in this file.
"""Step 4: budget forcing in thinking mode.

Run with ./run.sh step4 (about 25 minutes). Writes step4_budget.json.

Qwen3-0.6B runs in thinking mode, and its thinking is capped at 256, 512 and 1,024 tokens. If
the model closes its thoughts early and budget is left, `</think>` is replaced by "Wait" and it
thinks on (at most 4 times). When the budget is spent, the thoughts are closed by hand and the
model writes its answer. The token total counts every token: the thoughts, each forced "Wait",
the forced closing, and the answer. Thinking is sampled at temperature 0.6 (top-p 0.95, top-k
20), the setting Qwen recommends for thinking mode, because greedy thinking tends to loop.
"""

from __future__ import annotations

import time

from flab import results_dir, seed_everything, write_result

from . import data, loops, modelio
from .shared import ANSWER_TOKENS, BUDGETS, SEED, SMALL, pick_problems, summarise

OUT = results_dir(__package__)


def main() -> None:
    seed_everything(SEED)
    problems = pick_problems(data.load_problems())
    sources = [p.source for p in problems]
    model, tok = modelio.load(modelio.fetch_model())
    methods, rows, examples = [], {}, {}
    for budget in BUDGETS:
        t0 = time.time()
        out = loops.run_budget_forcing(model, tok, problems, budget, ANSWER_TOKENS, SEED + 10)
        m = summarise(
            f"budget forcing, {budget} tokens",
            [o.correct for o in out],
            [o.n_tokens for o in out],
            sources,
        )
        m.update(
            budget=budget,
            mean_waits=sum(o.waits for o in out) / len(out),
            share_forced_closed=sum(o.hit_budget for o in out) / len(out),
            share_with_a_wait=sum(o.waits > 0 for o in out) / len(out),
            no_answer=sum(o.answer is None for o in out),
        )
        methods.append(m)
        rows[budget] = [[o.correct, o.n_tokens, o.waits, o.hit_budget] for o in out]
        examples[budget] = {
            "id": problems[0].id,
            "gold": problems[0].answer,
            "thinking": out[0].thinking,
            "answer": out[0].answer_text,
        }
        print(m, f"({time.time() - t0:.0f} s)")
    result = {
        "small_run": SMALL,
        "problems": len(problems),
        "settings": {
            "budgets": list(BUDGETS),
            "answer_tokens": ANSWER_TOKENS,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_waits": 4,
            "min_budget_left_for_wait": 32,
            "seed": SEED + 10,
            "thinking_mode": True,
        },
        "methods": methods,
        "example_first_problem": examples,
    }
    out_path = write_result(OUT / "step4_budget.json", result)
    write_result(
        OUT / "step4_rows.json",
        {"problem_ids": [p.id for p in problems], "rows_correct_tokens_waits_forced": rows},
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
