# Same as solution/step3.py: nothing to write in this file.
"""Step 3: the loops without thinking mode, all on the same 200 problems.

Run with ./run.sh step3 (about 40 minutes). Writes step3_loops.json and step3_samples.json.

Qwen3-0.6B answers with thinking switched off. The methods:

- greedy chain of thought: one reply, no sampling;
- self-consistency, best-of-N by the model's mean log-probability, and pass@N, at N = 4, 8, 16:
  16 replies are sampled once per problem (temperature 0.7, top-p 0.95) and N of them are used,
  the first N. So the N = 4 method is a strict subset of the N = 16 one, and each costs the
  tokens of the replies it used;
- self-refinement: the greedy reply, then two rounds in which the model checks its last reply
  and corrects it. Round 2's cost includes the greedy reply and round 1.

Accuracy is the share of the 200 problems where the final answer matches the gold answer.
Tokens are generated tokens per problem, measured, not including the prompt. pass@N is the
ceiling: it counts a problem as solved if any of the N replies is right, which a real system
can't know. It is plotted so the other methods have something to be compared with.
"""

from __future__ import annotations

import time

from flab import results_dir, seed_everything, write_result

from . import data, loops, modelio
from .shared import (
    MAX_TOKENS,
    N_SAMPLES,
    NS,
    REFINE_ROUNDS,
    SEED,
    SMALL,
    TEMP,
    TOP_P,
    WORK,
    pick_problems,
    summarise,
    write_json,
)

OUT = results_dir(__package__)


def main() -> None:
    seed_everything(SEED)
    problems = pick_problems(data.load_problems())
    sources = [p.source for p in problems]
    model, tok = modelio.load(modelio.fetch_model())
    methods = []

    t0 = time.time()
    greedy = loops.run_samples(model, tok, problems, 1, MAX_TOKENS, 0.0, 1.0, SEED)
    first = [g[0] for g in greedy]
    methods.append(
        summarise(
            "greedy chain of thought",
            [s.correct for s in first],
            [s.n_tokens for s in first],
            sources,
        )
    )
    print(methods[-1], f"({time.time() - t0:.0f} s)")

    t0 = time.time()
    samples = loops.run_samples(model, tok, problems, N_SAMPLES, MAX_TOKENS, TEMP, TOP_P, SEED + 1)
    print(f"{N_SAMPLES} samples per problem took {time.time() - t0:.0f} s")
    for n in NS:
        sub = [s[:n] for s in samples]
        toks = [loops.tokens_of(x) for x in sub]
        methods.append(
            summarise(
                f"self-consistency N={n}", [loops.vote(x).correct for x in sub], toks, sources
            )
        )
        methods.append(
            summarise(
                f"best-of-{n} by log-probability",
                [loops.best_by_logprob(x).correct for x in sub],
                toks,
                sources,
            )
        )
        methods.append(
            summarise(f"pass@{n} (ceiling)", [loops.any_correct(x) for x in sub], toks, sources)
        )
        for m in methods[-3:]:
            print(m)
    # one sample on its own, to show what sampling at temperature 0.7 costs in accuracy
    methods.append(
        summarise(
            "one sample (temperature 0.7)",
            [s[0].correct for s in samples],
            [s[0].n_tokens for s in samples],
            sources,
        )
    )

    t0 = time.time()
    chain = loops.run_refine(model, tok, problems, first, REFINE_ROUNDS, MAX_TOKENS)
    refine_rows = []
    for r in range(1, REFINE_ROUNDS + 1):
        toks = [sum(s.n_tokens for s in c[: r + 1]) for c in chain]
        methods.append(
            summarise(
                f"self-refinement, {r} round{'s' if r > 1 else ''}",
                [c[r].correct for c in chain],
                toks,
                sources,
            )
        )
        print(methods[-1])
    for c in chain:
        refine_rows.append([s.correct for s in c])
    print(f"refinement took {time.time() - t0:.0f} s")

    changed = [(a, b) for a, b in ((r[0], r[-1]) for r in refine_rows)]
    flips = {
        "right_to_wrong": sum(a and not b for a, b in changed),
        "wrong_to_right": sum(b and not a for a, b in changed),
    }
    write_json(WORK / "samples.json", [[s.__dict__ for s in ss] for ss in samples])
    result = {
        "small_run": SMALL,
        "problems": len(problems),
        "settings": {
            "n_samples": N_SAMPLES,
            "temperature": TEMP,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "refine_rounds": REFINE_ROUNDS,
            "seed": SEED,
            "thinking_mode": False,
        },
        "methods": methods,
        "refinement_flips_round0_to_last": flips,
        "truncated_replies": {
            "greedy": sum(s.n_tokens >= MAX_TOKENS for s in first),
            "samples": sum(s.n_tokens >= MAX_TOKENS for ss in samples for s in ss),
        },
        "example_greedy_reply": {
            "id": problems[0].id,
            "gold": problems[0].answer,
            "reply": first[0].text,
            "tokens": first[0].n_tokens,
        },
        "example_refined_reply": chain[0][-1].text,
    }
    out = write_result(OUT / "step3_loops.json", result)
    # the per-problem table: whether each sample was right, and how long it was
    table = {
        "problem_ids": [p.id for p in problems],
        "greedy": [[s.correct, s.n_tokens] for s in first],
        "samples": [
            [[s.correct, s.n_tokens, round(s.mean_logprob, 4)] for s in ss] for ss in samples
        ],
        "refinement_correct_by_round": refine_rows,
    }
    write_result(OUT / "step3_samples.json", table)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
