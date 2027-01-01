# Same as solution/plan.py: nothing to write in this file.
"""Print Tier 1's plan: every run of steps 6 to 8 with its size, tokens and compute, and how long
it would take on an A100 or an H100. Runs on a laptop in a second; it trains nothing.

Run with ./run.sh plan. The hours are estimates from an assumed share of each GPU's peak
throughput (scaling.GPUS), not measurements; the result files of steps 6 to 8 record the real
tokens per second. The data step (downloading and filtering the shards) and torch.compile's
start-up are not in these numbers.
"""

from __future__ import annotations

from . import scaling, step8

GPUS = list(scaling.GPUS)


def row(label: str, run: scaling.RunPlan) -> dict:
    return {
        "label": label,
        "run": run,
        "hours": {g: scaling.gpu_hours(run, g) for g in GPUS},
    }


def main() -> None:
    sweep = [
        row("step 6 sweep", scaling.plan_run(s, m))
        for s in scaling.ladder()
        if s.name in scaling.sweep_sizes()
        for m in scaling.LR_MULTIPLIERS
        if m != 1.0
    ]
    ladder = [row("step 6", scaling.plan_run(s)) for s in scaling.ladder()]
    big = [row("step 7", scaling.plan_run(scaling.bigger()))]
    mixes = [row("step 8", step8.the_plan(step8.DEFAULT_TOKENS)) for _ in step8.SHARES]

    print(
        f"vocabulary {scaling.VOCAB}, context {scaling.BLOCK}, "
        f"{scaling.TOKENS_PER_PARAM} tokens per parameter\n"
    )
    head = f"{'':13} {'run':>8} {'layers':>6} {'width':>5} {'params':>12} {'tokens':>15} "
    head += f"{'batch':>5} {'steps':>6} {'peak lr':>8} {'C = 6ND':>9} " + " ".join(
        f"{g:>10}" for g in GPUS
    )
    print(head)
    for r in sweep + ladder + big + mixes:
        p = r["run"]
        print(
            f"{r['label']:13} {p.name:>8} {p.size.n_layer:>6} {p.size.n_embd:>5} {p.params:>12,} "
            f"{p.tokens:>15,} {p.batch_seqs:>5} {p.steps:>6} {p.peak_lr:>8.2e} "
            f"{p.compute:>9.2e} " + " ".join(f"{r['hours'][g]:>9.2f}h" for g in GPUS)
        )
    print()
    for label, rows in [("step 6", sweep + ladder), ("step 7", big), ("step 8 training", mixes)]:
        hours = {g: sum(r["hours"][g] for r in rows) for g in GPUS}
        print(
            f"{label:16} "
            + "  ".join(
                f"{g}: {h:.2f} h (${h * scaling.GPUS[g]['usd_per_hour']:.2f})"
                for g, h in hours.items()
            )
        )
    print(
        f"\nstep 6 and 7 together need {max(r['run'].tokens for r in ladder + big):,} tokens of "
        "filtered text (every model trains on the start of the same file)."
    )
    for tokens in (step8.DEFAULT_TOKENS, 100_000_000):
        print(
            f"step 8 rewriting of {tokens:,} tokens: "
            + "  ".join(
                f"{g}: {tokens / scaling.ASSUMED_REWRITE_TOKENS_PER_S[g] / 3600:.2f} h"
                for g in GPUS
            )
        )
    print(
        "\nAssumed share of peak (MFU): "
        + ", ".join(f"{g} {scaling.GPUS[g]['assumed_mfu']:.0%}" for g in GPUS)
        + "; assumed vLLM output tokens/s: "
        + ", ".join(f"{g} {v:,}" for g, v in scaling.ASSUMED_REWRITE_TOKENS_PER_S.items())
        + ". These are guesses until a run measures them."
    )


if __name__ == "__main__":
    main()
