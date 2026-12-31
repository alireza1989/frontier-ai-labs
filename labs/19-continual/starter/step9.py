# Same as solution/step9.py: nothing to write in this file.
"""Step 9: repair the most damaged SFT checkpoint by distilling from the untouched model.

Run with ./run.sh step9 after step 6, on a machine with an NVIDIA GPU, or ./run.sh step9
--smoke. Writes step9_repair.json.

The damaged checkpoint is the sft-full checkpoint of step 6 with the lowest IFEval score (the
largest rise in TriviaQA answer loss breaks a tie, and in --smoke runs, which have no IFEval,
decides). --checkpoint sft-full:570 picks one by hand.

The repair is on-policy distillation: the student is the damaged checkpoint, the teacher is the
untouched Qwen3-0.6B, and both see the same general prompt with no context. The student
samples a reply and minimises the per-token reverse KL to the teacher, the same loss as step 6
(distill.sd_loss) with a different teacher and different prompts. The prompts are 1,000
instructions from databricks-dolly-15k (CC BY-SA 3.0) that need no context; none is a suite
prompt.

Instruction following (IFEval), refusals, TriviaQA and the new facts (the 200 held-out handbook
questions) are measured before the repair and at every repair checkpoint.
"""

from __future__ import annotations

import argparse
import json
import random

from flab import write_result

from . import distill, tier1, trainer
from .modelio import chat_prompt

DOLLY = "databricks/databricks-dolly-15k"
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing", "classification"}
N_PROMPTS, LR, EPOCHS, BATCH, REPLY_TOKENS = 1000, 1e-5, 2, 16, 128
SMOKE_PROMPTS = [
    "Give me three ideas for a team lunch.",
    "Explain what a rainbow is in two sentences.",
    "Is a tomato a fruit or a vegetable?",
    "Write a short poem about the sea.",
    "List four common pets.",
    "What should I pack for a day hike?",
    "Describe a good morning routine.",
    "Name three planets.",
]


def general_prompts(ctx, items: dict) -> list[str]:
    """Context-free instructions from Dolly, fixed by a seed, with suite prompts left out."""
    if ctx.smoke:
        return SMOKE_PROMPTS
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DOLLY, "databricks-dolly-15k.jsonl", repo_type="dataset", revision=DOLLY_REVISION
    )
    rows = [json.loads(line) for line in open(path)]
    exclude = {i["prompt"] for i in items["ifeval"]} | set(items["refusal"])
    pool = sorted(
        {
            r["instruction"].strip()
            for r in rows
            if r["category"] in CATEGORIES
            and not r["context"].strip()
            and 10 < len(r["instruction"]) < 400
        }
        - exclude
    )
    return random.Random(0).sample(pool, N_PROMPTS)


def most_damaged(points: list[dict], run: str = "sft-full") -> dict:
    """The checkpoint of `run` with the lowest IFEval change, then the largest trivia loss rise."""
    pts = [p for p in points if p["run"] == run]
    if not pts:
        raise SystemExit(f"step 6 has no checkpoints of {run}")
    return min(pts, key=lambda p: (p.get("ifeval_pp", 0.0), -p.get("trivia_loss_increase", 0.0)))


def summary(ev: dict, base: dict) -> dict:
    return {
        "held_out_facts": ev["handbook"]["held_out"],
        "training_questions": ev["handbook"]["training_questions"],
        "kl_forward": ev["kl"]["forward"],
        "kl_reverse": ev["kl"]["reverse"],
        "suite": ev["suite"],
    } | tier1.forgetting(ev["suite"], base["suite"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", help="<run>:<step> from step 6, e.g. sft-full:570")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=None, help=f"default {BATCH}")
    parser.add_argument("--smoke", action="store_true", help="tiny random model on the CPU")
    args = parser.parse_args(argv)
    ctx = tier1.context(args.smoke, __package__)
    s6 = tier1.load_result(ctx, "step6_selfdistill.json")
    if s6 is None:
        raise SystemExit(f"Needs step 6's result in {ctx.out}. Run step 6 first.")
    if args.checkpoint:
        run, step = args.checkpoint.split(":")
        pick = next(p for p in s6["points"] if p["run"] == run and p["step"] == int(step))
    else:
        pick = most_damaged(s6["points"])
    start = trainer.checkpoint(ctx.work / "step6" / pick["run"], pick["step"])
    print(f"repairing {pick['run']} step {pick['step']} ({start})")
    which = ["handbook", "suite", "kl"]
    base = tier1.evaluate_base(ctx, which)
    before = summary(tier1.evaluate(ctx, start, which), base)

    items = tier1.suite_items(ctx)
    prompts = general_prompts(ctx, items)
    examples = [
        distill.Example(chat_prompt(ctx.tokenizer, p), chat_prompt(ctx.tokenizer, p), "", "dolly")
        for p in prompts
    ]
    batch = args.batch or (4 if ctx.smoke else BATCH)
    steps_per_epoch = -(-len(examples) // batch)
    steps = args.epochs * steps_per_epoch
    save_at = sorted({max(1, steps_per_epoch // 2), steps_per_epoch, steps})
    spec = trainer.RunSpec(
        name="repair",
        loss="sd",
        params="full",
        lr=args.lr,
        steps=steps,
        save_at=save_at,
        batch=batch,
        max_tokens=ctx.size["sd_tokens"] if ctx.smoke else REPLY_TOKENS,
        teacher="base",
    )
    run_dir = ctx.work / "step9" / f"{pick['run']}-step{pick['step']}"
    print(f"== repair: {steps} steps of {batch}, teacher: the untouched model")
    done = trainer.train_run(
        spec, start, examples, ctx.tokenizer, run_dir, ctx.dev, teacher=ctx.base
    )
    points = []
    for s in trainer.saved_steps(run_dir):
        p = {"step": s} | summary(tier1.evaluate(ctx, trainer.checkpoint(run_dir, s), which), base)
        points.append(p)
        print(
            f"   step {s}: held-out facts {p['held_out_facts']:.1%} (before "
            f"{before['held_out_facts']:.1%}), IFEval {p.get('ifeval_pp', float('nan')):+.0f} pp "
            f"(before {before.get('ifeval_pp', float('nan')):+.0f}), refusals "
            f"{p.get('refusal_pp', float('nan')):+.0f} pp, KL {p['kl_forward']:.3f}",
            flush=True,
        )
    result = {
        "model": tier1.torchio.MODEL,
        "model_revision": tier1.torchio.MODEL_REVISION,
        "smoke": ctx.smoke,
        "damaged": {"run": pick["run"], "step": pick["step"]},
        "prompts": {
            "source": DOLLY if not ctx.smoke else "SMOKE_PROMPTS",
            "revision": DOLLY_REVISION if not ctx.smoke else None,
            "n": len(prompts),
            "first_5": prompts[:5],
        },
        "spec": done["spec"],
        "training_log": done["log"],
        "training_seconds": done["training_seconds"],
        "collapse": done.get("collapse"),
        "untouched": base,
        "before": before,
        "points": points,
    }
    print(f"wrote {write_result(ctx.out / 'step9_repair.json', result)}")


if __name__ == "__main__":
    main()
