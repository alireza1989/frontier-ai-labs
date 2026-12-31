# Same as solution/step8.py: nothing to write in this file.
"""Step 8: try rewriting.

Run with ./run.sh step8 on a machine with an NVIDIA GPU, after step 6 has built the corpus. It
runs in two processes, so vLLM has let go of the GPU before training starts:
  --phase rewrite  (the Tier 1 environment with its `rewrite` group: vLLM)
      Cut the filtered training pages into chunks of up to 350 words and rewrite them in order
      with Qwen2.5-1.5B-Instruct, as FAQs and tutorials, until the rewrites hold enough tokens.
      Also rewrite the chunks of 300 validation pages, as a held-out set of rewritten text.
  --phase train
      Train three copies of model A on the same number of tokens with 0%, 30% and 100% of them
      rewritten, with the learning rate, batch and warm-up of step 6's model A, and score each
      on the held-out filtered pages (step 6's validation set), the FineWeb-Edu pages and the
      held-out rewrites. The 0% run is first checked against step 6's model A at the same
      number of tokens; if it is clearly worse, step 8 stops (--no-check goes on).
On a fresh machine it builds only shard 0 of the corpus; it needs step 6's result files (the
learning-rate multiplier and model A's curve), not its trained models.
Writes step8_rewrite.json, step8_runs/<mix>.json, step8_mixes.json and step8_mixes.png.

The brief rewrites 100 M tokens. The default here is 40 M (--tokens). Both runs of 31 December
2026 generated about 11,700 to 11,900 output tokens a second on an A100 40GB, so 100 M would
take about 2.4 hours. Each model trains on that many tokens, in one pass, so the 100% mix
sees no text twice. That is about 4 tokens per parameter for model A, under Chinchilla's 20,
the same for all three mixes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time

import numpy as np

from flab import plot, results_dir, write_result

from . import corpus, rewrite, scaling, step6, trainer

OUT = results_dir(__package__)
WORK = corpus.WORK / "rewrite"
SHARES = (0.0, 0.3, 1.0)
DEFAULT_TOKENS = 300_000 if scaling.SMALL else 40_000_000
HELD_OUT_PAGES = 30 if scaling.SMALL else 300
SOURCE_FACTOR = 3  # chunks with this many times the training tokens of original text are cut
# The 0% run must end within this much of step 6's model A at the same number of tokens, on the
# same validation tokens, or step 8 stops before the other two runs.
CHECK_MARGIN = 0.15


def lr_multiplier() -> float:
    """The learning-rate multiplier step 6 chose (2 in the committed run)."""
    s6 = OUT / "step6_scaling.json"
    if s6.exists():
        return json.loads(s6.read_text())["result"]["lr_multiplier"]
    if scaling.SMALL:
        return 1.0
    raise SystemExit(f"{s6} is missing; step 8 takes its learning rate from step 6's result")


def the_plan(tokens: int) -> scaling.RunPlan:
    """Model A at `tokens` tokens, trained the way it trained well in step 6.

    The peak learning rate, the batch and the warm-up (in steps) are those of step 6's run of
    model A, which got there from the DeepSeek rule times step 6's multiplier at A's step 6
    compute. The first run of step 8 instead put its own, smaller compute into the rule, which
    gave a higher peak (7.6e-3 against 6.2e-3), and kept step 6's 5% warm-up share, which at
    610 steps is 30 steps against step 6's 138; it trained badly. A shorter run reaches the same
    peak, so the same warm-up length is the safe choice; it is capped at a quarter of the run.
    """
    size, mult = scaling.ladder()[0], lr_multiplier()
    ref = scaling.plan_run(size, mult)  # step 6's run of model A
    steps = max(1, round(tokens / (ref.batch_seqs * scaling.BLOCK)))
    return scaling.RunPlan(
        name="A_mix",
        size=size,
        params=ref.params,
        batch_seqs=ref.batch_seqs,
        steps=steps,
        tokens=steps * ref.batch_seqs * scaling.BLOCK,
        peak_lr=ref.peak_lr,
        warmup=max(1, min(ref.warmup, steps // 4)),
        lr_multiplier=mult,
    )


def check_against_step6(result: dict) -> dict:
    """Compare a finished run's validation loss with step 6's model A at the same number of
    tokens (read off A's curve, both on the first step6.EVAL_TOKENS of val.bin). A's loss there
    is mid-schedule, at a high learning rate, so a run that has finished its schedule should be
    at or below it; CHECK_MARGIN allows for the chunks being shorter than whole pages."""
    ref_run = scaling.plan_run(scaling.ladder()[0], result["training"]["learning_rate_multiplier"])
    path = OUT / "step6_runs" / f"{ref_run.name}.json"
    if not path.exists():
        return {"done": False, "reason": f"{path} is missing"}
    curve = json.loads(path.read_text())["result"]["curve"]
    tokens = result["training"]["tokens"]
    ref = float(np.interp(tokens, [h["tokens"] for h in curve], [h["val_loss"] for h in curve]))
    ours = result["curve"][-1]["val_loss"]
    return {
        "done": True,
        "step6_run": ref_run.name,
        "tokens": tokens,
        "step6_val_loss_at_these_tokens": ref,
        "this_run_val_loss": ours,
        "margin": CHECK_MARGIN,
        "passed": ours <= ref + CHECK_MARGIN,
    }


def source_chunks(tok, tokens: int) -> tuple[list[str], list[str]]:
    """Training chunks, in order, until they hold SOURCE_FACTOR x `tokens` tokens of original
    text, and the chunks of the first HELD_OUT_PAGES validation pages."""
    held = [c for p in corpus.shuffled_pages(0)[:HELD_OUT_PAGES] for c in rewrite.chunks(p)]
    train, n = [], 0
    for p in corpus.train_pages():
        cs = rewrite.chunks(p)
        train += cs
        n += sum(len(a) for a in corpus.encode(tok, cs))
        if n >= SOURCE_FACTOR * tokens:
            break
    return train, held


def rewritten_tokens(tok, path) -> int:
    if not path.exists():
        return 0
    texts = list(rewrite.read_rewrites(path).values())
    return int(sum(len(a) for a in corpus.encode(tok, texts)))


def phase_rewrite(args, tok, plan) -> None:
    train, held = source_chunks(tok, plan.tokens)
    need = plan.tokens + 1
    sessions = []
    rewrite_path = WORK / "train_rewrites.jsonl"
    # Rewrite chunks in order until the rewrites hold `need` tokens. A rewrite's length is not
    # known in advance (in the first run they came out longer than their chunks, and a quarter
    # of the rewrites went unused), so the first round rewrites half of what an equal length
    # would need, and later rounds use the measured tokens per rewrite, plus 3%, and at least 2%
    # of the chunks done so far (each round starts the model again, which takes a minute or two).
    done = len(rewrite.read_rewrites(rewrite_path)) if rewrite_path.exists() else 0
    have, n = rewritten_tokens(tok, rewrite_path), done
    per_chunk = have / done if done else (SOURCE_FACTOR * plan.tokens) / len(train)
    first_round = done == 0
    while have < need:
        more = int((0.5 if first_round else 1.03) * (need - have) / per_chunk) + 1
        n = min(len(train), n + (more if first_round else max(more, 10, done // 50)))
        sessions.append(rewrite.generate(train[:n], rewrite_path, args.backend))
        have = rewritten_tokens(tok, rewrite_path)
        done = len(rewrite.read_rewrites(rewrite_path))
        per_chunk = max(have / max(done, 1), 1.0)
        first_round = False
        print(f"rewritten tokens {have:,} of {need:,} ({done:,} chunks)", flush=True)
        if n == len(train) and have < need:
            raise SystemExit("not enough source chunks; raise SOURCE_FACTOR")
    sessions.append(rewrite.generate(held, WORK / "held_out_rewrites.jsonl", args.backend))
    log = WORK / "sessions.json"
    old = json.loads(log.read_text()) if log.exists() else []
    log.write_text(json.dumps(old + sessions))


def rewrite_summary(train: list[str]) -> dict:
    """Totals over every rewrite on disk (all sessions), and three examples to read."""
    rows = [json.loads(line) for line in (WORK / "train_rewrites.jsonl").read_text().splitlines()]
    sessions = json.loads((WORK / "sessions.json").read_text())
    seconds = sum(s["seconds"] for s in sessions)
    out_tokens = sum(r["output_tokens"] for r in rows)
    return {
        "model": rewrite.MODEL,
        "revision": rewrite.REVISION,
        "backend": "fake (FLAB_SMALL=1 stand-in)" if scaling.SMALL else "vllm",
        "prompts": rewrite.PROMPTS,
        "sampling": {
            "temperature": rewrite.TEMPERATURE,
            "top_p": rewrite.TOP_P,
            "max_new_tokens": rewrite.MAX_NEW_TOKENS,
        },
        "chunks_rewritten": len(rows),
        "by_style": {s: sum(r["style"] == s for r in rows) for s in rewrite.PROMPTS},
        "truncated_at_max_tokens": sum(r["finish_reason"] == "length" for r in rows),
        "model_input_tokens": sum(r["input_tokens"] for r in rows),
        "model_output_tokens": out_tokens,
        "generation_seconds_all_sessions": round(seconds, 1),
        "output_tokens_per_second": round(out_tokens / seconds) if seconds else None,
        "examples": [
            {
                "style": rows[i]["style"],
                "original": train[rows[i]["i"]][:600],
                "rewrite": rows[i]["text"][:600],
            }
            for i in (0, 1, 2)
            if i < len(rows)
        ],
    }


def phase_train(args, tok, plan) -> None:
    train, held = source_chunks(tok, plan.tokens)
    rew = rewrite.read_rewrites(WORK / "train_rewrites.jsonl")
    n = len(rew)
    if set(rew) != set(range(n)):
        raise SystemExit("the rewrites are not the first chunks in order; rerun --phase rewrite")
    original = corpus.encode(tok, train)
    rewritten = corpus.encode(tok, [rew[i] for i in range(n)])
    held_rew = rewrite.read_rewrites(WORK / "held_out_rewrites.jsonl")
    held_tokens = np.concatenate(corpus.encode(tok, [held_rew[i] for i in sorted(held_rew)]))
    evals = corpus.eval_sets() | {"held_out_rewritten": held_tokens}
    print(write_result(OUT / "step8_rewrite.json", rewrite_summary(train)))

    rows, check = [], None
    for share in SHARES:
        m = rewrite.mix(original, rewritten, share, plan.tokens + 1)
        name = f"rewritten_{round(100 * share)}"
        path = OUT / "step8_runs" / f"{name}.json"
        if args.redo:
            path.unlink(missing_ok=True)
            (corpus.WORK / "checkpoints" / f"{name}.pt").unlink(missing_ok=True)
        if path.exists():
            r = json.loads(path.read_text())["result"]
        else:
            run = dataclasses.replace(plan, name=name)
            r = trainer.train(
                run,
                m["tokens"],
                corpus.load("val.bin"),
                corpus.WORK / "checkpoints" / f"{name}.pt",
                args.device,
                step6.EVAL_TOKENS,
                final_evals=evals,
                compile_model=False if args.no_compile else None,
            )
            r["mix"] = {k: v for k, v in m.items() if k != "tokens"}
            write_result(path, r)
        rows.append({"share_rewritten": share, **r["mix"], **r["final"]})
        if share == 0.0:
            check = check_against_step6(r)
            print(f"check against step 6: {check}", flush=True)
            if check["done"] and not check["passed"] and not args.no_check:
                raise SystemExit(
                    "the 0% run ended clearly worse than step 6's model A at the same tokens; "
                    "the training settings are suspect, so the mixes would not mean much. "
                    "Look at its curve in step8_runs/, or pass --no-check to go on anyway."
                )
    totals = {len(rewrite.mix(original, rewritten, s, plan.tokens + 1)["tokens"]) for s in SHARES}
    result = {
        "model": plan.size.name,
        "parameters": plan.params,
        "training_tokens": plan.tokens,
        "equal_tokens_in_every_mix": len(totals) == 1,
        "peak_learning_rate": plan.peak_lr,
        "warmup_steps": plan.warmup,
        "steps": plan.steps,
        "check_against_step6": check,
        "mixes": rows,
    }
    print(json.dumps(result, indent=1))
    print(write_result(OUT / "step8_mixes.json", result))
    draw(rows, OUT / "step8_mixes.png")


def draw(rows: list[dict], path) -> None:
    plot.use_style()
    sets = [
        ("val_loss", "held-out filtered pages"),
        ("fineweb_edu_loss", "FineWeb-Edu pages"),
        ("held_out_rewritten_loss", "held-out rewrites"),
    ]
    fig, ax = plot.plt.subplots(figsize=(7, 3.8))
    width = 0.8 / len(rows)
    for k, (row, color) in enumerate(zip(rows, plot.COLORS, strict=False)):
        ax.bar(
            [i + (k - (len(rows) - 1) / 2) * width for i in range(len(sets))],
            [row[key] for key, _ in sets],
            width,
            color=color,
            label=f"{round(100 * row['share_rewritten'])}% rewritten",
        )
    ax.set_xticks(range(len(sets)), [name for _, name in sets])
    ax.set_ylabel("final loss (nats per token)")
    ax.legend()
    plot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=["rewrite", "train", "both"], default="both")
    ap.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="training tokens per mix")
    ap.add_argument(
        "--backend", choices=["vllm", "fake"], default="fake" if scaling.SMALL else "vllm"
    )
    ap.add_argument("--device", default=trainer.default_device())
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument(
        "--no-check", action="store_true", help="train all three mixes even if the check fails"
    )
    ap.add_argument(
        "--corpus-tokens",
        type=int,
        default=None,
        help="filtered tokens to make sure the corpus has (default: 3 times --tokens, which "
        "one shard covers, so a fresh machine builds only shard 0)",
    )
    args = ap.parse_args()
    if args.backend == "fake" and not scaling.SMALL:
        raise SystemExit("the fake rewriter is only for FLAB_SMALL=1 smoke runs")
    t0 = time.perf_counter()
    plan = the_plan(args.tokens)
    # Only the corpus step 8 needs: on a fresh machine, shard 0 holds about 214 M tokens, more
    # than 3 x 40 M, so prepare() stops after it. Step 6's trained models are not needed.
    m = corpus.prepare(args.corpus_tokens or SOURCE_FACTOR * plan.tokens + 1)
    print(f"corpus: {len(m['shards'])} shard(s), {m['train_tokens']:,} tokens", flush=True)
    tok = corpus.tokenizer()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.phase in ("rewrite", "both"):
        phase_rewrite(args, tok, plan)
    if args.phase in ("train", "both"):
        phase_train(args, tok, plan)
    print(f"step 8 {args.phase}: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
