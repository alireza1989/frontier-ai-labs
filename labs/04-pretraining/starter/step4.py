# Same as solution/step4.py: nothing to write in this file.
"""Step 4: train two twins, one on filtered text and one on unfiltered text.

Run with ./run.sh step4 (both twins, one after the other; each takes about 45 minutes).
Writes step4_filtered.json, step4_unfiltered.json and step4_twins.json to results/.

The twins are the same 17.1M-parameter GPT (6 layers, 384 wide, 6 heads, 512 tokens of
context), the same tokenizer, the same seed, the same learning-rate schedule and the same
number of tokens. Only the text differs:
  filtered:   the top 20% of step 3's scored FineWeb pages (after step 2's pipeline),
  unfiltered: raw Common Crawl WET text, with nothing removed.
Both are judged on 3,000 held-out FineWeb-Edu pages (from a different crawl) and on
HellaSwag; each is also judged on a few hundred held-out pages of both corpora.

This is smaller than the brief (20 to 30M parameters, 300M tokens): two runs of that size
would take 3 to 6 hours on this Mac, and I wanted both under two hours together.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from tokenizers import Tokenizer

from flab import plot, results_dir, write_result

from . import data, hellaswag, twins
from .gpt import GPT, GPTConfig, init_weights, loss_fn

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
WORK = data.DATA / ("twins_small" if SMALL else "twins")

N_TOKENS = 150_000 if SMALL else 48_000_000  # what each twin trains on, in one pass
FILE_TOKENS = (
    300_000 if SMALL else 64_000_000
)  # what the token files hold, so one file serves any smaller run
BLOCK, BATCH = 512, 8
PEAK_LR, WARMUP = 1e-3, 300
EVAL_EVERY = 25 if SMALL else 625  # steps; 625 steps is 2.56M tokens, so 25 evaluations
EVAL_TOKENS = 65_536 if SMALL else 262_144  # of the FineWeb-Edu sample, at each evaluation
FINAL_TOKENS = 65_536 if SMALL else 1_000_000
HELLASWAG_EXAMPLES = 100 if SMALL else None  # None: all 10,042
HELD_OUT_DOCS = 30 if SMALL else 300
SEED = 0
ARMS = data.ARMS


def corpus_docs(arm: str):
    return data.corpus_docs(arm, SMALL)


def prepare() -> Tokenizer:
    """The tokenizer and the token files, built once."""
    tok_path = WORK / "tokenizer.json"
    if not tok_path.exists():
        t0 = time.perf_counter()
        sample = []
        for arm in (
            ARMS
        ):  # the same number of documents from each corpus, so neither shapes the vocabulary more
            for i, d in enumerate(corpus_docs(arm)):
                if i % 10 == 0:
                    sample.append(d["text"])
                if len(sample) >= (2000 if SMALL else 30_000) * (1 + ARMS.index(arm)):
                    break
        twins.train_tokenizer(iter(sample), tok_path)
        print(
            f"tokenizer trained on {len(sample):,} pages in {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    tok = Tokenizer.from_file(str(tok_path))
    for arm in ARMS:
        out = WORK / f"{arm}_train.bin"
        info_path = WORK / f"{arm}_data.json"
        if out.exists() and info_path.exists():
            continue
        chars = sum(len(d["text"]) for d in corpus_docs(arm))
        keep = min(1.0, 1.4 * (FILE_TOKENS + 400 * HELD_OUT_DOCS) / (chars / 4.0))
        t0 = time.perf_counter()
        info = twins.build_token_file(
            tok, corpus_docs(arm), keep, N_TOKENS, HELD_OUT_DOCS, SEED, out
        )
        info |= {
            "characters_in_corpus": chars,
            "keep_share": round(keep, 4),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        info_path.write_text(json.dumps(info))
        print(arm, info, flush=True)
    edu = WORK / "edu_eval.bin"
    if not edu.exists():
        texts = [
            r["text"]
            for r in data.parquet_rows(data.DATA / "eval" / "fineweb_edu_eval.parquet", ["text"])
        ]
        np.concatenate(twins.encode_docs(tok, texts)).tofile(edu)
    return tok


def load_tokens(name: str, limit: int | None = None) -> np.ndarray:
    return np.fromfile(WORK / name, dtype=np.uint16, count=-1 if limit is None else limit)


def make_trainer():
    """A freshly initialised model (same seed every time), its optimiser, and one compiled
    training step: forward, backward, gradient clipping at 1.0, AdamW update."""
    model = GPT(GPTConfig(block_size=BLOCK))
    init_weights(model, SEED)
    opt = optim.AdamW(learning_rate=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.1)
    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step_fn(x, y):
        loss, grads = vg(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return loss

    return model, opt, step_fn


def lr_check() -> dict:
    """Train the model for a short while at three peak learning rates and compare the loss on
    the FineWeb-Edu sample. Run on the unfiltered corpus: if tuning favours either twin, it
    favours the one that is not expected to win."""
    train, edu = load_tokens("unfiltered_train.bin", N_TOKENS), load_tokens("edu_eval.bin")
    order = twins.block_order(len(train), BLOCK, SEED)
    steps = 60 if SMALL else 800
    out = {"steps": steps, "tokens": steps * BATCH * BLOCK, "corpus": "unfiltered", "runs": []}
    for lr in [3e-4, 1e-3, 3e-3]:
        model, opt, step_fn = make_trainer()
        t0 = time.perf_counter()
        for s in range(steps):
            opt.learning_rate = twins.lr_at(s, steps, lr, steps // 8)
            x, y = twins.batch_at(train, order, s, BATCH, BLOCK)
            loss = step_fn(x, y)
            mx.eval(loss)
        run = {
            "peak_learning_rate": lr,
            "last_train_loss": round(float(loss.item()), 4),
            "edu_loss": round(twins.eval_loss(model, edu, BLOCK, FINAL_TOKENS), 4),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        out["runs"].append(run)
        print(run, flush=True)
    return out


def train_arm(arm: str, tok: Tokenizer) -> dict:
    train = load_tokens(f"{arm}_train.bin", N_TOKENS)
    edu = load_tokens("edu_eval.bin")
    order = twins.block_order(len(train), BLOCK, SEED)
    total = min(N_TOKENS // (BATCH * BLOCK), len(order) // BATCH)
    model, opt, step_fn = make_trainer()

    ckpt = WORK / f"{arm}_ckpt.npz"
    step, history = 0, []
    if ckpt.exists():
        step, history = twins.load_checkpoint(ckpt, model, opt)
        print(f"{arm}: resumed at step {step}", flush=True)
    else:
        history.append(
            {
                "step": 0,
                "tokens": 0,
                "edu_loss": twins.eval_loss(model, edu, BLOCK, EVAL_TOKENS),
                "train_loss": None,
            }
        )
        print(
            f"{arm}: untrained loss {history[0]['edu_loss']:.3f} "
            f"(ln of the vocabulary is {np.log(twins.VOCAB):.3f})",
            flush=True,
        )
    t_start, losses = time.perf_counter(), []
    tokens_per_step = BATCH * BLOCK
    for s in range(step, total):
        opt.learning_rate = twins.lr_at(s, total, PEAK_LR, WARMUP)
        x, y = twins.batch_at(train, order, s, BATCH, BLOCK)
        losses.append(step_fn(x, y))
        if (s + 1) % 25 == 0:
            mx.eval(losses)
            if not np.isfinite(float(losses[-1].item())):
                raise SystemExit(f"{arm}: loss is not finite at step {s + 1}")
        if (s + 1) % EVAL_EVERY == 0 or s + 1 == total:
            mx.eval(losses)
            tr = float(np.mean([float(v.item()) for v in losses[-100:]]))
            losses = losses[-100:]
            rec = {
                "step": s + 1,
                "tokens": (s + 1) * tokens_per_step,
                "edu_loss": twins.eval_loss(model, edu, BLOCK, EVAL_TOKENS),
                "train_loss": tr,
            }
            history.append(rec)
            elapsed = time.perf_counter() - t_start
            print(
                f"{arm} step {s + 1}/{total}  train {tr:.3f}  edu {rec['edu_loss']:.3f}  "
                f"lr {opt.learning_rate.item():.2e}  "
                f"{(s + 1 - step) * tokens_per_step / elapsed:,.0f} tok/s  "
                f"peak {mx.get_peak_memory() / 1e9:.1f} GB",
                flush=True,
            )
            twins.save_checkpoint(ckpt, model, opt, s + 1, history)
    train_seconds = time.perf_counter() - t_start

    finals = {"edu_loss": twins.eval_loss(model, edu, BLOCK, FINAL_TOKENS)}
    for other in ARMS:
        held = load_tokens(f"{other}_heldout.bin")
        finals[f"heldout_{other}_loss"] = twins.eval_loss(model, held, BLOCK, FINAL_TOKENS)
    t0 = time.perf_counter()
    examples = hellaswag.load(data.DATA / "hellaswag" / data.HELLASWAG_FILE, HELLASWAG_EXAMPLES)
    finals["hellaswag"] = hellaswag.evaluate(model, tok, examples)
    finals["hellaswag"]["seconds"] = round(time.perf_counter() - t0, 1)
    print(arm, finals, flush=True)
    return {
        "arm": arm,
        "model": {
            "parameters": model.n_params(),
            "layers": 6,
            "width": 384,
            "heads": 6,
            "context": BLOCK,
            "vocabulary": twins.VOCAB,
        },
        "training": {
            "tokens": total * tokens_per_step,
            "steps": total,
            "batch_sequences": BATCH,
            "peak_learning_rate": PEAK_LR,
            "warmup_steps": WARMUP,
            "seed": SEED,
            "seconds_this_session": round(train_seconds, 1),
            "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        },
        "data": json.loads((WORK / f"{arm}_data.json").read_text()),
        "curve": history,
        "final": finals,
    }


def compare(results: dict[str, dict]) -> dict:
    """The gap between the twins and what it is worth in training tokens."""
    f, u = results["filtered"], results["unfiltered"]
    tokens = [h["tokens"] for h in f["curve"]]
    f_losses = [h["edu_loss"] for h in f["curve"]]
    u_final = u["curve"][-1]["edu_loss"]
    reach = twins.tokens_to_reach(tokens, f_losses, u_final)
    out = {
        "edu_loss_filtered": f["final"]["edu_loss"],
        "edu_loss_unfiltered": u["final"]["edu_loss"],
        "edu_loss_gap": round(u["final"]["edu_loss"] - f["final"]["edu_loss"], 4),
        "tokens_each_twin_trained_on": f["training"]["tokens"],
        "filtered_twin_tokens_to_match_the_unfiltered_final_loss": reach,
        "hellaswag_acc_norm": {
            "filtered": f["final"]["hellaswag"]["acc_norm"],
            "unfiltered": u["final"]["hellaswag"]["acc_norm"],
        },
    }
    if reach:
        out["tokens_saved_by_filtering"] = f["training"]["tokens"] - reach
        out["note"] = (
            "The filtered twin's loss, read mid-run, is higher than a run that had finished its "
            "schedule at that point would have had, so this undercounts what filtering is worth. "
            "No extrapolation past the tokens trained is made."
        )
    return out


def draw(results: dict[str, dict], path: Path) -> None:
    """Left: loss on the held-out FineWeb-Edu pages while each twin trains. Right: the final
    losses of both twins on three held-out sets."""
    plot.use_style()
    fig, (left, right) = plot.plt.subplots(1, 2, figsize=(10, 3.8))
    for arm, color in zip(ARMS, plot.COLORS, strict=False):
        curve = [h for h in results[arm]["curve"] if h["step"] > 0]
        left.plot(
            [h["tokens"] / 1e6 for h in curve],
            [h["edu_loss"] for h in curve],
            label=arm,
            color=color,
        )
    unfiltered_final = results["unfiltered"]["curve"][-1]["edu_loss"]
    left.axhline(unfiltered_final, color="grey", linestyle=":", linewidth=1)
    left.set_xlabel("training tokens (millions)")
    left.set_ylabel("loss on held-out FineWeb-Edu pages (nats per token)")
    left.legend()
    sets = [
        ("edu_loss", "FineWeb-Edu pages"),
        ("heldout_filtered_loss", "filtered corpus"),
        ("heldout_unfiltered_loss", "raw WET text"),
    ]
    width = 0.38
    for k, (arm, color) in enumerate(zip(ARMS, plot.COLORS, strict=False)):
        right.bar(
            [i + (k - 0.5) * width for i in range(3)],
            [results[arm]["final"][key] for key, _ in sets],
            width,
            label=arm,
            color=color,
        )
    right.set_xticks(range(3), [name for _, name in sets])
    right.set_ylabel("final loss (nats per token)")
    right.set_ylim(0, 8)
    right.legend(loc="upper left", ncol=2)
    plot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=[*ARMS, "both"], default="both")
    ap.add_argument(
        "--lr-check", action="store_true", help="a short run at three learning rates, then stop"
    )
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(1 << 30)  # keep MLX's buffer cache small; the Mac has little free memory
    tok = prepare()
    if args.lr_check:
        print(write_result(OUT / "step4_lr_check.json", lr_check()))
        return
    arms = ARMS if args.arm == "both" else [args.arm]
    results = {}
    for arm in arms:
        done = WORK / f"{arm}_result.json"
        if done.exists():
            results[arm] = json.loads(done.read_text())
            continue
        results[arm] = train_arm(arm, tok)
        done.write_text(json.dumps(results[arm]))
        print(write_result(OUT / f"step4_{arm}.json", results[arm]))
    if set(results) == set(ARMS):
        print(write_result(OUT / "step4_twins.json", compare(results)))
        draw(results, OUT / "step4_twins.png")


if __name__ == "__main__":
    main()
