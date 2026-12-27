# Same as solution/step2.py: nothing to write in this file.
"""Step 2: turn the step dial. Sample 127 tokens from the diffusion twin with 8, 16, 32, 64 and
128 steps, and from the AR twin, and score the text.

Run with ./run.sh step2 (about 15 minutes; it downloads GPT-2 small, 550 MB). Writes
step2_step_dial.json and .png.

Quality is the perplexity of the text under GPT-2 small, a model that is not one of the twins
(the brief also allows an LLM judge, which costs money; I have not run one). Perplexity can be
gamed by repetition, so each row also has the entropy of the tokens within a sample and the
share of distinct trigrams, and there is a row for real held-out text, scored the same way.
Time is the wall-clock seconds to generate 64 sequences of 128 tokens in one batch, on the
device the twins run on, and separately the part of it spent inside the model's forward passes
(the rest is sampling on the CPU in float64, which costs the diffusion twin more because it
samples many positions per step). The AR twin decodes with a key/value cache; the diffusion twin
recomputes everything at every step (MDLM's paper skips steps in which no token changed,
and I do not).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, sync, write_result

from . import data, sampling, scoring
from .shared import SEED, SMALL, held_out_windows, load_twins
from .train import default_device

OUT = results_dir(__package__)
STEP_COUNTS = (4, 8) if SMALL else (8, 16, 32, 64, 128)
N_SAMPLES = 16 if SMALL else 256
BATCH = 8 if SMALL else 64


def generate(kind, model, steps, device, seed):
    """N_SAMPLES sequences, BATCH at a time. Returns the token ids (N, 128) and the seconds
    spent generating the batches (the first batch is a warm-up that is not counted)."""
    gen = torch.Generator().manual_seed(seed)
    outs, seconds, forward = [], [], []
    for i in range(0, N_SAMPLES + BATCH, BATCH):
        clock = sampling.Clock(device)
        sync(device)
        t0 = time.perf_counter()
        if kind == "ar":
            start = torch.full((BATCH, 1), data.BOS, dtype=torch.long, device=device)
            x = sampling.ar_sample(model, start, 128, gen, clock)
        else:
            x = sampling.diffusion_sample(
                model, sampling.start_masked(BATCH, 128, device), steps, gen, clock
            )
        sync(device)
        seconds.append(time.perf_counter() - t0)
        forward.append(clock.seconds)
        if i > 0:
            outs.append(x.cpu())
    return torch.cat(outs)[:N_SAMPLES], seconds[1:], forward[1:]


def score(tokenizer, scorer, ids: torch.Tensor) -> dict:
    texts = [data.decode(tokenizer, row) for row in ids.tolist()]
    toks = [[t for t in row[1:] if t < data.BPE_VOCAB] for row in ids.tolist()]
    return {
        "gpt2_perplexity": scorer.perplexity(texts),
        "token_entropy": float(np.mean([scoring.mean_token_entropy(t) for t in toks])),
        "distinct_trigrams": float(np.mean([scoring.distinct_ngrams(t, 3) for t in toks])),
        "examples": texts[:3],
    }


def draw(rows: dict, path) -> None:
    plot.use_style()
    fig, (left, right) = plot.plt.subplots(1, 2, figsize=(10, 3.8))
    dial = [(k, v) for k, v in rows.items() if k.startswith("mdlm")]
    xs = [v["seconds_per_batch"] for _, v in dial]
    left.plot(
        xs,
        [v["gpt2_perplexity"] for _, v in dial],
        "o-",
        color=plot.COLORS[1],
        label="diffusion twin",
    )
    for k, v in dial:
        left.annotate(
            k.split("_")[1],
            (v["seconds_per_batch"], v["gpt2_perplexity"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    left.plot(
        [v["forward_seconds_per_batch"] for _, v in dial],
        [v["gpt2_perplexity"] for _, v in dial],
        "o--",
        mfc="none",
        color=plot.COLORS[1],
        label="diffusion twin, model time only",
    )
    left.plot(
        rows["ar"]["seconds_per_batch"],
        rows["ar"]["gpt2_perplexity"],
        "*",
        ms=12,
        color=plot.COLORS[0],
        label="AR twin",
    )
    left.axhline(rows["real"]["gpt2_perplexity"], color="grey", linestyle=":", label="real text")
    left.set_xlabel(
        f"seconds to generate {BATCH} sequences of 128 tokens (total, and model time only)"
    )
    left.set_ylabel("perplexity under GPT-2 small")
    left.set_yscale("log")
    left.legend()
    n = [int(k.split("_")[1]) for k, _ in dial]
    right.plot(
        n, [v["token_entropy"] for _, v in dial], "o-", color=plot.COLORS[1], label="diffusion twin"
    )
    right.axhline(rows["ar"]["token_entropy"], color=plot.COLORS[0], label="AR twin")
    right.axhline(rows["real"]["token_entropy"], color="grey", linestyle=":", label="real text")
    right.set_xscale("log", base=2)
    right.set_xlabel("diffusion steps")
    right.set_ylabel("entropy of tokens within a sample (nats)")
    right.legend()
    plot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    seed_everything(SEED)
    tokenizer = data.load_tokenizer()
    twins = load_twins(__package__, args.device)
    scorer = scoring.Scorer(args.device)
    rows = {}
    real = held_out_windows(N_SAMPLES, clean=True)
    rows["real"] = score(tokenizer, scorer, real)
    print("real", {k: v for k, v in rows["real"].items() if k != "examples"}, flush=True)
    ids, secs, fwd = generate("ar", twins["ar"], 0, args.device, SEED)
    rows["ar"] = {
        **score(tokenizer, scorer, ids),
        "model_calls": 128,
        "seconds_per_batch": float(np.median(secs)),
        "forward_seconds_per_batch": float(np.median(fwd)),
    }
    print("ar", {k: v for k, v in rows["ar"].items() if k != "examples"}, flush=True)
    for steps in STEP_COUNTS:
        ids, secs, fwd = generate("mdlm", twins["mdlm"], steps, args.device, SEED)
        rows[f"mdlm_{steps}"] = {
            **score(tokenizer, scorer, ids),
            "model_calls": steps,
            "seconds_per_batch": float(np.median(secs)),
            "forward_seconds_per_batch": float(np.median(fwd)),
        }
        print(
            steps, {k: v for k, v in rows[f"mdlm_{steps}"].items() if k != "examples"}, flush=True
        )
    result = {
        "rows": rows,
        "samples": N_SAMPLES,
        "batch": BATCH,
        "scorer": scoring.GPT2,
        "tokens_per_sample": 127,
        "seed": SEED,
    }
    print(write_result(OUT / "step2_step_dial.json", result))
    draw(rows, OUT / "step2_step_dial.png")


if __name__ == "__main__":
    main()
