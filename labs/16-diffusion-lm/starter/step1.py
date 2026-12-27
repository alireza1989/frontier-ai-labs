# Same as solution/step1.py: nothing to write in this file.
"""Step 1: train a masked diffusion model and an autoregressive model of the same size.

Run with ./run.sh step1 (about 70 minutes on an M1 Pro). Writes step1_twins.json and .png.

Both twins are the same transformer (6 layers, width 512, 23.3 M parameters with the tied
embedding, 128 tokens of context). They see the same 5,000 batches of 64 windows, which is
40.6 M tokens, with the same optimiser and learning-rate schedule and the same seed. The
only difference is the attention mask (causal or not) and the loss (next token, or the
masked-diffusion bound). That gives them the same parameters, the same forward and
backward FLOPs per step, and so the same training FLOPs, 6 * parameters * tokens.

Held-out numbers are nats per token on the first 1,000 windows of TinyStories' validation set.
The AR number is exact. The diffusion number is an upper bound on the true negative
log-likelihood (the bound, averaged over 16 evenly spread times per sequence), so it is not
directly comparable with the AR number: the gap between them is partly the bound's looseness.
"""

from __future__ import annotations

import argparse
import math

import torch

from flab import plot, results_dir, seed_everything, write_result

from . import data
from .shared import (
    BATCH,
    EVAL_EVERY,
    KINDS,
    PEAK_LR,
    SEED,
    SMALL,
    STEPS,
    WARMUP,
    config,
    held_out_windows,
    work_dir,
)
from .train import default_device, evaluate, train

OUT = results_dir(__package__)
N_FINAL = 100 if SMALL else 1000
N_CURVE = 32 if SMALL else 256
FINAL_REPEATS = 2 if SMALL else 16


def draw(histories: dict[str, list[dict]], path) -> None:
    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(6.5, 4))
    labels = {"ar": "autoregressive (exact NLL)", "mdlm": "masked diffusion (bound on NLL)"}
    for kind, color in zip(KINDS, plot.COLORS, strict=False):
        h = [e for e in histories[kind] if e["step"] > 0]
        ax.plot(
            [e["tokens"] / 1e6 for e in h],
            [e["held_out"] for e in h],
            label=labels[kind],
            color=color,
        )
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("held-out loss (nats per token)")
    ax.set_ylim(top=min(ax.get_ylim()[1], 4.0))
    ax.legend()
    plot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    seed_everything(SEED)
    info = data.prepare()
    print(info, flush=True)
    stream = data.load_stream("train")
    starts = data.story_starts(stream)
    need = STEPS * BATCH
    if len(starts) < need:
        raise SystemExit(f"{len(starts)} story starts, need {need}")
    windows = torch.from_numpy(data.windows(stream, starts[:need]))
    curve_set = held_out_windows(N_CURVE)
    cfg = config()
    results, histories, models = {}, {}, {}
    for kind in KINDS:
        model, history = train(
            kind,
            cfg,
            windows,
            curve_set,
            steps=STEPS,
            batch=BATCH,
            peak_lr=PEAK_LR,
            warmup=WARMUP,
            eval_every=EVAL_EVERY,
            seed=SEED,
            ckpt=work_dir(__package__) / f"{kind}.pt",
            device=args.device,
        )
        histories[kind] = history
        models[kind] = model
    final_set = held_out_windows(N_FINAL).to(args.device)
    n_params = models["ar"].parameter_count()
    tokens = STEPS * BATCH * (cfg.block - 1)
    for kind in KINDS:
        nll = evaluate(kind, models[kind], final_set, FINAL_REPEATS)
        results[kind] = {
            "held_out_nats_per_token": nll,
            "held_out_perplexity_or_bound": math.exp(nll),
            "parameters": models[kind].parameter_count(),
            "curve": histories[kind],
            # the last evaluation's running time; a run that was stopped and resumed counts
            # only its last session
            "train_seconds": histories[kind][-1].get("seconds_this_session", 0),
        }
        print(kind, results[kind]["held_out_nats_per_token"], flush=True)
    result = {
        "twins": results,
        "same_parameters": results["ar"]["parameters"] == results["mdlm"]["parameters"],
        "tokens_each": tokens,
        "training_flops_each": 6 * n_params * tokens,
        "flops_note": "6 * parameters * tokens. Both twins run the same forward and backward "
        "on the same number of sequences; the diffusion loss is computed on only the hidden "
        "tokens, about half of them, which does not change the FLOPs.",
        "settings": {
            "steps": STEPS,
            "batch": BATCH,
            "peak_lr": PEAK_LR,
            "warmup": WARMUP,
            "seed": SEED,
            "held_out_windows": N_FINAL,
            "bound_times_per_window": FINAL_REPEATS,
            "layers": cfg.layers,
            "width": cfg.width,
            "heads": cfg.heads,
            "vocabulary": cfg.vocab,
            "block": cfg.block,
        },
        "data": info,
    }
    print(write_result(OUT / "step1_twins.json", result))
    draw(histories, OUT / "step1_twins.png")


if __name__ == "__main__":
    main()
