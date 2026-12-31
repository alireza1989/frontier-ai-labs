# Same as solution/step7.py: nothing to write in this file.
"""Step 7: is routing predictable? Train a linear probe that predicts layer N+1's experts from
layer N's hidden state, and compare it with two baselines: always guessing the most popular
experts, and copying layer N's choice.

Status: ran on 31 December 2026 on one H100 80 GB (results/step7_probe.json); README.md says
what the numbers show.

Run with ./run.sh step7 on a machine that holds OLMoE-1B-7B in bfloat16 (13.8 GB): an NVIDIA
GPU (the tier1 environment), or a Mac with enough memory (`./run.sh step7 --device mps`, in
the main environment; not tried). `./run.sh step7 --smoke` runs every part on a tiny random
OLMoE and random token ids, on the CPU, in seconds, and writes to outputs/.

1. Text: step 3's four domains (corpus.py), windows of 512 tokens, skipping the 8 per domain
   step 2 used. The first 24 windows of each domain train the probes, the next 8 test them:
   49,152 training and 16,384 test tokens, the same number from each domain.
2. Routing: forward hooks on every router record its input and the 8 experts it chose
   (probe.py), for every token and all 16 layers.
3. For each pair of layers (N, N+1): a linear probe from layer N's router input (2,048
   numbers) to scores for layer N+1's 64 experts, trained on the training tokens. Its top 8
   on the test tokens are compared with the 8 the router chose: top-8 recall.
4. The baselines on the same test tokens: the 8 experts layer N+1 chose most often in the
   training tokens, layer N's own 8 ids, and (mine) a table of which layer-N+1 experts go
   with which layer-N experts.

Checks: every token logged 16 x 8 expert ids (8 different ones per layer), and a probe that
predicts layer N's own experts from the same input reaches a recall of at least 0.7 (the
router is a linear map of that input, so a probe that can't learn it is broken). The
course's comparison, whether the probe beats both baselines, is the result, not a check.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from flab import results_dir, write_result

from . import corpus, probe
from .routing import MODEL, REVISION
from .step2 import WINDOWS_PER_DOMAIN as STEP2_WINDOWS

SMALL = os.environ.get("FLAB_SMALL") == "1"
WINDOW = 128 if SMALL else 512
TRAIN_WINDOWS = 4 if SMALL else 24
TEST_WINDOWS = 2 if SMALL else 8
BATCH = 8
STEPS = 500  # optimizer steps per probe, about 10 passes over the training tokens
# A probe for a layer's own experts must reach this recall, or its training is broken. Not 0.9 or
# more: with 64 experts many tokens have a near-tie for 8th place, and a probe estimated from
# 49,152 tokens gets some of those wrong even when the routing is exactly linear (a test checks
# the probe on such routing).
SAME_LAYER_MIN = 0.7


def real_windows(tokenizer) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Token windows of step 3's domains and a mask of the training tokens."""

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    count = STEP2_WINDOWS + TRAIN_WINDOWS + TEST_WINDOWS
    docs = {d: corpus.load_documents(d) for d in corpus.DOMAINS}
    seps = {d: corpus.separator(d) for d in corpus.DOMAINS}
    built = corpus.build(docs, seps, encode, WINDOW, count)
    train = [built[d][STEP2_WINDOWS : STEP2_WINDOWS + TRAIN_WINDOWS] for d in corpus.DOMAINS]
    test = [built[d][STEP2_WINDOWS + TRAIN_WINDOWS :] for d in corpus.DOMAINS]
    windows = np.concatenate(train + test)
    mask = np.zeros(windows.size, dtype=bool)
    mask[: sum(w.size for w in train)] = True
    per_domain = {d: int(built[d][STEP2_WINDOWS:].size) for d in corpus.DOMAINS}
    return windows, mask, per_domain


def smoke_windows(vocab: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Random token ids in place of text, for --smoke: 40 windows of 64, 32 for training."""
    rng = np.random.default_rng(seed)
    windows = rng.integers(0, vocab, size=(40, 64))
    mask = np.zeros(windows.size, dtype=bool)
    mask[: 32 * 64] = True
    return windows, mask, {"random": int(windows.size)}


def draw(result: dict, path) -> None:
    from flab import plot

    plot.use_style()
    pairs = result["pairs"]
    xs = [p["layer"] for p in pairs]
    fig, ax = plot.plt.subplots(figsize=(8, 4.2))
    for key, label in (
        ("probe", "linear probe"),
        ("cooccurrence", "co-occurrence table"),
        ("popular", "most popular experts"),
        ("copy", "copy layer N's ids"),
    ):
        ax.plot(xs, [p[key] for p in pairs], marker="o", label=label)
    ax.axhline(
        result["chance"], color=plot.INK_SECONDARY, linestyle="--", linewidth=1, label="chance"
    )
    ax.set_xticks(xs)
    ax.set_xlabel("layer N (predicting layer N+1)")
    ax.set_ylabel("top-k recall on held-out tokens")
    ax.set_ylim(0, 1)
    ax.set_title("Predicting the next layer's experts")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--smoke", action="store_true", help="tiny random model on the CPU")
    p.add_argument("--device", help="cuda, mps or cpu (default: the first available)")
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    args = p.parse_args(argv)

    if args.plan:
        n = TRAIN_WINDOWS + TEST_WINDOWS
        print(
            f"{MODEL}@{REVISION[:7]} in bfloat16: {n} windows of {WINDOW} tokens per domain "
            f"({TRAIN_WINDOWS} to train, {TEST_WINDOWS} to test), after skipping {STEP2_WINDOWS}."
        )
        return 0

    out = Path("outputs") / f"{__package__}-smoke" if args.smoke else results_dir(__package__)
    started = time.perf_counter()
    if args.smoke:
        device = args.device or "cpu"
        model = probe.tiny_olmoe().to(device)
        windows, train, per_domain = smoke_windows(model.config.vocab_size)
    else:
        device = probe.pick_device(args.device)
        print(f"Loading {MODEL} in bfloat16 on {device}.", flush=True)
        model, tokenizer = probe.load_olmoe(device)
        windows, train, per_domain = real_windows(tokenizer)
    cfg = model.config
    layers, n_experts, k = cfg.num_hidden_layers, cfg.num_experts, cfg.num_experts_per_tok
    load_s = time.perf_counter() - started

    print(f"Recording {windows.size:,} tokens through {layers} routers.", flush=True)
    t0 = time.perf_counter()
    rec = probe.record(model, windows, BATCH, device)
    record_s = time.perf_counter() - t0
    experts = rec["experts"]
    ids_ok = experts.shape[1:] == (layers, k) and probe.ids_check(experts, n_experts)
    del model

    print(f"Training {2 * layers - 1} probes on {int(train.sum()):,} tokens.", flush=True)
    t0 = time.perf_counter()
    result = probe.compare(rec["hidden"], experts, train, n_experts, device, steps=STEPS)
    train_s = time.perf_counter() - t0
    same_ok = min(result["same_layer_probe"]) >= SAME_LAYER_MIN

    print(f"\n{'N->N+1':>7} {'probe':>6} {'train':>6} {'cooc':>6} {'popular':>8} {'copy':>6}")
    for r in result["pairs"]:
        print(
            f"{r['layer']:>3}->{r['layer'] + 1:<3} {r['probe']:>6.3f} {r['probe_train']:>6.3f} "
            f"{r['cooccurrence']:>6.3f} {r['popular']:>8.3f} {r['copy']:>6.3f}"
        )
    wins = sum(r["beats_popular_and_copy"] for r in result["pairs"])
    print(
        f"\nCheck {'passed' if ids_ok else 'FAILED'}: every token logged {layers} x {k} expert "
        f"ids, {k} different ones per layer."
    )
    print(
        f"Check {'passed' if same_ok else 'FAILED'}: probes for a layer's own experts reach "
        f"{min(result['same_layer_probe']):.3f} recall at worst (at least {SAME_LAYER_MIN})."
    )
    print(
        f"The probe beats both of the brief's baselines in {wins} of {len(result['pairs'])} "
        f"layer pairs (chance is {result['chance']:.3f})."
    )
    summary = {
        "step": "03-moe step7",
        "model": "tiny random OLMoE (smoke run)" if args.smoke else MODEL,
        "revision": None if args.smoke else REVISION,
        "dtype": "float32" if args.smoke else "bfloat16",
        "checks": {"ids_per_token": ids_ok, "same_layer_probe_at_least_0_7": same_ok},
        "pairs_where_probe_beats_both": wins,
        **result,
        "tokens": {"train": int(train.sum()), "test": int((~train).sum())},
        "tokens_per_domain": per_domain,
        "settings": {
            "window": int(windows.shape[1]),
            "train_windows_per_domain": TRAIN_WINDOWS,
            "test_windows_per_domain": TEST_WINDOWS,
            "skipped_windows_per_domain": STEP2_WINDOWS,
            "steps": STEPS,
            "lr": 1e-3,
            "batch_size": 1024,
            "device": device,
        },
        "seconds": {"load": load_s, "record": record_s, "train": train_s},
    }
    print(f"Wrote {write_result(out / 'step7_probe.json', summary)}")
    draw(summary, out / "step7_probe.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
