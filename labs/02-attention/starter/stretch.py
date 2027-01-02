# Same as solution/stretch.py: nothing to write in this file.
"""Tier 2 stretch: full attention against a 3:1 Gated DeltaNet hybrid, trained from scratch,
and full attention with an output gate as a third arm.

    ./run.sh tier2 --phase time      # throughput of each arm on this GPU (random tokens)
    ./run.sh tier2 --phase data      # download and tokenize FineWeb-Edu
    ./run.sh tier2 --phase train --arm hybrid
    ./run.sh tier2 --phase eval --arm hybrid
    ./run.sh tier2 --phase report    # compare the arms that have an eval file
    ./run.sh tier2                   # all of it: data, then train and eval each arm, report

Every phase can be run again: the data is reused, training resumes from its checkpoint, and an
arm whose result file exists is not trained again. On a laptop, FLAB_SMALL=1 runs the same code
on toy sizes (see tier2.py) and writes to outputs/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from flab import results_dir, write_result

from . import fineweb, recall
from .lm import GatedDeltaNetFLA, GatedDeltaNetRef
from .tier2 import ARMS, EVAL, MODEL, SMALL, TRAIN
from .train import autocast, build, default_device, make_optimizer, plan, train, val_loss

OUT = results_dir(__package__)
T2 = OUT / "tier2"
CKPT = Path("checkpoints") / ("tier2-small" if SMALL else "tier2")
NAMES = {
    "full": "Full attention",
    "hybrid": "Gated DeltaNet hybrid (3:1)",
    "gated": "Full attention + output gate",
}


def gpu_slug() -> str:
    if not torch.cuda.is_available():
        return default_device()
    name = torch.cuda.get_device_name(0)
    mem = round(torch.cuda.get_device_properties(0).total_memory / 2**30)
    short = re.sub(r"^NVIDIA\s+", "", name).split()[0].lower()
    return f"{short}-{mem}gib"


# ---------------------------------------------------------------------------------------- time
def check_gdn_against_fla(device: str) -> dict:
    """flash-linear-attention's layer against GatedDeltaNetRef with the same weights, in float32
    on random inputs: the largest difference in the outputs, relative to their typical size."""
    torch.manual_seed(0)
    d, heads, hd = MODEL.d_model, MODEL.gdn_heads, MODEL.gdn_head_dim
    fla = GatedDeltaNetFLA(d, heads, hd, 0).to(device)
    ref = GatedDeltaNetRef(d, heads, hd).to(device)
    missing = ref.load_state_dict(fla.layer.state_dict(), strict=True)
    x = torch.randn(2, 256, d, device=device)
    with torch.no_grad():
        a, b = fla(x), ref(x)
    diff = (a - b).abs().max().item()
    scale = b.abs().mean().item()
    return {
        "tokens": 256,
        "batch": 2,
        "max_abs_diff": diff,
        "mean_abs_output": scale,
        "max_diff_over_mean_output": diff / scale,
        "state_dict_keys_match": not missing.missing_keys,
    }


def time_arm(arm: str, micro: int, device: str, steps: int = 8, warmup: int = 3) -> dict:
    """Tokens per second of full optimiser steps (4 micro-batches each) on random tokens."""
    model_raw = build(MODEL, arm, device)
    model = torch.compile(model_raw) if device == "cuda" else model_raw
    opt = make_optimizer(model_raw, 1e-4, 0.1, device)
    accum, T = 4, MODEL.context
    x = torch.randint(0, 50257, (micro, T + 1), device=device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def one_step():
        for _ in range(accum):
            with autocast(device):
                loss = model(x[:, :-1], x[:, 1:])
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    t_compile = time.perf_counter()
    for _ in range(warmup):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    t_compile = time.perf_counter() - t_compile
    t0 = time.perf_counter()
    for _ in range(steps):
        one_step()
    if device == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    tok = steps * accum * micro * T
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
    rate = tok / sec
    flops = model_raw.flops_per_token(T)
    return {
        "arm": arm,
        "micro_batch": micro,
        "tokens_timed": tok,
        "seconds": round(sec, 2),
        "tokens_per_second": round(rate),
        "warmup_seconds_incl_compile": round(t_compile, 1),
        "peak_memory_gb": round(peak, 2) if peak else None,
        "parameters": model_raw.n_params(),
        "flops_per_token_estimate": flops,
        "achieved_tflops_estimate": round(rate * flops / 1e12, 1),
    }


def phase_time(args) -> int:
    device = default_device()
    result = {"phase": "time", "gpu": gpu_slug(), "context": MODEL.context, "arms": []}
    if device == "cuda":
        result["gdn_reference_check"] = check_gdn_against_fla(device)
        print(
            f"Gated DeltaNet, flash-linear-attention against the reference: "
            f"{result['gdn_reference_check']}",
            flush=True,
        )
    for arm in args.arms:
        micro = args.micro_batch or TRAIN.micro_batch
        while True:
            try:
                row = time_arm(arm, micro, device)
                break
            except torch.OutOfMemoryError:
                print(f"{arm}: micro-batch {micro} ran out of memory", flush=True)
                torch.cuda.empty_cache()
                micro //= 2
                if micro == 0:
                    raise
        if device == "cuda":
            torch.cuda.empty_cache()
        result["arms"].append(row)
        print(
            f"{arm}: {row['tokens_per_second']:,} tok/s at micro-batch {micro}, "
            f"peak {row['peak_memory_gb']} GB, ~{row['achieved_tflops_estimate']} TFLOP/s",
            flush=True,
        )
    rates = [r["tokens_per_second"] for r in result["arms"]]
    # Hours to train all the arms once, for a few token counts per arm, at the measured rates.
    result["hours_for_all_arms"] = {
        f"{b}B_tokens_each": round(sum(b * 1e9 / r for r in rates) / 3600, 2) for b in (1, 2, 3)
    }
    path = write_result(T2 / f"time_{result['gpu']}.json", result)
    print(f"Wrote {path}: {result['hours_for_all_arms']}")
    return 0


# ---------------------------------------------------------------------------------------- data
def phase_data(args) -> int:
    tc = replace(TRAIN, tokens=args.tokens or TRAIN.tokens)
    _, stream = plan(MODEL, tc)
    t0 = time.perf_counter()
    meta = fineweb.prepare(stream, EVAL.val_tokens, EVAL.long_context, EVAL.long_docs)
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    meta["tokens_needed"] = stream
    # A fingerprint of the tokens training reads, so runs on different machines can show they
    # trained on the same data.
    meta["sha256_of_training_tokens"] = fineweb.sha256(fineweb.DATA / "train.bin", 2 * stream)
    path = write_result(T2 / "data.json", meta)
    print(f"Wrote {path}")
    return 0


# --------------------------------------------------------------------------------------- train
def phase_train(args, arm: str) -> int:
    out = T2 / f"train_{arm}.json"
    if out.exists() and not args.force:
        print(f"{arm}: {out} exists, not training again (--force to redo)")
        return 0
    tc = replace(
        TRAIN, tokens=args.tokens or TRAIN.tokens, micro_batch=args.micro_batch or TRAIN.micro_batch
    )
    r = train(
        arm,
        MODEL,
        tc,
        fineweb.load("train.bin"),
        fineweb.load("val.bin"),
        CKPT / f"{arm}.pt",
        default_device(),
    )
    r["model_config"] = asdict(MODEL)
    _, stream = plan(MODEL, tc)
    r["data"] = {
        "repo": fineweb.REPO,
        "revision": fineweb.REVISION,
        "tokenizer": fineweb.TOKENIZER_REPO,
        "stream_tokens_read": stream,
        "sha256_of_training_tokens": fineweb.sha256(fineweb.DATA / "train.bin", 2 * stream),
    }
    path = write_result(out, r)
    print(f"Wrote {path}")
    return 0


# ---------------------------------------------------------------------------------------- eval
def load_trained(arm: str, device: str):
    ckpt = CKPT / f"{arm}.pt"
    if not ckpt.exists():
        raise SystemExit(f"{arm}: no checkpoint at {ckpt}; train it first")
    model = build(MODEL, arm, device)
    saved = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, saved["step"]


def phase_eval(args, arm: str) -> int:
    out = T2 / f"eval_{arm}.json"
    if out.exists() and not args.force:
        print(f"{arm}: {out} exists, not evaluating again (--force to redo)")
        return 0
    device = default_device()
    model, step = load_trained(arm, device)
    tok = fineweb.tokenizer()
    t0 = time.perf_counter()
    print(f"{arm}: evaluating the checkpoint of step {step}", flush=True)
    val = fineweb.load("val.bin")
    loss = val_loss(model, val, device, MODEL.context, EVAL.val_tokens)
    print(f"    validation loss {loss:.4f} (perplexity {math.exp(loss):.2f})", flush=True)
    docs = fineweb.long_docs(EVAL.long_context)
    bin_size = max(1, EVAL.long_context // 32)
    by_pos = recall.loss_by_position(model, docs, device, bin_size)
    pool = recall.word_pool(lambda i: tok.decode([i]), 50257)
    keys, values = recall.split_pool(pool)
    mq = recall.mqar(model, device, keys, values, EVAL.mqar_pairs, EVAL.mqar_examples)
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    nd = recall.needle(
        model, device, encode, EVAL.needle_lengths, EVAL.needle_depths, EVAL.needle_keys
    )
    r = {
        "arm": arm,
        "checkpoint_step": step,
        "validation": {
            "loss": loss,
            "perplexity": math.exp(loss),
            "context": MODEL.context,
            "tokens": min(len(val) - 1, EVAL.val_tokens) // MODEL.context * MODEL.context,
        },
        "loss_by_position": {
            "documents": len(docs),
            "document_tokens": EVAL.long_context,
            "bin_size": bin_size,
            "mean_loss_per_bin": by_pos,
        },
        "mqar": {"key_words": len(keys), "value_words": len(values), "rows": mq},
        "needle": {"rows": nd},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    path = write_result(out, r)
    print(f"Wrote {path}")
    return 0


# -------------------------------------------------------------------------------------- report
def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text())["result"] if path.exists() else None


def summarize(trains: dict, evals: dict) -> dict:
    """The comparison table and the checks, from each arm's train and eval files."""
    arms = [a for a in ARMS if a in evals and a in trains]
    rows = []
    for a in arms:
        t, e = trains[a], evals[a]
        by_pos = e["loss_by_position"]
        bins, size = by_pos["mean_loss_per_bin"], by_pos["bin_size"]
        ctx = t["model_config"]["context"]
        inside = [v for i, v in enumerate(bins) if (i + 1) * size <= ctx]
        beyond = [v for i, v in enumerate(bins) if i * size >= ctx]
        needle_by_len = {}
        for r in e["needle"]["rows"]:
            needle_by_len.setdefault(r["length"], []).append(r["accuracy"])
        rows.append(
            {
                "arm": a,
                "parameters": t["parameters"],
                "flops_per_token_estimate": t["flops_per_token_estimate"],
                "tokens": t["training"]["tokens"],
                "validation_loss": e["validation"]["loss"],
                "validation_perplexity": e["validation"]["perplexity"],
                "long_doc_loss_within_training_length": float(np.mean(inside)) if inside else None,
                "long_doc_loss_beyond_training_length": float(np.mean(beyond)) if beyond else None,
                "mqar_accuracy": {r["pairs"]: r["accuracy"] for r in e["mqar"]["rows"]},
                "needle_accuracy": {L: float(np.mean(v)) for L, v in needle_by_len.items()},
            }
        )
    by = {r["arm"]: r for r in rows}
    gap = None
    if "full" in by and "hybrid" in by:
        f, h = by["full"], by["hybrid"]
        gap = {
            "mqar_points_hybrid_minus_full": {
                n: round(100 * (h["mqar_accuracy"][n] - f["mqar_accuracy"][n]), 1)
                for n in f["mqar_accuracy"]
            },
            "needle_points_hybrid_minus_full": {
                L: round(100 * (h["needle_accuracy"][L] - f["needle_accuracy"][L]), 1)
                for L in f["needle_accuracy"]
            },
            "validation_loss_hybrid_minus_full": h["validation_loss"] - f["validation_loss"],
        }
    tokens = {by[a]["tokens"] for a in by}
    checks = {
        "all_three_arms_trained_and_evaluated": set(by) == set(ARMS),
        "same_training_tokens_for_every_arm": len(tokens) == 1,
        "same_data_order_for_every_arm": len({trains[a]["training"]["seed"] for a in by}) == 1,
        # The arms may train on different machines; the tokens they read must be the same bytes.
        "same_token_fingerprint_for_every_arm": len(
            {trains[a]["data"].get("sha256_of_training_tokens") for a in by}
        )
        == 1,
    }
    return {"rows": rows, "recall_gap_full_vs_hybrid": gap, "checks": checks}


def draw(trains: dict, evals: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot

    plot.use_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    ax = axes[0, 0]
    for a in ARMS:
        if a in trains:
            c = [r for r in trains[a]["curve"] if r["step"] > 0]
            ax.plot([r["tokens"] / 1e9 for r in c], [r["val_loss"] for r in c], label=NAMES[a])
    ax.set(
        title="Validation loss during training",
        xlabel="training tokens (billions)",
        ylabel="loss (nats per token)",
    )
    ax.legend()
    ax = axes[0, 1]
    for a in ARMS:
        if a in evals:
            lp = evals[a]["loss_by_position"]
            size = lp["bin_size"]
            xs = [(i + 0.5) * size for i in range(len(lp["mean_loss_per_bin"]))]
            ax.plot(xs, lp["mean_loss_per_bin"], label=NAMES[a])
    ax.axvline(MODEL.context, color=plot.INK_SECONDARY, lw=1, ls="--")
    ax.set(
        title="Loss by position in long documents",
        xlabel="position (tokens)",
        ylabel="loss (nats per token)",
    )
    ax.legend()
    ax = axes[1, 0]
    for a in ARMS:
        if a in evals:
            rows = evals[a]["mqar"]["rows"]
            ax.plot(
                [r["pairs"] for r in rows],
                [100 * r["accuracy"] for r in rows],
                "o-",
                label=NAMES[a],
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(EVAL.mqar_pairs), labels=[f"{n:,}" for n in EVAL.mqar_pairs])
    ax.set(
        title="Multi-query associative recall",
        xlabel="key-value pairs in the sequence",
        ylabel="accuracy (%)",
        ylim=(0, 100),
    )
    ax.legend()
    ax = axes[1, 1]
    for a in ARMS:
        if a in evals:
            by_len = {}
            for r in evals[a]["needle"]["rows"]:
                by_len.setdefault(r["length"], []).append(r["accuracy"])
            Ls = sorted(by_len)
            ax.plot(Ls, [100 * np.mean(by_len[L]) for L in Ls], "o-", label=NAMES[a])
    ax.axvline(MODEL.context, color=plot.INK_SECONDARY, lw=1, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(EVAL.needle_lengths), labels=[f"{n:,}" for n in EVAL.needle_lengths])
    ax.set(
        title="Pass-key retrieval",
        xlabel="prompt length (tokens)",
        ylabel="exact match (%)",
        ylim=(0, 100),
    )
    ax.legend()
    fig.tight_layout()
    plot.save(fig, path)


def phase_report(args) -> int:
    trains = {a: r for a in ARMS if (r := load_json(T2 / f"train_{a}.json"))}
    evals = {a: r for a in ARMS if (r := load_json(T2 / f"eval_{a}.json"))}
    if not evals:
        print("No eval files yet.")
        return 1
    summary = summarize(trains, evals)
    for r in summary["rows"]:
        print(
            f"{r['arm']:7} params {r['parameters'] / 1e6:6.1f}M  val loss "
            f"{r['validation_loss']:.4f}  MQAR {r['mqar_accuracy']}  needle {r['needle_accuracy']}"
        )
    print(f"Recall gap: {summary['recall_gap_full_vs_hybrid']}")
    print(f"Checks: {summary['checks']}")
    draw(trains, evals, OUT / "tier2_comparison.png")
    path = write_result(OUT / "tier2_comparison.json", summary)
    print(f"Wrote {path} and {OUT / 'tier2_comparison.png'}")
    return 0 if all(summary["checks"].values()) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--phase", default="all", choices=["all", "time", "data", "train", "eval", "report"]
    )
    p.add_argument(
        "--arm",
        action="append",
        choices=ARMS,
        help="an arm to train or evaluate (repeat for more; default all three)",
    )
    p.add_argument("--tokens", type=int, help=f"training tokens per arm (default {TRAIN.tokens:,})")
    p.add_argument("--micro-batch", type=int, help="sequences per forward pass")
    p.add_argument("--force", action="store_true", help="redo an arm that has a result file")
    args = p.parse_args(argv)
    args.arms = args.arm or list(ARMS)
    if args.phase == "time":
        return phase_time(args)
    if args.phase == "data":
        return phase_data(args)
    if args.phase == "report":
        return phase_report(args)
    if args.phase == "all":
        phase_data(args)
    for arm in args.arms:
        if args.phase in ("all", "train"):
            phase_train(args, arm)
        if args.phase in ("all", "eval"):
            phase_eval(args, arm)
    if args.phase == "all":
        return phase_report(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
