# Same as solution/step4.py: nothing to write in this file.
"""Step 4: fewer FLOPs is not the same as cheaper. Serve the MoE (Qwen3-30B-A3B), a dense
model with about its active parameters (Qwen3-4B) and one with about its total parameters
(Qwen3-32B) with vLLM, all in FP8, and sweep the batch size from 1 to 256.

Status: ran on 31 December 2026 on one H100 80 GB (results/step4_serving.json, results/step4/);
README.md says what the numbers show.

Run with ./run.sh step4 on a Linux machine with an NVIDIA GPU with 80 GB (an H100 for the
lab's numbers). `./run.sh step4 --plan` prints what it would run and works on a laptop.

For each model and batch size: B requests at once, each a prompt of 128 random token ids
and exactly 160 generated tokens (greedy, end-of-text ignored), timed three times after a
warm-up, and the same with 32 generated tokens. From the medians:

- tokens/s: B x 160 / the time of the long run. Prefill is included, but with 128-token
  prompts it is a small part.
- decode step: (long time - short time) / 128, the time of one step that gives every
  sequence one more token, at a context of 160 to 288 tokens.
- cost per million tokens: the GPU's price per hour (FLAB_GPU_PRICE, default the H100 spot
  price) divided by the tokens it makes in an hour.

Each model runs in its own process, so its GPU memory is freed before the next one starts.
Results are saved after every batch size (results/step4/<model>.json), so after a spot
machine was taken back the same command carries on where it stopped.

Check (the course's): at batch 1 the MoE reads only its active experts, so it should beat
the dense model of the same total size; as the batch grows, more experts are hit per step
and the gap narrows. The step also prints where the MoE becomes cheaper or dearer than each
dense model (the course's success criterion 10), and the roofline's least step time for
each model and batch.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from flab import results_dir, write_result

from .serving import (
    BATCHES,
    GPU_PRICE,
    MODELS,
    OUT_LONG,
    OUT_SHORT,
    PROMPT_LEN,
    REPEATS,
    crossovers,
    expected_experts_hit,
    find_nvcc,
    gpu_specs,
    kv_cache_tokens,
    kv_fits,
    log_ticks,
    make_llm,
    mean_context,
    measure_batch,
    require_nvcc,
    roofline_seconds,
    step4_checks,
)

OUT = results_dir(__package__)


def model_path(key: str):
    return OUT / "step4" / f"{key}.json"


def load_rows(key: str) -> tuple[list[dict], bool]:
    """The rows saved for a model so far, and whether its sweep is complete."""
    path = model_path(key)
    if not path.is_file():
        return [], False
    result = json.loads(path.read_text())["result"]
    return result["rows"], result["complete"]


def run_one(key: str, batches: list[int], repeats: int) -> None:
    """Sweep one model (in its own process); save after every batch size."""
    model = MODELS[key]
    rows, complete = load_rows(key)
    done = {r["batch"] for r in rows}
    todo = [b for b in batches if b not in done]
    if complete or not todo:
        print(f"{key}: all batch sizes measured, skipping")
        return
    started = time.perf_counter()
    llm = make_llm(model, max(batches))
    startup_s = time.perf_counter() - started
    kv = kv_cache_tokens(llm)
    print(f"{key}: {model.repo} up after {startup_s:.0f} s, KV cache {kv} tokens", flush=True)
    for b in todo:
        row = measure_batch(llm, b, repeats, seed=b)
        row["kv_fits"] = kv_fits(kv, b)
        rows.append(row)
        rows.sort(key=lambda r: r["batch"])
        print(
            f"  batch {b:>3}: {row['tokens_per_s']:>9,.0f} tokens/s, decode step "
            f"{row['decode_step_s'] * 1e3:6.2f} ms, ${row['cost_per_million_usd']:.3f} per M",
            flush=True,
        )
        write_result(
            model_path(key),
            {
                "step": "03-moe step4",
                "model": key,
                "repo": model.repo,
                "revision": model.revision,
                "complete": len(rows) == len(batches),
                "rows": rows,
                "kv_cache_tokens": kv,
                "startup_s": startup_s,
                "gpu_price_per_hour_usd": GPU_PRICE,
                "settings": {
                    "prompt_len": PROMPT_LEN,
                    "out_short": OUT_SHORT,
                    "out_long": OUT_LONG,
                    "repeats": repeats,
                    "batches": batches,
                    "engine": "vllm LLM, max_model_len 1024, prefix caching off, seed 0, "
                    "greedy, ignore_eos, detokenize off; everything else vLLM's default",
                },
            },
        )


def summarize(batches: list[int]) -> dict | None:
    """All three models' rows, the checks, the crossovers and the roofline, or None while a
    model's sweep is incomplete."""
    from flab.results import nvidia_gpus

    rows = []
    for key in MODELS:
        model_rows, complete = load_rows(key)
        if not complete:
            return None
        rows += [{"model": key} | r for r in model_rows]
    gpus = nvidia_gpus()
    gpu = gpu_specs(gpus[0]) if gpus else None
    context = mean_context()
    for r in rows:
        shape = MODELS[r["model"]].shape
        if shape.experts:
            r["experts_hit_uniform"] = expected_experts_hit(r["batch"], shape.experts, shape.top_k)
        if gpu:
            r["roofline"] = roofline_seconds(shape, gpu, r["batch"], context)
    cost = {key: [r["cost_per_million_usd"] for r in rows if r["model"] == key] for key in MODELS}
    measured = sorted({r["batch"] for r in rows})
    return {
        "rows": rows,
        "checks": step4_checks(rows),
        "crossovers": {
            dense: crossovers(measured, cost["moe"], cost[dense], "moe", dense)
            for dense in ("dense-active", "dense-total")
        },
        "gpu": gpu.name if gpu else None,
        "roofline_context_tokens": context,
        "gpu_price_per_hour_usd": GPU_PRICE,
        "models": {k: {"repo": m.repo, "revision": m.revision} for k, m in MODELS.items()},
        "parameters": {k: m.shape.total_params() for k, m in MODELS.items()},
    }


def draw(summary: dict, path) -> None:
    from flab import plot

    plot.use_style()
    fig, (left, right) = plot.plt.subplots(1, 2, figsize=(12, 4.2))
    for color, key in zip(plot.COLORS, MODELS, strict=False):
        rows = [r for r in summary["rows"] if r["model"] == key]
        xs = [r["batch"] for r in rows]
        label = MODELS[key].repo.split("/")[1]
        left.plot(xs, [r["tokens_per_s"] for r in rows], marker="o", color=color, label=label)
        right.plot(xs, [r["cost_per_million_usd"] for r in rows], marker="o", color=color)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(log_ticks([r["batch"] for r in summary["rows"]]))
        ax.set_xticklabels([str(t) for t in ax.get_xticks()])
        ax.set_xlabel("batch size (sequences at once)")
    left.set_ylabel("generated tokens per second, one GPU")
    left.set_title("Throughput")
    left.legend()
    price = summary["gpu_price_per_hour_usd"]
    right.set_ylabel(f"dollars per million tokens at ${price:g}/h")
    right.set_title("Cost per million tokens")
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def report(summary: dict) -> None:
    print(f"\n{'model':<13} {'batch':>5} {'tokens/s':>10} {'step ms':>8} {'roof ms':>8} {'$/M':>8}")
    for r in summary["rows"]:
        roof = r.get("roofline", {}).get("seconds")
        print(
            f"{r['model']:<13} {r['batch']:>5} {r['tokens_per_s']:>10,.0f} "
            f"{r['decode_step_s'] * 1e3:>8.2f} {roof * 1e3 if roof else float('nan'):>8.2f} "
            f"{r['cost_per_million_usd']:>8.3f}"
        )
    c = summary["checks"]
    ratio = c["speed_ratio_moe_over_dense_total"]
    print(
        f"\nCheck {'passed' if c['moe_faster_than_dense_total_at_batch_1'] else 'FAILED'}: "
        f"at batch 1 the MoE makes {ratio['1']:.2f} times the tokens/s of Qwen3-32B."
    )
    if c["narrowest_at_batch"] is not None:
        b = c["narrowest_at_batch"]
        print(
            f"Check {'passed' if c['gap_narrows'] else 'FAILED'}: the gap is narrowest at "
            f"batch {b}, {ratio[str(b)]:.2f} times."
        )
    for dense, flips in summary["crossovers"].items():
        if not flips:
            print(f"Against {dense}: the cheaper model is the same at every batch size.")
        for f in flips:
            lo, hi = f["between"]
            print(f"Against {dense}: {f['cheaper_from']} is cheaper from batch {hi} (not at {lo}).")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    p.add_argument("--one", choices=list(MODELS), help=argparse.SUPPRESS)  # the child process
    p.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    p.add_argument("--repeats", type=int, default=REPEATS)
    args = p.parse_args(argv)

    if args.one:
        require_nvcc()
        run_one(args.one, args.batches, args.repeats)
        return 0
    for key, model in MODELS.items():
        rows, complete = load_rows(key)
        left = [b for b in args.batches if b not in {r["batch"] for r in rows}]
        print(
            f"{key}: {model.repo}@{model.revision[:7]}, {model.shape.total_params():,} "
            f"parameters ({model.role}); batch sizes to measure: {left or 'none'}"
        )
    print(f"nvcc for FlashInfer's FP8 GEMM: {find_nvcc() or 'MISSING (see serving.find_nvcc)'}")
    if args.plan:
        return 0
    print(f"Using {require_nvcc()}")
    for key in MODELS:
        cmd = [sys.executable, "-m", f"{__package__}.step4", "--one", key, "--repeats"]
        cmd += [str(args.repeats), "--batches", *map(str, args.batches)]
        subprocess.run(cmd, check=True)
    summary = summarize(args.batches)
    if summary is None:
        print("A model's sweep is incomplete; run this step again to finish it.")
        return 1
    report(summary)
    path = write_result(OUT / "step4_serving.json", {"step": "03-moe step4"} | summary)
    print(f"Wrote {path}")
    draw(summary, OUT / "step4_serving.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
