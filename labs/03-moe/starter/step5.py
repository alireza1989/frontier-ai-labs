# Same as solution/step5.py: nothing to write in this file.
"""Step 5: profile the MoE's decode steps with torch.profiler and split their time into
attention, the expert matmuls, routing and everything else, then set each against the
roofline.

Status: ran on 31 December 2026 on one H100 80 GB (results/step5_profile.json,
results/step5/); README.md says what the numbers show.

Run with ./run.sh step5 on a Linux machine with an NVIDIA GPU with 80 GB, after or without
step 4. `./run.sh step5 --plan` prints what it would run; `./run.sh step5 --reclassify`
sorts the saved kernels into categories again (after changing profiling.CATEGORIES) and
needs no GPU. `--eager` turns CUDA graphs off, for the case where the traces miss the
kernels that CUDA graphs launch.

For each batch size, with Qwen3-30B-A3B in FP8 served by vLLM as in step 4:

1. The decode step time without the profiler: the batch generates DELAY + N_SHORT and
   DELAY + N_LONG tokens (three times each, medians), and the difference in time is divided
   by N_LONG - N_SHORT.
2. Two profiled runs of the same batch, through vLLM's own torch.profiler hooks
   (LLM.start_profile with delay_iterations, which skips the prefill, and max_iterations,
   which stops after N_SHORT or N_LONG engine steps; vllm/profiler/wrapper.py at v0.36.0).
   Each writes a trace of the GPU's kernels.
3. The second trace minus the first, divided by N_LONG - N_SHORT: each kernel's time in one
   decode step, with anything that happened once (starting and stopping) cancelled out.
4. profiling.py sorts the kernels into attention, experts, routing and other.

Check (the course's): the three parts plus everything else should add up to the measured
step time within a few percent; if not, a category is missing. Here "everything else" is
the other kernels, and the trace also measures the time the GPU ran no kernel at all, which
is where the time of a missing category would show up.

Each batch size's result is saved as it finishes (results/step5/batch-<B>.json), so a rerun
after a spot machine was taken back skips it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import zlib
from pathlib import Path

from flab import results_dir, write_result

from . import profiling
from .serving import (
    MODELS,
    PROMPT_LEN,
    REPEATS,
    SMALL,
    decode_step_seconds,
    expected_experts_hit,
    find_nvcc,
    gpu_specs,
    kv_cache_tokens,
    make_llm,
    random_prompts,
    require_nvcc,
    roofline_seconds,
    timed_generate,
)

OUT = results_dir(__package__)
TRACES = Path("outputs") / "work" / "step5_traces"  # large and full of local paths: not committed
MODEL = MODELS["moe"]
BATCHES = (1, 8) if SMALL else (1, 16, 64, 256)
DELAY = 8  # engine steps skipped before profiling: the prefill (at most 4 steps at batch 256)
N_SHORT = 8
N_LONG = 16 if SMALL else 40
MARGIN = 4  # steps generated after profiling stops, so generation never ends first


def batch_path(batch: int) -> Path:
    return OUT / "step5" / f"batch-{batch}.json"


def wait_for_trace(prefix: str, timeout: float = 600) -> Path:
    """The trace file of a profiling session, once the worker has finished writing it."""
    deadline, last = time.time() + timeout, -1
    while time.time() < deadline:
        path = profiling.find_trace(TRACES, prefix)
        if path is not None:
            size = path.stat().st_size
            if size == last and size > 0:
                return path
            last = size
        time.sleep(2)
    raise TimeoutError(f"no trace for {prefix} in {TRACES} after {timeout:.0f} s")


def profile_session(llm, batch: int, steps: int, prefix: str) -> dict:
    """Profile `steps` decode steps of one batch, after DELAY steps, and summarise the trace."""
    llm.start_profile(prefix, delay_iterations=DELAY, max_iterations=steps)
    timed_generate(
        llm, random_prompts(batch, seed=zlib.crc32(prefix.encode())), DELAY + steps + MARGIN
    )
    llm.stop_profile()  # the docs ask for it even after max_iterations stopped the profiler
    return profiling.summarize_trace(wait_for_trace(prefix))


def measure_step(llm, batch: int, repeats: int) -> float:
    """The decode step time in seconds over the same steps the profiled runs cover."""
    timed_generate(llm, random_prompts(batch, 6000), DELAY + N_SHORT)  # warm-up
    short, long = [], []
    for r in range(repeats):
        short.append(timed_generate(llm, random_prompts(batch, 7000 + r), DELAY + N_SHORT))
        long.append(timed_generate(llm, random_prompts(batch, 8000 + r), DELAY + N_LONG))
    return decode_step_seconds(
        statistics.median(short), statistics.median(long), DELAY + N_SHORT, DELAY + N_LONG
    )


def roofline_parts(batch: int, context: float, gpu) -> dict:
    """The least time each part could take on this GPU, from its bytes and FLOPs."""
    s = MODEL.shape
    hit = expected_experts_hit(batch, s.experts, s.top_k)
    peak = gpu.fp8_flops or gpu.bf16_flops
    parts = {
        # FP8 expert weights read once per step for every expert hit; 2 FLOPs per weight per token.
        "experts": (
            s.layers * hit * s.expert_params,
            2 * batch * s.top_k * s.expert_params * s.layers,
        ),
        # Every sequence's KV cache (bfloat16) read once; QK^T and the weighted sum of V.
        "attention": (
            batch * context * s.kv_bytes_per_token(),
            4 * batch * context * s.layers * s.heads * s.head_dim,
        ),
        # The routing kernels move activations, not weights: the top-k reads each token's
        # 128 bfloat16 router scores, and adding up the experts' outputs reads each token's 8
        # outputs and writes one (bfloat16, hidden wide). Sorting tokens by expert touches only
        # 8 ids per token, which is left out.
        "routing": (
            s.layers * batch * (s.experts + (s.top_k + 1) * s.hidden) * 2,
            s.layers * batch * s.top_k * s.hidden * 2,
        ),
        # The router's own matmul (counted in "other", since its kernel name doesn't say what
        # it is): its bfloat16 weights, 0.5 MB per layer.
        "router_gemm": (s.layers * s.router_params * 2, 2 * batch * s.layers * s.router_params),
    }
    out = {}
    for name, (nbytes, flops) in parts.items():
        out[name] = {
            "bytes": nbytes,
            "flops": flops,
            "roofline_us": max(nbytes / gpu.bandwidth, flops / peak) * 1e6,
        }
    out["whole_step"] = roofline_seconds(s, gpu, batch, context)
    out["experts_hit_uniform"] = hit
    return out


def run_batch(llm, batch: int, repeats: int, gpu, eager: bool) -> dict:
    measured = measure_step(llm, batch, repeats)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    short = profile_session(llm, batch, N_SHORT, f"b{batch}-short-{stamp}")
    long = profile_session(llm, batch, N_LONG, f"b{batch}-long-{stamp}")
    step = profiling.per_step(short, long, N_LONG - N_SHORT)
    context = PROMPT_LEN + DELAY + (N_SHORT + N_LONG) / 2
    out = {
        "batch": batch,
        "measured_step_s": measured,
        "breakdown": profiling.breakdown(step, measured * 1e6),
        "per_step": step,
        "top_kernels": profiling.top_kernels(step["kernels"]),
        "context_tokens": context,
        "cuda_graphs": not eager,
    }
    if gpu:
        out["roofline"] = roofline_parts(batch, context, gpu)
    return out


def reclassify(r: dict, nvidia_gpus: list[str]) -> dict:
    """Redo a batch's split and roofline from its saved kernel table (after changing the
    categories or the roofline), for the GPU the batch ran on."""
    r["breakdown"] = profiling.breakdown(r["per_step"], r["measured_step_s"] * 1e6)
    r["top_kernels"] = profiling.top_kernels(r["per_step"]["kernels"])
    gpu = gpu_specs(nvidia_gpus[0]) if nvidia_gpus else None
    if gpu:
        r["roofline"] = roofline_parts(r["batch"], r["context_tokens"], gpu)
    return r


def collect(batches, with_environment: bool = False):
    """Every batch's saved result (and, if asked, the environment it ran in), or None while
    one is missing."""
    rows = []
    for b in batches:
        path = batch_path(b)
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        rows.append(
            (record["result"], record["environment"]) if with_environment else record["result"]
        )
    return rows


def rewrite(path: Path, result: dict, environment: dict) -> None:
    """Write a result file again with the environment of the run that measured it: a
    reclassification only re-sorts saved numbers, so the GPU machine stays on record. The
    date and commit of the reclassification go into the result."""
    from flab import env_info

    now = env_info()
    result["reclassified"] = {"date": now["date"], "git_commit": now["git_commit"]}
    record = {"result": result, "environment": environment}
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(f"Wrote {path}")


def report(rows: list[dict]) -> None:
    head = f"{'batch':>5} {'step us':>8} {'attn':>7} {'experts':>8} {'routing':>8} {'other':>7}"
    print(f"\n{head} {'idle':>6} {'sum':>7}  checks")
    for r in rows:
        b = r["breakdown"]
        p = b["parts_us"]
        ok = "kernels " + ("ok" if b["kernels_match_step"] else "MISS")
        ok += ", kernels+idle " + ("ok" if b["kernels_plus_idle_match_step"] else "MISS")
        print(
            f"{r['batch']:>5} {b['measured_us']:>8.0f} {p['attention']:>7.0f} "
            f"{p['experts']:>8.0f} {p['routing']:>8.0f} {p['other']:>7.0f} "
            f"{b['idle_us']:>6.0f} {b['kernels_us']:>7.0f}  {ok}"
        )
    for r in rows:
        # Calls per step show whether the steps were counted right: the expert matmuls run
        # twice per layer in every decode step (gate and up together, then down).
        print(f"\nbatch {r['batch']}, the kernels that take the most time per step:")
        for t in r["top_kernels"][:6]:
            name = t["name"][:70]
            print(f"  {t['us']:>8.1f} us {t['calls']:>6.1f} calls  {t['category']:<9} {name}")
    for r in rows:
        if not r.get("roofline"):
            continue
        p, roof = r["breakdown"]["parts_us"], r["roofline"]
        shares = ", ".join(
            f"{name} {roof[name]['roofline_us'] / p[name]:.0%}" if p[name] > 0 else f"{name} -"
            for name in ("experts", "attention", "routing")
        )
        print(f"batch {r['batch']}: roofline time / measured time: {shares}")


def draw(rows: list[dict], path) -> None:
    from flab import plot

    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(7.5, 4.2))
    labels = [str(r["batch"]) for r in rows]
    bottom = [0.0] * len(rows)
    names = [*profiling.PARTS, "idle"]
    for color, name in zip(plot.COLORS, names, strict=False):
        values = [
            (r["breakdown"]["idle_us"] if name == "idle" else r["breakdown"]["parts_us"][name])
            / r["breakdown"]["measured_us"]
            for r in rows
        ]
        ax.bar(labels, values, bottom=bottom, color=color, label=name)
        bottom = [a + b for a, b in zip(bottom, values, strict=True)]
    ax.axhline(1.0, color=plot.INK_SECONDARY, linestyle="--", linewidth=1, label="measured step")
    ax.set_xlabel("batch size")
    ax.set_ylabel("share of the measured decode step")
    ax.set_title("Where a decode step of Qwen3-30B-A3B goes")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def finish(rows: list[dict], eager: bool, environment: dict | None = None) -> None:
    """Report, write step5_profile.json (with `environment`, the GPU run's, when
    reclassifying) and draw the figure."""
    report(rows)
    checks = {
        "kernels_match_step": all(r["breakdown"]["kernels_match_step"] for r in rows),
        "kernels_plus_idle_match_step": all(
            r["breakdown"]["kernels_plus_idle_match_step"] for r in rows
        ),
    }
    summary = {
        "step": "03-moe step5",
        "model": MODEL.repo,
        "revision": MODEL.revision,
        "checks": checks,
        "batches": [
            {k: r[k] for k in ("batch", "measured_step_s", "breakdown", "top_kernels")}
            | {"roofline": r.get("roofline")}
            for r in rows
        ],
        "categories": profiling.CATEGORIES,
        "settings": {"delay": DELAY, "n_short": N_SHORT, "n_long": N_LONG, "eager": eager},
    }
    if environment is None:
        print(f"Wrote {write_result(OUT / 'step5_profile.json', summary)}")
    else:
        rewrite(OUT / "step5_profile.json", summary, environment)
    draw(rows, OUT / "step5_profile.png")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    p.add_argument("--reclassify", action="store_true", help="redo the split from saved files")
    p.add_argument("--eager", action="store_true", help="turn CUDA graphs off")
    p.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    p.add_argument("--repeats", type=int, default=REPEATS)
    args = p.parse_args(argv)

    if args.reclassify:
        saved = collect(args.batches, with_environment=True)
        if saved is None:
            print("Some batch sizes have no result file yet.")
            return 1
        rows = []
        for r, env in saved:
            rows.append(reclassify(r, env["hardware"]["nvidia_gpus"]))
            rewrite(batch_path(r["batch"]), r, env)
        eager = not rows[0].get("cuda_graphs", True)
        finish(rows, eager, environment=saved[0][1])
        return 0
    todo = [b for b in args.batches if not batch_path(b).is_file()]
    print(
        f"{MODEL.repo}@{MODEL.revision[:7]}: batch sizes to profile: {todo or 'none'}; "
        f"{DELAY} steps skipped, then {N_SHORT} and {N_LONG} steps profiled."
    )
    print(f"nvcc for FlashInfer's FP8 GEMM: {find_nvcc() or 'MISSING (see serving.find_nvcc)'}")
    if args.plan:
        return 0
    if todo:
        require_nvcc()
        from flab.results import nvidia_gpus

        gpus = nvidia_gpus()
        gpu = gpu_specs(gpus[0]) if gpus else None
        TRACES.mkdir(parents=True, exist_ok=True)
        profiler = {
            "profiler": "torch",
            "torch_profiler_dir": str(TRACES.resolve()),  # vLLM requires an absolute path
            "torch_profiler_activities": ["CUDA"],  # GPU kernels only: less overhead
            "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False,
        }
        llm = make_llm(MODEL, max(args.batches), profiler_config=profiler, enforce_eager=args.eager)
        print(f"KV cache {kv_cache_tokens(llm)} tokens", flush=True)
        for b in todo:
            r = run_batch(llm, b, args.repeats, gpu, args.eager)
            write_result(batch_path(b), {"step": "03-moe step5"} | r)
            print(f"batch {b}: decode step {r['measured_step_s'] * 1e3:.2f} ms", flush=True)
    rows = collect(args.batches)
    if rows is None:
        print("Some batch sizes are missing; run this step again.")
        return 1
    finish(rows, args.eager)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
