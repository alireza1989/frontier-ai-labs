# Same as solution/tier2.py: nothing to write in this file.
"""Tier 2: serve a large MoE (MiniMax-M2.7 in FP8) on one node of 8 H100s with vLLM, with
tensor parallelism and with expert parallelism, compare their throughput and time per output
token, and measure with Nsight Systems what share of a decode step is communication.

Status: ran on 2 January 2027 on one node of 8 H100s (results/tier2_parallel.json,
results/tier2/); README.md says what the numbers show.

Run with ./run.sh tier2 on a Linux machine with 8 NVIDIA GPUs of 80 GB (an a3-highgpu-8g
for the lab's numbers). `./run.sh tier2 --plan` prints what it would run and works on a
laptop. FLAB_SMALL=1 runs the same code on two small GPUs with OLMoE-1B-7B, as a dry run,
writing to outputs/.

For each layout (parallel.DEFAULT_LAYOUTS: tp8, tp8-ep, dp8-ep), one after another:

1. Start `vllm serve` under Nsight Systems (nsys), which records nothing until vLLM's
   profiler is started. The server's log goes to outputs/work/tier2/<layout>.log.
2. Sweep the concurrency: for each C in parallel.CONCURRENCY, C requests at once, each a
   prompt of 128 random token ids and exactly 256 generated tokens (greedy, end-of-text
   ignored), streamed, three times after a short warm-up. Tokens per second is all tokens
   over the wall time; time per output token (TPOT) is each request's time from its first
   to its last token over the tokens after the first, the median over the batch.
3. Profile: 64 requests at once; when every one has its first token, POST /start_profile
   with max_iterations 24, so each GPU's worker calls cudaProfilerStart, marks each of the
   next 24 engine steps with an NVTX range, and calls cudaProfilerStop.
4. Stop the server; nsys writes its report. Export it to SQLite and split each GPU's decode
   steps into dispatch, combine, other communication, compute and idle time
   (parallel.gpu_steps).

Results: results/tier2/<layout>.json after each layout (a layout already measured is
skipped, so after a spot machine was taken back the same command carries on), then
results/tier2_parallel.json and results/tier2_parallel.png. The nsys reports and their SQLite
exports stay in outputs/work/tier2/ (they are large and hold local paths);
`./run.sh tier2 --reanalyze` redoes step 4 from them, on any machine.

What is checked: every request got exactly the tokens it asked for; the traced steps were
all decode steps with the profiled batch; and the traced step is within 15% of the TPOT the
sweep measured at the same concurrency without the profiler (tracing every kernel in CUDA
graphs adds some time).
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from flab import results_dir, write_result

from .parallel import (
    CONCURRENCY,
    DEFAULT_LAYOUTS,
    LAYOUTS,
    MAX_MODEL_LEN,
    MODEL,
    NODE_PRICE,
    OUT_LEN,
    PATH,
    PROFILE_CONCURRENCY,
    PROFILE_OUT_LEN,
    PROFILE_STEPS,
    PROMPT_LEN,
    REPEATS,
    completion_body,
    cost_per_million,
    gpu_steps,
    kv_cache_tokens,
    notable_lines,
    nsys_command,
    random_prompts,
    read_trace,
    request,
    run_batch,
    server_command,
    shares,
    startup_lines,
    summarize_batch,
)

OUT = results_dir(__package__)
WORK = Path("outputs/work/tier2")
HOST, PORT = "127.0.0.1", 8123
STARTUP_TIMEOUT_S = 2400  # the first start compiles kernels; 230 GB of weights load too
NSYS_VERSION = "2026.5.2"  # the version labs/01-gpu/tier1/install_nsys.sh installs
STEP_TOLERANCE = 0.15


def layout_path(name: str) -> Path:
    return OUT / "tier2" / f"{name}.json"


def find_nsys() -> str | None:
    """$FLAB_NSYS, then the pinned version lab 01's script installs, then PATH."""
    if os.environ.get("FLAB_NSYS"):
        return os.environ["FLAB_NSYS"]
    pinned = sorted(glob.glob(f"/opt/nvidia/nsight-systems/{NSYS_VERSION}*/*/nsys"))
    return pinned[-1] if pinned else shutil.which("nsys")


def vllm_binary() -> str:
    """The `vllm` command of the environment this step runs in."""
    here = Path(sys.executable).parent / "vllm"
    return str(here) if here.exists() else "vllm"


# ---------------------------------------------------------------------------------------
# The server


def start_server(name: str, nsys: str | None) -> tuple[subprocess.Popen, Path, Path | None]:
    WORK.mkdir(parents=True, exist_ok=True)
    cmd = server_command(MODEL, LAYOUTS[name], PORT)
    cmd[0] = vllm_binary()
    report = None
    if nsys:
        report = (WORK / name).resolve()
        for old in WORK.glob(f"{name}*.nsys-rep"):
            old.unlink()
        cmd = nsys_command(nsys, report) + cmd
    log_path = WORK / f"{name}.log"
    env = os.environ | {"VLLM_USE_RUST_FRONTEND": "0"}
    with open(log_path, "w") as log:
        # Its own process group, so stopping it reaches nsys, the server and its workers.
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
    print(f"{name}: started {' '.join(cmd[-len(LAYOUTS[name]) :])} (log {log_path})", flush=True)
    return proc, log_path, report


async def wait_ready(proc: subprocess.Popen, log_path: Path) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < STARTUP_TIMEOUT_S:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
            raise RuntimeError(f"the server stopped with code {proc.returncode}:\n{tail}")
        try:
            status, _ = await request(HOST, PORT, "GET", "/v1/models")
            if status == 200:
                return time.perf_counter() - started
        except OSError:
            pass
        await asyncio.sleep(5)
    raise TimeoutError(f"the server was not up after {STARTUP_TIMEOUT_S} s")


def stop_server(proc: subprocess.Popen, timeout: float = 600) -> None:
    """Ctrl-C to the whole group: the server shuts down and nsys writes its report (which
    can take minutes for a large trace). Kill whatever is left after `timeout` seconds."""
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            print("  the server did not stop in time; killing it", flush=True)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    wait_gpus_free()


def wait_gpus_free(timeout: float = 180) -> None:
    """Wait until no GPU holds more than 1 GiB, so the next layout gets all the memory."""
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        ).stdout.split()
        if all(int(x) < 1024 for x in out):
            return
        time.sleep(5)
    print("  warning: GPU memory was still in use after the server stopped", flush=True)


# ---------------------------------------------------------------------------------------
# Measuring


async def timed_batch(concurrency: int, out_len: int, seed: int) -> dict:
    prompts = random_prompts(concurrency, PROMPT_LEN, MODEL.token_range, seed)
    bodies = [completion_body(MODEL, p, out_len) for p in prompts]
    records, wall = await run_batch(HOST, PORT, bodies)
    tokens = {r["tokens"] for r in records}
    if tokens != {out_len}:
        raise RuntimeError(f"asked for {out_len} tokens per request, got {sorted(tokens)}")
    return summarize_batch(records, wall) | {
        "wall_s": wall,
        "pieces_per_request": statistics.median(r["pieces"] for r in records),
    }


async def sweep(rows: list[dict], save) -> None:
    done = {r["concurrency"] for r in rows}
    await timed_batch(8, 16, seed=1)  # warm-up
    for c in CONCURRENCY:
        if c in done:
            continue
        # A warm-up at this batch size: Triton compiles some kernels the first time it sees
        # a new number of tokens per expert (vLLM's log warns of it), which is not a step.
        await timed_batch(c, OUT_LEN // 4, seed=10_000 + c)
        runs = [await timed_batch(c, OUT_LEN, seed=1000 * c + r) for r in range(REPEATS)]
        row = {"concurrency": c, "runs": runs}
        for key in ("tokens_per_s", "tpot_s", "ttft_s"):
            row[key] = statistics.median(run[key] for run in runs)
        row["cost_per_million_usd"] = cost_per_million(row["tokens_per_s"])
        rows.append(row)
        rows.sort(key=lambda r: r["concurrency"])
        print(
            f"  concurrency {c:>3}: {row['tokens_per_s']:>9,.0f} tokens/s, TPOT "
            f"{row['tpot_s'] * 1e3:6.2f} ms, TTFT {row['ttft_s'] * 1e3:7.1f} ms",
            flush=True,
        )
        save()


async def profiled_batch() -> dict:
    """The profiled run: start the profiler once every request is decoding."""
    prompts = random_prompts(PROFILE_CONCURRENCY, PROMPT_LEN, MODEL.token_range, seed=7)
    bodies = [completion_body(MODEL, p, PROFILE_OUT_LEN) for p in prompts]
    answers = []

    async def start():
        answers.append(
            await request(HOST, PORT, "POST", "/start_profile", {"max_iterations": PROFILE_STEPS})
        )

    records, wall = await run_batch(HOST, PORT, bodies, on_all_first=start)
    status, _ = await request(HOST, PORT, "POST", "/stop_profile")
    if not answers or answers[0][0] != 200 or status != 200:
        raise RuntimeError(f"the profiler endpoints answered {answers} and {status}")
    return summarize_batch(records, wall)


def export_sqlite(nsys: str, name: str) -> Path | None:
    """The newest report nsys wrote for this layout, exported to SQLite. With
    --capture-range-end repeat, nsys numbers the reports of successive capture ranges."""
    reports = sorted(WORK.glob(f"{name}*.nsys-rep"), key=lambda p: p.stat().st_mtime)
    if not reports:
        return None
    sqlite = WORK / f"{name}.sqlite"
    subprocess.run(
        [
            nsys,
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "--output",
            str(sqlite),
            str(reports[-1]),
        ],
        check=True,
    )
    return sqlite


def analyze(name: str, sqlite: Path, measured_tpot_s: float | None) -> dict:
    """Each GPU's decode steps from the trace, split by role, and the checks on them.

    The first traced step is left out: it holds the start of the profiler, and its
    communication kernels ran far longer than in the steps after it (on tp8's GPU 0, 6.78 ms
    against about 1.95 ms)."""
    all2all = name.startswith("dp")
    gpus = {}
    batch_per_gpu = []
    decode_only = True
    one_stream = True
    for device, trace in read_trace(sqlite).items():
        starts, names = trace["step_starts"][1:], trace["step_names"][1:]
        if len(starts) < 3:
            continue
        g = gpu_steps(trace["kernels"], starts, all2all)
        decode_only &= all(ctx == 0 for ctx, _, _, _ in names)
        one_stream &= trace["streams"] == 1
        batch_per_gpu.append({gen for _, _, gen, _ in names[:-1]})  # the steps measured
        top = sorted(g["kernels"].items(), key=lambda kv: -kv[1]["us"])
        gpus[str(device)] = {
            "steps": g["steps"],
            "streams": trace["streams"],
            "span_us": g["span_us"],
            "us": g["us"],
            "stream_us": g["stream_us"],
            "idle_us": g["idle_us"],
            "shares": shares(g),
            "top_kernels": [{"name": k, "role": r} | v for (k, r), v in top[:15]],
            "comm_kernels": [{"name": k, "role": r} | v for (k, r), v in top if r != "compute"],
        }
        if len(gpus) == 1:  # every kernel of the first GPU, for reading later
            gpus[str(device)]["all_kernels"] = [{"name": k, "role": r} | v for (k, r), v in top]
    if not gpus:
        raise RuntimeError(f"no GPU in {sqlite} has two traced steps")
    # With tensor parallelism every GPU sees the whole batch in every step; with data
    # parallelism each sees its own share, the same in every step, and the shares add up to
    # the batch.
    steady = all(len(b) == 1 for b in batch_per_gpu)
    sizes = [next(iter(b)) for b in batch_per_gpu] if steady else []
    if not steady:
        batch = None
    elif all2all:
        batch = sum(sizes)
    else:
        batch = sizes[0] if len(set(sizes)) == 1 else None
    span = statistics.median(g["span_us"] for g in gpus.values())
    median_share = {
        key: statistics.median(g["shares"][key] for g in gpus.values())
        for key in next(iter(gpus.values()))["shares"]
    }
    checks = {
        "decode_steps_only": decode_only,
        "one_stream_per_gpu": one_stream,
        "batch_in_trace": batch,
        "batch_matches": batch == PROFILE_CONCURRENCY,
    }
    if measured_tpot_s:
        checks["trace_step_over_measured_tpot"] = span / 1e6 / measured_tpot_s
        checks["trace_step_matches"] = abs(span / 1e6 / measured_tpot_s - 1) <= STEP_TOLERANCE

    def share_range(key):
        return [
            min(g["shares"][key] for g in gpus.values()),
            max(g["shares"][key] for g in gpus.values()),
        ]

    return {
        "first_step_left_out": True,
        "gpus": gpus,
        "median_span_us": span,
        "median_shares": median_share,
        "communication_share_range": share_range("communication"),
        "stream_communication_share_range": share_range("stream_communication"),
        "checks": checks,
    }


# ---------------------------------------------------------------------------------------
# One layout, then the summary


def run_layout(name: str, nsys: str | None) -> None:
    path = layout_path(name)
    saved = json.loads(path.read_text())["result"] if path.is_file() else {}
    if saved.get("complete"):
        print(f"{name}: measured already, skipping")
        return
    state = {
        "step": "03-moe tier2",
        "layout": name,
        "flags": LAYOUTS[name],
        "model": MODEL.repo,
        "revision": MODEL.revision,
        "rows": saved.get("rows", []),
        "complete": False,
        "settings": settings(),
    }

    def save():
        write_result(path, state)

    proc, log_path, report = start_server(name, nsys)
    try:
        state["startup_s"] = asyncio.run(wait_ready(proc, log_path))
        log = log_path.read_text(errors="replace")
        state["kv_cache_tokens"] = kv_cache_tokens(log)
        print(f"{name}: up after {state['startup_s']:.0f} s, KV cache {state['kv_cache_tokens']}")
        asyncio.run(sweep(state["rows"], save))
        if nsys:
            state["profiled_batch"] = asyncio.run(profiled_batch())
    finally:
        stop_server(proc)
    state["log_lines"] = notable_lines(log_path.read_text(errors="replace"))
    state["startup_lines"] = startup_lines(log_path.read_text(errors="replace"))
    if nsys:
        sqlite = export_sqlite(nsys, name)
        if sqlite is None:
            raise RuntimeError(f"nsys wrote no report for {name} (see {log_path})")
        state["trace"] = analyze(name, sqlite, sweep_tpot(state["rows"]))
        state["nsys_version"] = nsys_version(nsys)
        print_trace(name, state["trace"])
    state["complete"] = True
    save()
    print(f"Wrote {path}")


def write_keeping_environment(path: Path, result: dict, measured: dict) -> None:
    """Write `result` to `path` with the environment of `measured` (a result file written
    where the numbers were measured), and this machine's under "analysis_environment".
    flab.write_result records the machine it runs on, so a re-analysis on a laptop would
    otherwise replace the GPU machine's record with the laptop's."""
    write_result(path, result)
    record = json.loads(path.read_text())
    record["analysis_environment"] = record["environment"]
    record["environment"] = measured["environment"]
    # other notes on the measured file (not an older analysis_environment) stay too
    for key, value in measured.items():
        if key not in ("result", "environment", "analysis_environment"):
            record[key] = value
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")


def sweep_tpot(rows: list[dict]) -> float | None:
    """The TPOT the sweep measured, without the profiler, at the profiled batch's
    concurrency. (The profiled batch's own TPOT includes starting and stopping the
    profiler, which takes far longer than a step.)"""
    row = next((r for r in rows if r["concurrency"] == PROFILE_CONCURRENCY), None)
    return row["tpot_s"] if row else None


def nsys_version(nsys: str) -> str:
    return subprocess.run([nsys, "--version"], capture_output=True, text=True).stdout.strip()


def settings() -> dict:
    return {
        "prompt_len": PROMPT_LEN,
        "out_len": OUT_LEN,
        "concurrency": list(CONCURRENCY),
        "repeats": REPEATS,
        "profile": {
            "concurrency": PROFILE_CONCURRENCY,
            "out_len": PROFILE_OUT_LEN,
            "steps": PROFILE_STEPS,
        },
        "engine": f"vllm serve, max_model_len {MAX_MODEL_LEN}, prefix caching off, seed 0, "
        "greedy, ignore_eos; everything else vLLM's default",
        "node_price_per_hour_usd": NODE_PRICE,
    }


def print_trace(name: str, trace: dict) -> None:
    s = trace["median_shares"]
    lo, hi = trace["stream_communication_share_range"]
    print(
        f"{name}: traced decode step {trace['median_span_us'] / 1e3:.2f} ms; in stream order "
        f"dispatch {s['stream_dispatch']:.1%}, combine {s['stream_combine']:.1%}, other "
        f"communication {s['stream_other_comm']:.1%}, compute {s['stream_compute']:.1%}, idle "
        f"{s['idle']:.1%} (communication {lo:.1%} to {hi:.1%} across GPUs; kernel time "
        f"{s['communication']:.1%})"
    )
    for key, ok in trace["checks"].items():
        print(f"  {key}: {ok}")


def summarize(wanted: list[str]) -> dict | None:
    """Every measured layout (the ones asked for first), or None while one asked for is
    neither measured nor failed."""
    layouts, failed = {}, {}
    for name in [*wanted, *(n for n in LAYOUTS if n not in wanted)]:
        path = layout_path(name)
        r = json.loads(path.read_text())["result"] if path.is_file() else {}
        if r.get("complete"):
            layouts[name] = r
        elif r.get("failed"):
            failed[name] = r["error"]
        elif name in wanted:
            return None
    if not layouts:
        return None
    table = []
    for c in CONCURRENCY:
        row = {"concurrency": c}
        for name, r in layouts.items():
            m = next((x for x in r["rows"] if x["concurrency"] == c), None)
            if m:
                row[name] = {k: m[k] for k in ("tokens_per_s", "tpot_s", "ttft_s")}
        table.append(row)
    comm = {
        name: {
            "median_span_us": r["trace"]["median_span_us"],
            "median_shares": r["trace"]["median_shares"],
            "communication_share_range": r["trace"]["communication_share_range"],
            "stream_communication_share_range": r["trace"]["stream_communication_share_range"],
            "checks": r["trace"]["checks"],
        }
        for name, r in layouts.items()
        if "trace" in r
    }
    return {
        "step": "03-moe tier2",
        "model": MODEL.repo,
        "revision": MODEL.revision,
        "layouts": {n: r["flags"] for n, r in layouts.items()},
        "startup_s": {n: r["startup_s"] for n, r in layouts.items()},
        "kv_cache_tokens": {n: r["kv_cache_tokens"] for n, r in layouts.items()},
        "by_concurrency": table,
        "failed_layouts": failed,
        "communication_at_profiled_batch": comm,
        "settings": settings(),
    }


def draw(summary: dict, path: Path) -> None:
    from flab import plot

    plot.use_style()
    fig, (a, b, c) = plot.plt.subplots(1, 3, figsize=(15, 4.2))
    names = list(summary["layouts"])
    for color, name in zip(plot.COLORS, names, strict=False):
        rows = [r for r in summary["by_concurrency"] if name in r]
        xs = [r["concurrency"] for r in rows]
        a.plot(xs, [r[name]["tokens_per_s"] for r in rows], marker="o", color=color, label=name)
        b.plot(xs, [r[name]["tpot_s"] * 1e3 for r in rows], marker="o", color=color, label=name)
    ticks = [r["concurrency"] for r in summary["by_concurrency"]]
    for ax in (a, b):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("concurrent requests")
    a.set_yscale("log")
    a.set_ylabel("generated tokens per second, whole node")
    a.set_title("Throughput")
    a.legend()
    b.set_ylabel("time per output token, ms (median request)")
    b.set_title("Time per output token")
    # Two bars per layout, each stacked by role: the communication kernels' own start-to-end
    # time, which counts time they overlap other kernels, and their time in stream order,
    # which doesn't (parallel.stream_order).
    comm = summary["communication_at_profiled_batch"]
    names = list(comm)
    parts = [("dispatch", "dispatch"), ("combine", "combine"), ("other_comm", "other comm.")]
    width, top = 0.36, 0.0
    for k, (prefix, hatch, _what) in enumerate(
        [("", "//", "kernel time"), ("stream_", "", "stream order")]
    ):
        bottoms = [0.0] * len(names)
        xs = [j + (k - 0.5) * width for j in range(len(names))]
        for color, (key, label) in zip(plot.COLORS, parts, strict=False):
            ms = [
                comm[n]["median_span_us"] * comm[n]["median_shares"][prefix + key] / 1e3
                for n in names
            ]
            c.bar(
                xs,
                ms,
                width=width,
                bottom=bottoms,
                color=color,
                hatch=hatch,
                edgecolor="white",
                label=label if k == 0 else None,
            )
            bottoms = [x + y for x, y in zip(bottoms, ms, strict=True)]
            top = max(top, *bottoms)
    from matplotlib.patches import Patch

    handles, _ = c.get_legend_handles_labels()
    handles += [
        Patch(facecolor="lightgray", hatch="//", edgecolor="white", label="kernel time"),
        Patch(facecolor="lightgray", label="stream order"),
    ]
    c.legend(handles=handles, fontsize=8, ncols=2)
    c.set_ylim(0, top * 1.45)
    c.set_xticks(range(len(names)))
    c.set_xticklabels([f"{n}\n(step {comm[n]['median_span_us'] / 1e3:.1f} ms)" for n in names])
    c.set_ylabel("ms per decode step (median across the 8 GPUs)")
    c.set_title(
        f"Communication in one decode step, {summary['settings']['profile']['concurrency']} "
        "requests"
    )
    fig.tight_layout()
    print(f"Wrote {plot.save(fig, path)}")


def download() -> None:
    """Download the model once before any layout starts, so the startup times don't include
    it, and record how long it took. vLLM then finds it in the Hugging Face cache."""
    from huggingface_hub import snapshot_download

    path = OUT / "tier2" / "download.json"
    started = time.perf_counter()
    folder = Path(snapshot_download(MODEL.repo, revision=MODEL.revision, max_workers=16))
    seconds = time.perf_counter() - started
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    print(f"{MODEL.repo}: {size / 1e9:.1f} GB in {seconds:.0f} s ({size / seconds / 1e9:.2f} GB/s)")
    if not path.is_file():  # the first download's time; a rerun finds the files in the cache
        write_result(
            path,
            {
                "step": "03-moe tier2",
                "model": MODEL.repo,
                "revision": MODEL.revision,
                "bytes": size,
                "seconds": seconds,
                "cache_in_ram": os.environ.get("HF_HUB_CACHE", "").startswith("/dev/shm"),
            },
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    p.add_argument("--layouts", nargs="+", choices=list(LAYOUTS), default=DEFAULT_LAYOUTS)
    p.add_argument("--no-nsys", action="store_true", help="measure without tracing")
    p.add_argument(
        "--reanalyze",
        action="store_true",
        help="split the saved traces in outputs/work/tier2/ again and rewrite the summary",
    )
    p.add_argument("--download", action="store_true", help="download the model, then stop")
    args = p.parse_args(argv)
    if args.download:
        download()
        return 0
    nsys = None if args.no_nsys else find_nsys()
    print(f"Model: {MODEL.repo}@{MODEL.revision[:7]} on {MODEL.gpus} GPUs")
    for name in args.layouts:
        print(f"  {name}: vllm serve ... {' '.join(LAYOUTS[name])}")
    print(f"nsys: {nsys or 'not found (./run.sh tier2 installs it first)'}")
    print(f"Settings: {json.dumps(settings())}")
    if args.plan:
        return 0
    if args.reanalyze:
        for name in args.layouts:
            sqlite, path = WORK / f"{name}.sqlite", layout_path(name)
            if sqlite.is_file() and path.is_file():
                record = json.loads(path.read_text())["result"]
                record["trace"] = analyze(name, sqlite, sweep_tpot(record["rows"]))
                log = WORK / f"{name}.log"
                if log.is_file():
                    record["log_lines"] = notable_lines(log.read_text(errors="replace"))
                    record["startup_lines"] = startup_lines(log.read_text(errors="replace"))
                print_trace(name, record["trace"])
                write_keeping_environment(path, record, json.loads(path.read_text()))
    else:
        if not args.no_nsys and not nsys:
            print("nsys is missing; install it or pass --no-nsys")
            return 1
        for name in args.layouts:
            try:
                run_layout(name, nsys)
            except (RuntimeError, TimeoutError) as e:
                # Record it and go on to the next layout: the machine costs the same either way.
                print(f"{name} FAILED: {e}", flush=True)
                write_result(
                    layout_path(name),
                    {
                        "step": "03-moe tier2",
                        "layout": name,
                        "flags": LAYOUTS[name],
                        "failed": True,
                        "error": PATH.sub("<path>", str(e))[-4000:],
                    },
                )
    summary = summarize(args.layouts)
    if summary is None:
        print("A layout is not measured yet; run this step again to finish it.")
        return 1
    path = OUT / "tier2_parallel.json"
    if args.reanalyze:
        # the summary's numbers were measured where the first layout's file says
        first = layout_path(next(iter(summary["layouts"])))
        measured = json.loads(first.read_text())["environment"]
        write_keeping_environment(path, summary, {"environment": measured})
    else:
        write_result(path, summary)
    print(f"Wrote {path}")
    draw(summary, OUT / "tier2_parallel.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
