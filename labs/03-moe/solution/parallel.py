"""Tier 2: one large MoE served with vLLM on the 8 GPUs of one node, laid out three ways, and
what each layout costs in throughput, time per output token and communication.

The model is MiniMax-M2.7 in its own FP8 checkpoint (MODEL). The brief names MiniMax M3 at
"about 230 GB"; M3 is 427B parameters, and its only 8-bit checkpoint is MXFP8 (444 GB),
a format the H100 has no tensor cores for. 230 GB is the size of MiniMax's M2 series, and
M2.7 is its latest release: 229.5B parameters (about 10B per token), block-FP8 like Tier 1's
Qwen3 checkpoints, 230 GB on disk. NOTES.md has the details.

The three layouts of the same 8 GPUs (vLLM's flags in LAYOUTS):

- tp8, tensor parallelism: every weight matrix is cut in 8, the experts too (each GPU holds
  an eighth of every expert's intermediate width). Each layer ends its attention and its MoE
  with an all-reduce that adds up the 8 partial results.
- tp8-ep, tensor parallelism with expert parallelism: attention as in tp8, but each GPU holds
  32 of the 256 experts whole. Every GPU already has every token after attention's
  all-reduce, so there is no dispatch: each GPU runs its own experts on the tokens routed to
  them, and an all-reduce adds up the 8 GPUs' outputs. That all-reduce is the combine.
- dp8-ep, data parallelism for attention with expert parallelism: each GPU serves its own
  requests with a full copy of the attention weights, and holds 32 experts. Before the
  experts, an all-gather gives every GPU every GPU's tokens (the dispatch); after them, a
  reduce-scatter adds up the outputs and sends each GPU back its own tokens' sum (the
  combine). On an H100 node vLLM 0.36.0 does dispatch and combine this way by default (the
  "allgather_reducescatter" backend; `_resolve_all2all_backend` in vllm/config/parallel.py).

The benchmark client (stream_completion, run_batch) talks to vLLM's OpenAI-compatible server
over plain HTTP with the standard library, so it runs and is tested on a laptop against a
fake server. The trace analysis reads the tables `nsys export --type sqlite` writes.

vLLM's behaviour was read in its source at v0.36.0, the pinned version
(https://github.com/vllm-project/vllm/tree/v0.36.0): the layouts in
vllm/model_executor/layers/fused_moe/config.py (FusedMoEParallelConfig.make: with expert
parallelism and one data-parallel rank, no all2all kernels run), dispatch and combine in
vllm/distributed/device_communicators/all2all.py (AgRsAll2AllManager) and pynccl.py, the
profiler hooks in vllm/profiler/wrapper.py and vllm/v1/worker/gpu_worker.py, and the request
fields in vllm/entrypoints/openai/completion/protocol.py.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sqlite3
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from .profiling import classify

SMALL = os.environ.get("FLAB_SMALL") == "1"


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str  # the commit I read
    gpus: int  # the GPUs each layout uses
    token_range: tuple[int, int]  # random prompt ids are drawn from here (no special tokens)
    layers: int
    experts: int
    top_k: int
    hidden: int


# MiniMax-M2.7, read on the Hub on 1 January 2027 (config.json at this commit): 62 layers,
# each with 256 experts of which 8 run per token, hidden size 3,072, expert width 1,536,
# 48 query heads and 8 KV heads of 128. Its special tokens start at id 200,000.
MINIMAX = Model(
    repo="MiniMaxAI/MiniMax-M2.7",
    revision="0a6536713b0b03f3be97494e5cf8d22f668a3164",
    gpus=8,
    token_range=(100, 150_000),
    layers=62,
    experts=256,
    top_k=8,
    hidden=3072,
)
# For a dry run on a machine with two small GPUs (FLAB_SMALL=1): OLMoE-1B-7B, the model of
# steps 2 and 7, in bfloat16. 16 layers of 64 experts, 8 per token; vocabulary of 50,304.
OLMOE = Model(
    repo="allenai/OLMoE-1B-7B-0924",
    revision="6d84c48581ece794365f2b8e9cfb043c68ade9c5",
    gpus=2,
    token_range=(100, 50_000),
    layers=16,
    experts=64,
    top_k=8,
    hidden=2048,
)
MODEL = OLMOE if SMALL else MINIMAX


def layouts(gpus: int) -> dict[str, list[str]]:
    """The vLLM flags of each layout, for a node of `gpus` GPUs: the three of the whole node,
    then tensor parallelism with and without expert parallelism on half of it (vLLM takes
    the first GPUs), for when a whole-node layout can't run."""
    n, half = str(gpus), str(gpus // 2)
    return {
        f"tp{n}": ["--tensor-parallel-size", n],
        f"tp{n}-ep": ["--tensor-parallel-size", n, "--enable-expert-parallel"],
        f"dp{n}-ep": ["--data-parallel-size", n, "--enable-expert-parallel"],
        f"tp{half}": ["--tensor-parallel-size", half],
        f"tp{half}-ep": ["--tensor-parallel-size", half, "--enable-expert-parallel"],
    }


LAYOUTS = layouts(MODEL.gpus)
DEFAULT_LAYOUTS = list(LAYOUTS)[:3]

# Each request: a prompt of random token ids, then exactly OUT_LEN generated tokens (greedy,
# end-of-text ignored). All requests of a batch go in at once, as in step 4.
PROMPT_LEN = 128
OUT_LEN = 64 if SMALL else 256
CONCURRENCY = (1, 8) if SMALL else (1, 8, 32, 64, 128, 256)
REPEATS = 1 if SMALL else 3
MAX_MODEL_LEN = 1024
# The profiled batch: PROFILE_CONCURRENCY requests of PROFILE_OUT_LEN tokens. Once every
# request has its first token (so every step is a decode step), the profiler records
# PROFILE_STEPS engine steps.
PROFILE_CONCURRENCY = 8 if SMALL else 64
PROFILE_OUT_LEN = 96 if SMALL else 320
PROFILE_STEPS = 12 if SMALL else 24

# The node's price per hour, for the cost per million tokens: Google Cloud's spot price for
# a3-highgpu-8g (8 H100s) in us-central1, from gpu/README.md. Set FLAB_NODE_PRICE to what
# you paid.
NODE_PRICE = float(os.environ.get("FLAB_NODE_PRICE", "52.70"))


def server_command(model: Model, layout: list[str], port: int) -> list[str]:
    """`vllm serve` for one layout: the sweep's longest requests fit, no prefix caching
    (every prompt is new anyway), seed 0, and the profiler hooks set to CUDA's profiler API,
    which Nsight Systems' --capture-range=cudaProfilerApi listens to. Everything else is
    vLLM's default."""
    return [
        "vllm",
        "serve",
        model.repo,
        "--revision",
        model.revision,
        "--tokenizer-revision",
        model.revision,
        "--port",
        str(port),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(max(max(CONCURRENCY), PROFILE_CONCURRENCY)),
        "--no-enable-prefix-caching",
        "--seed",
        "0",
        "--profiler-config",
        json.dumps({"profiler": "cuda"}),
        *layout,
    ]


def nsys_command(nsys: str, report: Path) -> list[str]:
    """Nsight Systems around the server, as vLLM's profiling guide runs it
    (docs/contributing/profiling.md at v0.36.0): follow the worker processes vLLM starts,
    trace each kernel inside a CUDA graph, and record only between the profiler's start and
    stop. CPU sampling and context switches are off; they need extra permissions and aren't
    used here."""
    return [
        nsys,
        "profile",
        "--trace",
        "cuda,nvtx",
        "--sample",
        "none",
        "--cpuctxsw",
        "none",
        "--trace-fork-before-exec",
        "true",
        "--cuda-graph-trace",
        "node",
        "--capture-range",
        "cudaProfilerApi",
        "--capture-range-end",
        "repeat",
        "--force-overwrite",
        "true",
        "--output",
        str(report),
    ]


# ---------------------------------------------------------------------------------------
# The benchmark client


def random_prompts(n: int, length: int, token_range: tuple[int, int], seed: int) -> list[list]:
    rng = random.Random(seed)
    lo, hi = token_range
    return [[rng.randrange(lo, hi) for _ in range(length)] for _ in range(n)]


def completion_body(model: Model, prompt: list[int], out_len: int) -> dict:
    """One streamed request for exactly out_len tokens, greedy, with the token count at the
    end (stream_options.include_usage)."""
    return {
        "model": model.repo,
        "prompt": prompt,
        "max_tokens": out_len,
        "min_tokens": out_len,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def _read_head(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return status, headers


async def _body_parts(reader: asyncio.StreamReader, headers: dict[str, str]):
    """The body as it arrives: chunk by chunk if the server sends it chunked (what vLLM's
    server does for a stream), otherwise read to the end."""
    if "chunked" not in headers.get("transfer-encoding", ""):
        if "content-length" in headers:
            yield await reader.readexactly(int(headers["content-length"]))
            return
        while data := await reader.read(65536):
            yield data
        return
    while True:
        size = int((await reader.readline()).split(b";")[0].strip(), 16)
        if size == 0:
            await reader.readline()
            return
        data = await reader.readexactly(size)
        await reader.readexactly(2)
        yield data


async def request(host: str, port: int, method: str, path: str, body: dict | None = None):
    """One plain HTTP request; returns (status, body bytes)."""
    reader, writer = await asyncio.open_connection(host, port)
    try:
        payload = json.dumps(body).encode() if body is not None else b""
        writer.write(
            f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
            + payload
        )
        await writer.drain()
        status, headers = await _read_head(reader)
        data = b"".join([part async for part in _body_parts(reader, headers)])
        return status, data
    finally:
        writer.close()


async def stream_completion(host: str, port: int, body: dict, on_first=None) -> dict:
    """Send one streamed completion request and time it.

    Returns t_sent (when the request went out), t_first and t_last (when the first and the
    last piece of text arrived), pieces (how many server-sent events carried text) and
    tokens (the completion tokens the server counted, from the usage at the end). Times are
    time.perf_counter() seconds. on_first, if given, is called once when the first text
    arrives.
    """
    reader, writer = await asyncio.open_connection(host, port)
    try:
        payload = json.dumps(body).encode()
        writer.write(
            f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
            + payload
        )
        t_sent = time.perf_counter()
        await writer.drain()
        status, headers = await _read_head(reader)
        if status != 200:
            data = b"".join([part async for part in _body_parts(reader, headers)])
            raise RuntimeError(f"HTTP {status}: {data[:500].decode(errors='replace')}")
        t_first = t_last = None
        pieces, usage, buffer = 0, None, b""
        async for part in _body_parts(reader, headers):
            now = time.perf_counter()
            buffer += part
            while b"\n\n" in buffer:
                event, buffer = buffer.split(b"\n\n", 1)
                for line in event.splitlines():
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    msg = json.loads(data)
                    if msg.get("usage"):
                        usage = msg["usage"]
                    if any(c.get("text") for c in msg.get("choices") or []):
                        pieces += 1
                        t_last = now
                        if t_first is None:
                            t_first = now
                            if on_first is not None:
                                on_first()
        if t_first is None or usage is None:
            raise RuntimeError("the stream ended without text or without a token count")
        return {
            "t_sent": t_sent,
            "t_first": t_first,
            "t_last": t_last,
            "pieces": pieces,
            "tokens": usage["completion_tokens"],
        }
    finally:
        writer.close()


async def run_batch(
    host: str, port: int, bodies: list[dict], on_all_first=None
) -> tuple[list[dict], float]:
    """Send every request at once and wait for all of them. Returns each request's timings
    and the seconds from the first send to the last token. on_all_first, if given, is
    awaited once every request has its first token (the profiled run starts the profiler
    there, so it records decode steps only)."""
    left = len(bodies)
    all_first = asyncio.Event()

    def first():
        nonlocal left
        left -= 1
        if left == 0:
            all_first.set()

    started = time.perf_counter()
    tasks = [asyncio.ensure_future(stream_completion(host, port, b, first)) for b in bodies]
    if on_all_first is not None:
        waiter = asyncio.ensure_future(all_first.wait())
        done, _ = await asyncio.wait([waiter, *tasks], return_when=asyncio.FIRST_COMPLETED)
        if waiter in done:
            await on_all_first()
        else:
            waiter.cancel()
    records = await asyncio.gather(*tasks)
    return records, max(r["t_last"] for r in records) - started


def summarize_batch(records: list[dict], wall_s: float) -> dict:
    """The numbers of one timed batch.

    - tokens_per_s: all completion tokens divided by wall_s, the seconds from the first
      request sent to the last token received (prefill included).
    - tpot_s: time per output token of one request, (t_last - t_first) / (tokens - 1): the
      time between its first and last token, spread over the tokens after the first. This is
      the decode step as one user sees it. The median over the batch, and the largest.
    - ttft_s: time to first token, t_first - t_sent; the median and the largest.
    """
    # BEGIN SOLUTION
    tokens = sum(r["tokens"] for r in records)
    tpots = [(r["t_last"] - r["t_first"]) / (r["tokens"] - 1) for r in records if r["tokens"] > 1]
    ttfts = [r["t_first"] - r["t_sent"] for r in records]
    return {
        "tokens_per_s": tokens / wall_s,
        "tpot_s": statistics.median(tpots),
        "tpot_max_s": max(tpots),
        "ttft_s": statistics.median(ttfts),
        "ttft_max_s": max(ttfts),
    }
    # END SOLUTION


def cost_per_million(tokens_per_s: float, price_per_hour: float = NODE_PRICE) -> float:
    return price_per_hour / (tokens_per_s * 3600) * 1e6


# ---------------------------------------------------------------------------------------
# Reading the server's log

KV_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
# Lines worth keeping from the log: which MoE kernels and which all2all backend vLLM chose,
# and how it sharded the FP8 blocks. Paths are cut out before they are saved.
LOG_KEEP = re.compile(
    r"(?i)(all2all|all-reduce backends|moe backend|moe kernel|moe config|backends selected"
    r"|\b(moe|linear)\s+\|\s+\d+\s+\||expert parallelism is enabled|block scales"
    r"|complete checkpoint blocks|deepgemm)"
)
PATH = re.compile(r"(/[\w.\-]+){2,}")
PROGRESS = re.compile(r"\|\s*\d+/\d+ \[")
# Start-up and memory lines of the first worker and engine, kept so the README's start-up
# and memory numbers come from a committed file.
STARTUP_KEEP = re.compile(
    r"Loading weights took|Model loading took|torch.compile took|Available KV cache memory"
    r"|JIT kernel warmup finished|Enabled custom fusions|Graph capturing finished"
    r"|Actual usage is|init engine|GPU KV cache size"
)
FIRST_RANK = re.compile(r"^\((Worker(_TP0|_TP0_EP0|_DP0_EP0)?|EngineCore(_DP0)?) pid=\d+\)")


def startup_lines(log: str) -> list[str]:
    """The first worker's and engine's lines about loading, compiling, memory and the KV
    cache, with paths cut out, each kept once."""
    seen, out = set(), []
    for line in log.replace("\r", "\n").splitlines():
        line = line[line.find("(") :] if "(" in line else line
        if FIRST_RANK.match(line) and STARTUP_KEEP.search(line):
            text = PATH.sub("<path>", line).strip()[:500]
            if text not in seen:
                seen.add(text)
                out.append(text)
    return out


def kv_cache_tokens(log: str) -> list[int]:
    """The KV cache size each engine reported (one line per engine: one for tensor
    parallelism, one per data-parallel rank)."""
    return [int(m.replace(",", "")) for m in KV_LINE.findall(log)]


def notable_lines(log: str, limit: int = 40) -> list[str]:
    """The log lines about MoE kernels and communication, without paths or timestamps,
    each kept once."""
    seen, out = set(), []
    for line in log.replace("\r", "\n").splitlines():
        # progress bars (tqdm's "| 8/1524 [00:12<...") are not choices
        if not LOG_KEEP.search(line) or "Traceback" in line or PROGRESS.search(line):
            continue
        text = PATH.sub("<path>", line.split("] ", 1)[-1]).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text[:300])
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------------------
# The trace: which kernels are communication, and what share of a decode step they take

COMM_KINDS = [
    ("all_reduce", r"allreduce|all_reduce|cross_device_reduce|lamport"),
    ("gather", r"allgather|all_gather|broadcast"),
    ("reduce_scatter", r"reducescatter|reduce_scatter|nccldevkernel_reduce|ncclkernel_reduce"),
    ("all_to_all", r"alltoall|all_to_all|sendrecv"),
    ("other_comm", r"nccl"),
]
ROLES = ("dispatch", "combine", "other_comm", "compute")


def comm_kind(name: str) -> str | None:
    """The kind of communication a kernel does, from its name, or None for a compute
    kernel. NCCL's kernels are named after their collective (ncclDevKernel_AllGather_...,
    ncclDevKernel_ReduceScatter_..., ncclDevKernel_Broadcast_... for vLLM's all_gatherv),
    vLLM's own all-reduce is cross_device_reduce_1stage or _2stage, and FlashInfer's fused
    all-reduce has "allreduce" and "lamport" in its name."""
    low = name.lower()
    for kind, pattern in COMM_KINDS:
        if re.search(pattern, low):
            return kind
    return None


def anchor(name: str) -> str | None:
    """ "experts" for one of the experts' own kernels (their matmuls and the activation
    between them, by step 5's classifier), "attention" for an attention kernel, None for
    anything else. Routing kernels are not anchors: the router's top-k runs before the
    dispatch, and adding up the experts' outputs runs before the combine."""
    part = classify(name)
    return part if part in ("experts", "attention") else None


def roles(names: list[str], all2all: bool) -> list[str]:
    """The role of each kernel of one GPU, given in the order they ran: "dispatch",
    "combine", "other_comm" or "compute".

    With all2all (the dp-ep layout), a gather is the dispatch and a reduce-scatter the
    combine. An NCCL kernel whose name doesn't say which collective it runs is placed by
    position: "combine" if the last expert-or-attention kernel before it (see anchor) was an
    expert kernel, "dispatch" otherwise.

    Without all2all (tp and tp-ep), there is no dispatch: every GPU already has every token.
    An all-reduce after the experts (by the same test of position) is the combine: it adds
    up the experts' partial outputs across GPUs (whole experts with ep, slices of every
    expert without).

    Every other communication kernel is "other_comm": attention's all-reduce, gathering the
    logits, data parallelism's bookkeeping. That includes a communication kernel with "qk"
    in its name wherever it runs: MiniMax normalises q and k over all heads, so with tensor
    parallelism vLLM adds up the norms' sums of squares across GPUs
    (minimax_reduce_qk_rms_kernel_lamport). It runs at the start of attention, after the
    q, k, v projection and before any attention kernel, so by position alone it would pass
    for the previous layer's combine.
    """
    # BEGIN SOLUTION
    out, last = [], None
    for name in names:
        kind = comm_kind(name)
        if kind is None:
            out.append("compute")
            last = anchor(name) or last
            continue
        if "qk" in name.lower():
            out.append("other_comm")
            continue
        after = last == "experts"
        if all2all and kind == "gather":
            out.append("dispatch")
        elif all2all and kind == "reduce_scatter":
            out.append("combine")
        elif all2all and kind in ("all_to_all", "other_comm"):
            out.append("combine" if after else "dispatch")
        elif not all2all and kind == "all_reduce" and after:
            out.append("combine")
        else:
            out.append("other_comm")
    return out
    # END SOLUTION


def merge(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Overlapping (start, end) intervals merged into disjoint ones, in order."""
    out: list[list[float]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def length(spans: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in merge(spans))


def stream_order(spans: list[tuple[float, float]]) -> list[float]:
    """Each kernel's own time on a stream where kernels can overlap their neighbours.

    The kernels are (start, end) on one CUDA stream. On an H100, vLLM launches kernels with
    programmatic dependent launch (PDL): a kernel may start before the one ahead of it has
    finished, and then waits, resident on the GPU, until its inputs are ready. So a kernel's
    start-to-end time can include waiting for the kernel before it. Here the kernels are
    taken in the order they finished, and each is charged only the part of its time that no
    kernel which finished before it already covers: usually from the previous kernel's end
    to its own. The charges never overlap, and with the gaps where nothing ran they add up
    to the whole span. Returns the charges, in the order of `spans`.
    """
    # BEGIN SOLUTION
    out = [0.0] * len(spans)
    covered: list[list[float]] = []  # merged, in order; every end <= the current kernel's
    for i in sorted(range(len(spans)), key=lambda i: spans[i][1]):
        s, e = spans[i]
        overlap, j = 0.0, len(covered)
        while j > 0 and covered[j - 1][1] > s:
            j -= 1
            overlap += covered[j][1] - max(covered[j][0], s)
        out[i] = (e - s) - overlap
        start = min(s, covered[j][0]) if j < len(covered) else s
        covered[j:] = [[start, e]]
    return out
    # END SOLUTION


def gpu_steps(kernels: list[tuple], step_starts: list[float], all2all: bool) -> dict:
    """What one GPU did in each decode step of the trace.

    kernels: (start, end, name) in nanoseconds, every kernel the GPU ran, sorted by start.
    step_starts: when each step's first kernel started; a step runs until the next one
    starts, so there is one step fewer than starts.

    Returns per-step averages in microseconds: the step ("span_us"); each role's kernel
    time, start to end ("us" by role), which counts time kernels overlap twice; each role's
    time in stream order ("stream_us" by role, see stream_order), which doesn't; and the
    time no kernel ran ("idle_us"). The stream-order times and the idle time add up to the
    step. Plus each kernel's time and calls per step, keyed by (name, role), and the number
    of steps.
    """
    steps = len(step_starts) - 1
    if steps < 1:
        raise ValueError("need at least two step starts")
    lo, hi = step_starts[0], step_starts[-1]
    inside = [k for k in kernels if lo <= k[0] < hi]
    # Roles step by step, so a step's first communication (the all-reduce of a
    # tensor-parallel embedding, say) isn't taken for the combine of the step before.
    labels = []
    for a, b in zip(step_starts, step_starts[1:], strict=False):
        labels += roles([k[2] for k in inside if a <= k[0] < b], all2all)
    clipped = [(s, min(e, hi)) for s, e, _ in inside]
    charges = stream_order(clipped)
    us = dict.fromkeys(ROLES, 0.0)
    stream_us = dict.fromkeys(ROLES, 0.0)
    table: dict[str, dict] = {}
    for (s, e, name), role, (cs, ce), charge in zip(inside, labels, clipped, charges, strict=True):
        us[role] += (ce - cs) / 1e3 / steps
        stream_us[role] += charge / 1e3 / steps
        # a kernel can have two roles (vLLM's all-reduce is attention's and the experts')
        row = table.setdefault((name[:240], role), {"us": 0.0, "calls": 0})
        row["us"] += (e - s) / 1e3 / steps
        row["calls"] += 1 / steps
    busy = length(clipped)
    return {
        "steps": steps,
        "span_us": (hi - lo) / 1e3 / steps,
        "us": us,
        "stream_us": stream_us,
        "idle_us": ((hi - lo) - busy) / 1e3 / steps,
        "kernels": table,
    }


def shares(gpu: dict) -> dict:
    """Each role's time as a share of the step: kernel time (start to end) under the role's
    name, stream-order time under "stream_<role>", both summed over the three kinds of
    communication, and the idle time."""
    span = gpu["span_us"]
    comm = ("dispatch", "combine", "other_comm")
    out = {role: us / span for role, us in gpu["us"].items()}
    out |= {f"stream_{role}": us / span for role, us in gpu["stream_us"].items()}
    out["communication"] = sum(gpu["us"][r] for r in comm) / span
    out["stream_communication"] = sum(gpu["stream_us"][r] for r in comm) / span
    out["idle"] = gpu["idle_us"] / span
    return out


NVTX_STEP = re.compile(r"^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)$")


def read_trace(sqlite: Path) -> dict[int, dict]:
    """Per GPU (device id), from an nsys sqlite export: its kernels (start, end, name) in
    nanoseconds sorted by start, how many CUDA streams they ran on, and its steps: the NVTX
    ranges vLLM's worker puts around each engine step when the profiler is on
    (execute_context_<n>(<tokens>)_generation_<n>(<tokens>), gpu_worker.py), each with the
    start of the first kernel launched inside it.

    A kernel belongs to a step if the call that launched it (cudaLaunchKernel,
    cuLaunchKernel or the cudaGraphLaunch of the CUDA graph it is a node of) started inside
    the step's range on the same thread. The kernel and its launch call are matched by
    correlation id and process.
    """
    con = sqlite3.connect(str(sqlite))
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        launch_tables = [
            t for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if t in tables
        ]
        launches = " UNION ALL ".join(
            f"SELECT start AS ls, globalTid AS tid, correlationId AS cid FROM {t}"
            for t in launch_tables
        )
        kernels = con.execute(
            "SELECT k.deviceId, k.start, k.end, COALESCE(d.value, s.value), l.ls, l.tid, "
            "k.streamId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL AS k "
            "LEFT JOIN StringIds AS s ON k.shortName = s.id "
            "LEFT JOIN StringIds AS d ON k.demangledName = d.id "
            # Correlation ids are counted per process, so the launch must also come from the
            # kernel's process (the top bits of globalTid and globalPid are the process id).
            f"LEFT JOIN ({launches}) AS l ON k.correlationId = l.cid "
            "AND l.tid / 16777216 = k.globalPid / 16777216 "
            "ORDER BY k.deviceId, k.start"
        ).fetchall()
        ranges = con.execute(
            "SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) "
            "FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON n.textId = s.id "
            "WHERE n.end IS NOT NULL"
        ).fetchall()
    finally:
        con.close()
    steps_by_tid: dict[int, list[tuple]] = {}
    for start, end, tid, text in ranges:
        m = NVTX_STEP.match(text or "")
        if m:
            steps_by_tid.setdefault(tid, []).append((start, end, tuple(map(int, m.groups()))))
    for v in steps_by_tid.values():
        v.sort()
    gpus: dict[int, dict] = {}
    for device, start, end, name, launch, tid, stream in kernels:
        gpu = gpus.setdefault(device, {"kernels": [], "first": {}, "streams": set()})
        gpu["kernels"].append((start, end, name or "?"))
        gpu["streams"].add(stream)
        for i, (rs, re_, _) in enumerate(steps_by_tid.get(tid, [])):
            if launch is not None and rs <= launch <= re_:
                gpu["first"].setdefault((tid, i), start)
                break
    out = {}
    for device, gpu in sorted(gpus.items()):
        firsts = sorted(gpu["first"].items(), key=lambda kv: kv[1])
        out[device] = {
            "kernels": gpu["kernels"],
            "step_starts": [t for _, t in firsts],
            "step_names": [steps_by_tid[tid][i][2] for (tid, i), _ in firsts],
            "streams": len(gpu["streams"]),
        }
    return out
