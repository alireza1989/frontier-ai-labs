"""Step 5: read torch.profiler traces of vLLM's decode steps and split the GPU time into
attention, the expert matmuls, routing and everything else.

A trace (Chrome trace format, what torch.profiler's tensorboard_trace_handler writes) lists
every GPU kernel with its start and duration in microseconds. With CUDA graphs a kernel has
no Python call stack to tell which layer launched it, so kernels are sorted into categories
by name (CATEGORIES). The names were read in vLLM 0.36.0's source before any run:

- experts: the Triton kernel `fused_moe_kernel` (vllm/model_executor/layers/fused_moe/
  fused_moe.py), which vLLM picks on an H100 for block-FP8 experts on one GPU
  (oracle/fp8.py), and the activation between the two expert matmuls (`act_and_mul_kernel`,
  csrc/activation_kernels.cu). Qwen3-30B-A3B has no dense MLP (every layer is an MoE), so in
  this model every activation kernel belongs to an expert.
- routing: the top-k of the router's scores (`topkGating`, `moeSoftmax`, `moeTopK` in
  csrc/moe/topk_softmax_kernels.cu), sorting tokens by expert (`moe_align_block_size_kernel`,
  `count_and_sort_expert_tokens_kernel`, csrc/moe/moe_align_sum_kernels.cu) and adding up
  the experts' outputs (`moe_sum_*`). The router's own matmul is a small GEMM (0.5 MB of
  weights per layer) whose kernel name doesn't say what it is for (vLLM's GateLinear picks
  one of several), so it is counted in "other".
- attention: the attention kernels themselves (FlashAttention, FlashInfer or Triton,
  whichever vLLM chose), writing the new token's keys and values into the cache
  (`reshape_and_cache*`), and the rotary embedding.
- other: everything else, such as the q, k, v and o projections, the output head, norms
  (including Triton kernels that fuse a norm with the residual add), FP8 quantization of
  activations, sampling and memory copies.

Every kernel name and its time per step goes into the result file, so the split can be
redone with other rules (`./run.sh step5 --reclassify`) without the GPU.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

# (category, pattern), tried in order on the lower-cased kernel name; the first match wins.
# torch.compile names its fused Triton kernels after every op they contain, so a fused
# residual add and RMSNorm can carry "moe" or "flashinfer" from a neighbouring op: Triton
# kernels with an RMSNorm and no rotary embedding go to "other" first. (One that fuses the
# q and k norms with the rotary embedding stays in attention.) Routing comes before experts
# because some routing kernels have "moe" in their names.
CATEGORIES = [
    ("other", r"^triton_(?!.*(?:rotary|rope)).*rms_norm"),
    (
        "routing",
        r"topkgating|moesoftmax|moetopk|topk_softmax|grouped_topk|moe_align|align_block_size"
        r"|count_and_sort|moe_sum|preprocesstopk|shufflerows|expandinputrows|routing_kernel"
        r"|router|gate_linear",
    ),
    (
        "experts",
        r"fused_moe|moe|expert|grouped_gemm|groupgemm|grouped_mm|m_grouped|act_and_mul"
        r"|silu_and_mul|silu_mul|swiglu",
    ),
    (
        "attention",
        r"flash::|flashattn|flash_attn|flash_fwd|attention|batchdecode|batchprefill"
        r"|mergestates|merge_attn|reduce_segments"
        r"|reshape_and_cache|concat_and_cache|rotary|rope",
    ),
]
PARTS = ("attention", "experts", "routing", "other")
NAME_CHARS = 240  # kernel names are cut to this length in the result file


def classify(name: str) -> str:
    """The category of one GPU kernel: attention, experts, routing or other."""
    # BEGIN SOLUTION
    low = name.lower()
    for category, pattern in CATEGORIES:
        if re.search(pattern, low):
            return category
    return "other"
    # END SOLUTION


def gpu_events(path: Path) -> list[dict]:
    """The GPU events of a trace file (.json or .json.gz): kernels, memory copies and
    memory sets, each a dict with name, ts and dur in microseconds."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    keep = ("kernel", "gpu_memcpy", "gpu_memset")
    return [
        e
        for e in trace.get("traceEvents", [])
        if e.get("ph") == "X" and e.get("cat") in keep and "dur" in e
    ]


def busy_and_span(events: list[dict]) -> tuple[float, float]:
    """How long at least one GPU event was running (overlaps counted once), and the time
    from the first event's start to the last one's end, in microseconds."""
    if not events:
        return 0.0, 0.0
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in events)
    busy, (start, end) = 0.0, spans[0]
    for s, e in spans[1:]:
        if s > end:
            busy += end - start
            start, end = s, e
        else:
            end = max(end, e)
    busy += end - start
    return busy, max(e for _, e in spans) - spans[0][0]


def kernel_table(events: list[dict]) -> dict[str, dict]:
    """Total time (microseconds) and number of calls of each kernel name."""
    table: dict[str, dict] = {}
    for e in events:
        row = table.setdefault(e["name"][:NAME_CHARS], {"us": 0.0, "calls": 0})
        row["us"] += e["dur"]
        row["calls"] += 1
    return table


def summarize_trace(path: Path) -> dict:
    """Everything step 5 keeps from one trace file."""
    events = gpu_events(path)
    busy, span = busy_and_span(events)
    return {"kernels": kernel_table(events), "busy_us": busy, "span_us": span}


def per_step(short: dict, long: dict, steps: float) -> dict:
    """The difference between two traces' summaries, divided by the number of decode steps
    that separate them: the cost of one step, with whatever happened only once (the steps
    around the start and the end of profiling) cancelled out. Each kernel's time and calls,
    and the busy and spanned time."""
    # BEGIN SOLUTION
    kernels = {}
    for name in set(short["kernels"]) | set(long["kernels"]):
        a = short["kernels"].get(name, {"us": 0.0, "calls": 0})
        b = long["kernels"].get(name, {"us": 0.0, "calls": 0})
        kernels[name] = {
            "us": (b["us"] - a["us"]) / steps,
            "calls": (b["calls"] - a["calls"]) / steps,
        }
    return {
        "kernels": kernels,
        "busy_us": (long["busy_us"] - short["busy_us"]) / steps,
        "span_us": (long["span_us"] - short["span_us"]) / steps,
    }
    # END SOLUTION


def split(kernels: dict[str, dict]) -> dict[str, float]:
    """Microseconds per step in each of the four parts."""
    out = dict.fromkeys(PARTS, 0.0)
    for name, row in kernels.items():
        out[classify(name)] += row["us"]
    return out


def breakdown(step: dict, measured_us: float, tolerance: float = 0.05) -> dict:
    """The split of one decode step and the brief's check: the three parts plus everything
    else should add up to the measured step time within a few percent (here 5%).

    "Everything else" is the other kernels. If the kernels add up to less than the step,
    the GPU sat idle for part of it, waiting for the CPU: that is the missing category, and
    the trace measures it directly as span - busy. So a second check asks whether the
    kernels plus that idle time match the step, which would show nothing else is missing.
    """
    parts = split(step["kernels"])
    kernels_us = sum(parts.values())
    idle_us = max(step["span_us"] - step["busy_us"], 0.0)
    overlap_us = max(kernels_us - step["busy_us"], 0.0)  # kernels running side by side
    return {
        "parts_us": parts,
        "kernels_us": kernels_us,
        "idle_us": idle_us,
        "overlap_us": overlap_us,
        "measured_us": measured_us,
        "kernels_match_step": abs(kernels_us - measured_us) <= tolerance * measured_us,
        "kernels_plus_idle_match_step": abs(step["busy_us"] + idle_us - measured_us)
        <= tolerance * measured_us,
        "tolerance": tolerance,
    }


def top_kernels(kernels: dict[str, dict], n: int = 12) -> list[dict]:
    """The n kernels that take the most time per step, with their categories."""
    rows = sorted(kernels.items(), key=lambda kv: -kv[1]["us"])[:n]
    return [{"name": k, "category": classify(k)} | v for k, v in rows]


def find_trace(folder: Path, prefix: str) -> Path | None:
    """The trace vLLM wrote for a profiling session started with profile_prefix=prefix
    (named <prefix>_<rank>.<id>.pt.trace.json.gz; vllm/v1/worker/gpu_worker.py)."""
    found = sorted(folder.glob(f"{prefix}_*.pt.trace.json*"))
    return found[-1] if found else None
