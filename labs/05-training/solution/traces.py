"""Read a PyTorch profiler trace and measure how much communication hides under compute.

The profiler's Chrome trace (a JSON file, gzipped here) lists every GPU kernel as an event
with category "kernel", a start time "ts" and a duration "dur" in microseconds, and the
CUDA stream it ran on in args["stream"]. NCCL's kernels are named after their collective,
for example ncclDevKernel_AllGather_RING_LL or ncclDevKernel_ReduceScatter_Sum_f32_RING_LL.

FSDP2 and DDP launch their collectives on their own streams, so a collective can run while
the compute stream works on something else. For every communication kernel this module
measures how much of its time some compute kernel was running at the same moment (hidden)
and how much it ran alone (exposed). Exposed time is time the GPU spent waiting on the
network instead of computing: the overlap that was lost.

One caution when reading the numbers: an NCCL kernel starts when it is launched and then
waits for the other GPUs to reach the same collective. So its duration includes time spent
waiting for a slower rank, not only time moving data.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

COLLECTIVES = ("AllGather", "ReduceScatter", "AllReduce", "Broadcast", "SendRecv")


def load_trace(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def kernels(trace: dict) -> list[dict]:
    """The GPU kernels in the trace: name, stream, start and end in microseconds."""
    out = []
    for e in trace.get("traceEvents", []):
        if e.get("cat") == "kernel" and e.get("ph") == "X":
            start = float(e["ts"])
            out.append(
                {
                    "name": e["name"],
                    "stream": e.get("args", {}).get("stream"),
                    "start": start,
                    "end": start + float(e.get("dur", 0.0)),
                }
            )
    return out


def collective_of(name: str) -> str | None:
    """The collective an NCCL kernel runs, such as "AllGather", or None for other kernels."""
    if "nccl" not in name.lower():
        return None
    for c in COLLECTIVES:
        if c.lower() in name.lower():
            return c
    return "other NCCL"


def merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Sorted, non-overlapping intervals that cover exactly the same time."""
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def covered(start: float, end: float, union: list[tuple[float, float]]) -> float:
    """How much of [start, end] the merged intervals `union` cover, in the same units.

    `union` is sorted and non-overlapping (the output of merge()).
    """
    # BEGIN SOLUTION
    total = 0.0
    for a, b in union:
        if b <= start:
            continue
        if a >= end:
            break
        total += min(b, end) - max(a, start)
    return total
    # END SOLUTION


def overlap_summary(trace: dict) -> dict:
    """Per collective: kernel count, total time, hidden under compute, exposed; in ms.

    Also the streams each kind of kernel ran on, the time from the first kernel to the
    last, the time any compute kernel ran, and the time no kernel ran at all (idle).
    """
    ks = kernels(trace)
    if not ks:
        raise ValueError("the trace has no GPU kernels (was it recorded on a GPU?)")
    compute = [k for k in ks if collective_of(k["name"]) is None]
    comm = [k for k in ks if collective_of(k["name"]) is not None]
    compute_union = merge([(k["start"], k["end"]) for k in compute])
    all_union = merge([(k["start"], k["end"]) for k in ks])
    span = max(k["end"] for k in ks) - min(k["start"] for k in ks)

    by_kind: dict[str, dict] = {}
    for k in comm:
        kind = collective_of(k["name"])
        row = by_kind.setdefault(
            kind, {"kernels": 0, "total_ms": 0.0, "hidden_ms": 0.0, "streams": set()}
        )
        duration = k["end"] - k["start"]
        row["kernels"] += 1
        row["total_ms"] += duration / 1e3
        row["hidden_ms"] += covered(k["start"], k["end"], compute_union) / 1e3
        row["streams"].add(k["stream"])
    for row in by_kind.values():
        row["exposed_ms"] = row["total_ms"] - row["hidden_ms"]
        row["hidden_share"] = row["hidden_ms"] / row["total_ms"] if row["total_ms"] else None
        row["streams"] = sorted(s for s in row["streams"] if s is not None)
    comm_union = merge([(k["start"], k["end"]) for k in comm])
    exposed_union = sum(b - a - covered(a, b, compute_union) for a, b in comm_union)
    return {
        "span_ms": span / 1e3,
        "compute_busy_ms": sum(b - a for a, b in compute_union) / 1e3,
        "idle_ms": (span - sum(b - a for a, b in all_union)) / 1e3,
        "communication_exposed_ms": exposed_union / 1e3,
        "compute_streams": sorted({k["stream"] for k in compute if k["stream"] is not None}),
        "collectives": by_kind,
    }
