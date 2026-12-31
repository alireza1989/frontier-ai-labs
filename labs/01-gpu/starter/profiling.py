# Same as solution/profiling.py: nothing to write in this file.
"""Read kernel times out of torch.profiler and Nsight Systems, per op of the layer (step 6).

Both tools record every GPU kernel with its start and end on the GPU. What they need from
us is a way to say which op launched which kernel. qwen3_layer.region() labels each op:

- for torch.profiler, with record_function(name). A labelled range's `device_time_total`
  adds up the kernels launched by the PyTorch ops inside it ([FunctionEvent.device_time_total
  in torch 2.16.0](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/autograd/profiler_util.py)).
- for Nsight Systems, with an NVTX push/pop range of the same name. nsys records NVTX ranges
  and CUDA launch calls on the CPU, and kernels on the GPU, and links each kernel to its
  launch call by a correlation id. A kernel belongs to the innermost range whose CPU time
  contains its launch call. That is the join in NVIDIA's own example "Rename CUDA kernels
  with NVTX" (https://archive.docs.nvidia.com/nsight-systems/2022.4/nsys-exporter/examples.html),
  done here in Python on the tables `nsys export --type sqlite` writes.

The sqlite tables used: NVTX_EVENTS (start, end, text, textId, eventType, globalTid;
eventType 59 is a push/pop range), CUPTI_ACTIVITY_KIND_RUNTIME (start, end, globalTid,
correlationId), CUPTI_ACTIVITY_KIND_KERNEL (start, end, correlationId, shortName) and
StringIds (id, value). Times are in nanoseconds.
"""

from __future__ import annotations

import glob
import os
import shutil
import sqlite3
import subprocess
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

NVTX_PUSH_POP = 59
NSYS_VERSION = "2026.5.2"  # the version tier1/install_nsys.sh installs
CASE_PREFIX = "case:"


# torch.profiler


def profiler_op_times(events: Iterable, names: Iterable[str], calls: int) -> dict[str, float]:
    """Microseconds of GPU kernels per labelled range, per call of the layer.

    `events` are torch.profiler FunctionEvents (prof.events()): anything with `.name`,
    `.device_time_total` (microseconds) and `.device_type` works. A range that ran `calls`
    times appears `calls` times; the result is the total divided by `calls`.

    Only the CPU-side copy of each range counts. torch.profiler turns every Kineto event into
    a FunctionEvent, GPU-side ones included (`_parse_kineto_results` in
    torch/autograd/profiler.py at v2.16.0), so a range can also appear as a GPU-side event of
    the same name, whose `device_time_total` is its whole span on the GPU, idle gaps included.
    Step 6's H100 run (31 December 2026) had no such filter, and its per-op torch.profiler
    numbers came out far above Nsight's while its per-layer totals matched; summing both copies
    would explain that. This filter came after the run and has not run on a GPU.
    """
    wanted = set(names)
    totals: dict[str, float] = defaultdict(float)
    for e in events:
        kind = getattr(e, "device_type", None)
        if kind is not None and getattr(kind, "name", str(kind)) != "CPU":
            continue
        if e.name in wanted:
            totals[e.name] += e.device_time_total
    return {name: totals[name] / calls for name in names if name in totals}


# Nsight Systems


def find_nsys() -> str | None:
    """The nsys binary: $FLAB_NSYS; then the version tier1/install_nsys.sh installs (an image
    may have an older nsys on PATH, which may not trace torch's CUDA 13); then PATH; then any
    other version in the folders NVIDIA's packages install to."""
    if os.environ.get("FLAB_NSYS"):
        return os.environ["FLAB_NSYS"]
    # The 2026.5.2 package puts nsys in target-linux-x64/ and links /usr/local/bin/nsys to it
    # (seen in the install log of the H100 run, 31 December 2026); older ones used bin/.
    pinned = sorted(glob.glob(f"/opt/nvidia/nsight-systems/{NSYS_VERSION}*/*/nsys"))
    if pinned:
        return pinned[-1]
    found = shutil.which("nsys")
    if found:
        return found
    candidates = sorted(glob.glob("/opt/nvidia/nsight-systems/*/*/nsys"))
    candidates += sorted(glob.glob("/usr/local/cuda*/bin/nsys"))
    return candidates[-1] if candidates else None


def nsys_version(nsys: str) -> str:
    out = subprocess.run([nsys, "--version"], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def nsys_profile(nsys: str, report: Path, command: list[str]) -> Path:
    """Run `command` under nsys, tracing CUDA and NVTX only, and export the report to sqlite.

    CPU sampling and context switches are off (--sample none, --cpuctxsw none): they are not
    needed here and on some machines need extra kernel permissions. Returns the .sqlite path.
    """
    report.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            nsys,
            "profile",
            "--trace",
            "cuda,nvtx",
            "--sample",
            "none",
            "--cpuctxsw",
            "none",
            "--force-overwrite",
            "true",
            "--output",
            str(report),
            *command,
        ],
        check=True,
    )
    rep = report.with_suffix(".nsys-rep")
    sqlite = report.with_suffix(".sqlite")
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
            str(rep),
        ],
        check=True,
    )
    return sqlite


def _tables(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def read_nsys(sqlite: Path) -> tuple[list[tuple], list[tuple]]:
    """(ranges, kernels) from an nsys sqlite export.

    ranges: (start, end, thread, name) for every NVTX push/pop range.
    kernels: (gpu_start, gpu_end, launch_start, launch_end, thread, kernel_name), one per kernel
    whose launch call was recorded.
    """
    con = sqlite3.connect(str(sqlite))
    try:
        tables = _tables(con)
        ranges = con.execute(
            "SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) "
            "FROM NVTX_EVENTS AS n LEFT JOIN StringIds AS s ON n.textId = s.id "
            "WHERE n.eventType = ? AND n.end IS NOT NULL",
            (NVTX_PUSH_POP,),
        ).fetchall()
        # Runtime API launches (cudaLaunchKernel) and, if nsys wrote a separate table for
        # them, driver API launches (cuLaunchKernel, which Triton uses).
        launch_tables = [
            t for t in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER") if t in tables
        ]
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or not launch_tables:
            return ranges, []
        launches = " UNION ALL ".join(
            f"SELECT start, end, globalTid, correlationId FROM {t}" for t in launch_tables
        )
        kernels = con.execute(
            "SELECT k.start, k.end, l.start, l.end, l.globalTid, s.value "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL AS k "
            f"JOIN ({launches}) AS l ON k.correlationId = l.correlationId "
            "LEFT JOIN StringIds AS s ON k.shortName = s.id"
        ).fetchall()
        n_kernels = con.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    finally:
        con.close()
    if len(kernels) != n_kernels:
        print(f"  note: {n_kernels - len(kernels)} of {n_kernels} kernels had no launch call")
    return ranges, kernels


def attribute(ranges: list[tuple], kernels: list[tuple], ops: Iterable[str]) -> dict[str, dict]:
    """Kernel time per case and per op, from read_nsys() output.

    A case is an NVTX range named "case:<name>" holding some calls of the layer, each inside
    a range named "layer". A kernel belongs to the case range and the innermost op range
    (one of `ops`) that contain its launch call on the same thread.

    Returns {case name: {"layer_calls", "kernel_us_per_call", "kernels_per_call",
    "unlabelled_us_per_call", "ops": {op: {"us_per_call", "kernels_per_call", "top_kernels"}}}}.
    """
    ops = set(ops)
    cases = [r for r in ranges if r[3] and r[3].startswith(CASE_PREFIX)]
    labelled = [r for r in ranges if r[3] in ops]
    layers = [r for r in ranges if r[3] == "layer"]
    out: dict[str, dict] = {}
    for c_start, c_end, c_tid, c_name in cases:

        def inside(r, lo=c_start, hi=c_end, tid=c_tid):
            return r[2] == tid and r[0] >= lo and r[1] <= hi

        calls = sum(1 for r in layers if inside(r)) or 1
        my_ops = [r for r in labelled if inside(r)]
        per_op: dict[str, dict] = defaultdict(
            lambda: {"ns": 0, "count": 0, "names": defaultdict(int)}
        )
        total_ns = count = unlabelled_ns = 0
        for g_start, g_end, l_start, l_end, tid, kname in kernels:
            if tid != c_tid or not (c_start <= l_start and l_end <= c_end):
                continue
            dur = g_end - g_start
            total_ns += dur
            count += 1
            holders = [r for r in my_ops if r[0] <= l_start and l_end <= r[1]]
            if not holders:
                unlabelled_ns += dur
                continue
            op = min(holders, key=lambda r: r[1] - r[0])[3]
            per_op[op]["ns"] += dur
            per_op[op]["count"] += 1
            per_op[op]["names"][kname] += dur
        out[c_name[len(CASE_PREFIX) :]] = {
            "layer_calls": calls,
            "kernel_us_per_call": total_ns / calls / 1e3,
            "kernels_per_call": count / calls,
            "unlabelled_us_per_call": unlabelled_ns / calls / 1e3,
            "ops": {
                op: {
                    "us_per_call": v["ns"] / calls / 1e3,
                    "kernels_per_call": v["count"] / calls,
                    "top_kernels": [
                        n for n, _ in sorted(v["names"].items(), key=lambda kv: -kv[1])[:3]
                    ],
                }
                for op, v in per_op.items()
            },
        }
    return out


# Comparing with the roofline


def compare(predicted_us: float, measured_us: float | None) -> dict:
    """measured / predicted, and whether it is a miss of more than 2x either way."""
    if measured_us is None or predicted_us <= 0:
        return {"ratio": None, "miss_over_2x": None}
    ratio = measured_us / predicted_us
    return {"ratio": ratio, "miss_over_2x": ratio > 2 or ratio < 0.5}
