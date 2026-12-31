# Same as solution/nccl_bench.py: nothing to write in this file.
"""Measure the bus bandwidth of NCCL's all-gather, reduce-scatter and all-reduce on this node.

    torchrun --standalone --nproc-per-node 2 -m solution.nccl_bench --out outputs/runs/nccl

Step 6 runs this so step 7 can turn the bytes each layout sends (flops.bytes_on_the_wire)
into time. Bus bandwidth is NCCL's own measure (nccl-tests, doc/PERFORMANCE.md): the data
size divided by the time, multiplied by (n-1)/n for an all-gather or reduce-scatter and by
2(n-1)/n for an all-reduce, so that one number describes the links whatever the
collective. https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md

Each collective runs 5 times untimed, then 20 times timed with CUDA events; the median is
reported. Sizes are the full tensor (the all-gather's output, the reduce-scatter's input).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

SIZES_MB = (16, 64, 256, 1024)


def bus_factor(op: str, n: int) -> float:
    return 2 * (n - 1) / n if op == "all_reduce" else (n - 1) / n


def time_op(op: str, numel: int, dtype, device, n: int, warmup: int = 5, iters: int = 20):
    full = torch.ones(numel, dtype=dtype, device=device)
    shard = torch.ones(numel // n, dtype=dtype, device=device)

    def run():
        if op == "all_gather":
            dist.all_gather_into_tensor(full, shard)
        elif op == "reduce_scatter":
            dist.reduce_scatter_tensor(shard, full)
        else:
            dist.all_reduce(full)

    for _ in range(warmup):
        run()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    return statistics.median(times)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes-mb", type=int, nargs="+", default=list(SIZES_MB))
    args = p.parse_args(argv)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=device)
    n, rank = dist.get_world_size(), dist.get_rank()
    rows = []
    for op, dtype in (
        ("all_gather", torch.bfloat16),
        ("reduce_scatter", torch.float32),
        ("all_reduce", torch.float32),
    ):
        for mb in args.sizes_mb:
            elem = torch.tensor([], dtype=dtype).element_size()
            numel = (mb * 2**20 // elem) // n * n
            seconds = time_op(op, numel, dtype, device, n)
            size = numel * elem
            rows.append(
                {
                    "op": op,
                    "dtype": str(dtype).removeprefix("torch."),
                    "bytes": size,
                    "median_s": seconds,
                    "bus_gbs": size / seconds * bus_factor(op, n) / 1e9,
                }
            )
    dist.destroy_process_group()
    if rank == 0:
        record = {"gpus": n, "gpu": torch.cuda.get_device_name(device), "rows": rows}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "record.json").write_text(json.dumps(record, indent=2) + "\n")
        for r in rows:
            print(f"{r['op']:>15} {r['bytes'] / 2**20:>6.0f} MiB  {r['bus_gbs']:>7.1f} GB/s bus")


if __name__ == "__main__":
    main()
