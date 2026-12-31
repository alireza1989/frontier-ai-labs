# Same as solution/step6.py: nothing to write in this file.
"""Step 6: profile one training step and find the collectives that hide under compute.

Run on a node with 2 to 4 GPUs: ./run.sh step6. Writes step6_profile.json.

Two short runs with the PyTorch profiler switched on for one step (step 8 of 10, after
compilation and warm-up), one with FSDP2 and one with DDP, both without activation
checkpointing. Every rank writes its trace to outputs/runs/<run>/trace/rank<N>.json.gz;
open one at https://ui.perfetto.dev to see the streams. traces.py then measures, for
each kind of collective, how much of its time ran under a compute kernel on another
stream and how much ran alone.

The step also measures the node's NCCL bus bandwidth (nccl_bench.py), which step 7 uses.

The course's check: look for the all-gather and reduce-scatter kernels on their own stream,
running under compute kernels; time where the GPU waits on them is overlap that was lost.
The automated part: FSDP2's trace has all-gathers and reduce-scatters on a stream other
than the compute stream, and DDP's has all-reduces.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from flab import results_dir, write_result

from .runs import RUNS, SIZES, SMALL, add_device_args, launch, processes
from .traces import load_trace, overlap_summary

OUT = results_dir(__package__)
PROFILE_STEP, STEPS = 8, 10


def summarise(run: dict, name: str) -> dict:
    ranks = {}
    for f in run["trace_files"]:
        ranks[f.removesuffix(".json.gz")] = overlap_summary(load_trace(RUNS / name / "trace" / f))
    return ranks


def nccl_bandwidth(package: str, gpus: int) -> dict:
    out = RUNS / "nccl"
    if (out / "record.json").is_file():
        import json

        print("nccl: measured earlier, skipped", flush=True)
        return json.loads((out / "record.json").read_text())
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={gpus}",
        "-m",
        f"{package}.nccl_bench",
        "--out",
        str(out),
    ]
    if SMALL:
        cmd += ["--sizes-mb", "16", "64"]
    subprocess.run(cmd, check=True)
    import json

    return json.loads((out / "record.json").read_text())


def checks_for(layout: str, ranks: dict) -> list[dict]:
    wanted = {"fsdp": ("AllGather", "ReduceScatter"), "ddp": ("AllReduce",)}[layout]
    checks = []
    for kind in wanted:
        ok, details = True, []
        for rank, s in ranks.items():
            row = s["collectives"].get(kind)
            separate = row is not None and set(row["streams"]) - set(s["compute_streams"])
            ok &= bool(separate)
            if row:
                details.append(
                    f"{rank}: {row['kernels']} kernels on streams {row['streams']}, "
                    f"{row['hidden_ms']:.2f} of {row['total_ms']:.2f} ms under compute"
                )
            else:
                details.append(f"{rank}: none")
        checks.append(
            {
                "check": f"{layout}: {kind} kernels run on a stream of their own",
                "passed": ok,
                "detail": "; ".join(details),
            }
        )
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_device_args(parser)
    args = parser.parse_args()
    gpus, device = processes(args, "step 6")
    s = SIZES
    result = {
        "small": SMALL,
        "gpus": gpus,
        "device": args.device,
        "profile_step": PROFILE_STEP,
        "layouts": {},
    }
    if args.device == "cpu":
        print("--device cpu: the CPU traces have no GPU kernels, so only the runs are checked")
    checks = []
    for layout in ("fsdp", "ddp"):
        name = f"profile-{layout}"
        run = launch(
            __package__,
            name,
            gpus,
            model=s.model,
            seq=s.seq,
            micro_batch=s.micro_batch,
            layout=layout,
            steps=STEPS,
            measure_from=2,
            profile_step=PROFILE_STEP,
            **device,
        )
        ranks = summarise(run, name) if args.device == "cuda" else {}
        result["layouts"][layout] = {
            "run": name,
            "median_step_s": run["median_step_s"],
            "trace_files": [f"outputs/runs/{name}/trace/{f}" for f in run["trace_files"]],
            "ranks": ranks,
        }
        if ranks:
            checks += checks_for(layout, ranks)
        for rank, summary in ranks.items():
            print(
                f"{layout} {rank}: span {summary['span_ms']:.1f} ms, compute "
                f"{summary['compute_busy_ms']:.1f} ms, idle {summary['idle_ms']:.1f} ms, "
                f"communication exposed {summary['communication_exposed_ms']:.2f} ms"
            )
            for kind, row in summary["collectives"].items():
                print(
                    f"   {kind:<14} {row['kernels']:>4} kernels {row['total_ms']:>8.2f} ms, "
                    f"hidden {row['hidden_ms']:>8.2f} ms, exposed {row['exposed_ms']:>7.2f} ms"
                )
    result["nccl"] = nccl_bandwidth(__package__, gpus) if args.device == "cuda" else None
    result["checks"] = checks
    for c in checks:
        print(f"[{'pass' if c['passed'] else 'FAIL'}] {c['check']}")
    path = write_result(OUT / "step6_profile.json", result)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
