# Same as solution/step6.py: nothing to write in this file.
"""Step 6: measure the layer and put the measurements next to step 5's predictions.

Run with ./run.sh step6 on a machine with an NVIDIA GPU (Tier 1 environment). Nsight Systems
must be installed for the nsys columns (./run.sh install-nsys); without it, --no-nsys runs
the rest.

For each case of step 5 (prefill 2,048; decode at batch 1, 8, 64, 256 with 2,048 tokens of
context) it runs one Qwen3-8B layer with random bf16 weights (qwen3_layer.py) and records:

- wall time per layer call: median of 50 calls after 10 warm-up calls, with
  torch.cuda.synchronize() before the clock stops (flab.time_fn);
- the same with the layer captured once in a CUDA graph and replayed, which removes the
  CPU's cost of launching each kernel;
- GPU kernel time per op and per layer from torch.profiler;
- GPU kernel time per op, kernel count and kernel names from an Nsight Systems trace of the
  same calls in a separate process (nsys_target.py).

Then it divides each measured time by the roofline prediction for this GPU and lists every
op and layer that misses by more than 2x. Writes step6_measure.json and step6_measure.png;
the nsys report stays in outputs/ (open it in the Nsight Systems GUI to see the timeline).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flab import results_dir, time_fn, write_result

from . import gpu, profiling, qwen3_layer, roofline

OUT = results_dir(__package__)
NSYS_DIR = Path("outputs") / f"{__package__}{'-small' if gpu.SMALL else ''}" / "step6_nsys"


def cases() -> list[roofline.Case]:
    if gpu.SMALL:
        return roofline.standard_cases(prefill=512, context=512, batches=(1, 8))
    return roofline.standard_cases()


def graph_seconds(torch, fn) -> float | str:
    """Median seconds of one replay of fn captured in a CUDA graph, or the error text."""
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        return time_fn(graph.replay, warmup=10, repeats=50, device="cuda").median_s
    except Exception as e:  # noqa: BLE001 - record why, and go on without the graph number
        return f"{type(e).__name__}: {e}"


def measure_in_process(torch, layer, case: roofline.Case, calls: int) -> dict:
    inputs = qwen3_layer.case_inputs(layer, case)

    def fn():
        return layer.forward(**inputs)

    eager = time_fn(fn, warmup=10, repeats=50, device="cuda")
    graph = graph_seconds(torch, fn)
    qwen3_layer.TRACE.add("record")
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(calls):
            fn()
        torch.cuda.synchronize()
    qwen3_layer.TRACE.discard("record")
    op_us = profiling.profiler_op_times(prof.events(), (*roofline.OPS, "layer"), calls)
    inputs.clear()  # free this case's KV cache before the next one
    torch.cuda.empty_cache()
    return {
        "wall_eager": eager.summary(),
        "wall_graph_s": graph if isinstance(graph, float) else None,
        "graph_error": graph if isinstance(graph, str) else None,
        "profiler_op_us": op_us,
    }


def run_nsys(case_list, calls: int) -> dict | None:
    nsys = profiling.find_nsys()
    if nsys is None:
        print("nsys not found: run ./run.sh install-nsys, or pass --no-nsys")
        return None
    spec = ",".join(f"{c.name}:{c.batch}:{c.new}:{c.cached}" for c in case_list)
    command = [
        sys.executable,
        "-m",
        f"{__package__}.nsys_target",
        "--cases",
        spec,
        "--calls",
        str(calls),
    ]
    sqlite = profiling.nsys_profile(nsys, NSYS_DIR / "step6", command)
    ranges, kernels = profiling.read_nsys(sqlite)
    return {
        "version": profiling.nsys_version(nsys),
        "report": str(sqlite.with_suffix(".nsys-rep")),
        "cases": profiling.attribute(ranges, kernels, roofline.OPS),
    }


def build_rows(sheets, measured, nsys) -> list[dict]:
    rows = []
    for s in sheets:
        name = s["case"]["name"]
        m = measured[name]
        n = (nsys or {}).get("cases", {}).get(name)
        ops = []
        for r in s["ops"]:
            prof_us = m["profiler_op_us"].get(r["op"])
            n_op = (n or {}).get("ops", {}).get(r["op"], {})
            measured_us = n_op.get("us_per_call", prof_us)
            ops.append(
                r
                | {
                    "profiler_us": prof_us,
                    "nsys_us": n_op.get("us_per_call"),
                    "nsys_kernels_per_call": n_op.get("kernels_per_call"),
                    "nsys_top_kernels": n_op.get("top_kernels"),
                    "measured_source": "nsys" if "us_per_call" in n_op else "torch.profiler",
                }
                | profiling.compare(r["predicted_us"], measured_us)
            )
        wall_us = m["wall_eager"]["median_s"] * 1e6
        graph_us = m["wall_graph_s"] * 1e6 if m["wall_graph_s"] else None
        kernel_us = n["kernel_us_per_call"] if n else m["profiler_op_us"].get("layer")
        rows.append(
            {
                "case": s["case"],
                "predicted_us": s["predicted_us"],
                "single_roofline_us": s["single_roofline_us"],
                "bound": s["bound"],
                "matmul_bound": s["matmul_bound"],
                "wall_eager_us": wall_us,
                "wall_eager": m["wall_eager"],
                "wall_graph_us": graph_us,
                "graph_error": m["graph_error"],
                "profiler_layer_us": m["profiler_op_us"].get("layer"),
                "nsys_layer_us": n["kernel_us_per_call"] if n else None,
                "nsys_kernels_per_call": n["kernels_per_call"] if n else None,
                "nsys_unlabelled_us": n["unlabelled_us_per_call"] if n else None,
                "gpu_busy_share": kernel_us / wall_us if kernel_us else None,
                "wall_vs_predicted": profiling.compare(s["predicted_us"], wall_us),
                "graph_vs_predicted": profiling.compare(s["predicted_us"], graph_us),
                "kernels_vs_predicted": profiling.compare(s["predicted_us"], kernel_us),
                "ops": ops,
            }
        )
    return rows


def plot(rows, path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    lo, hi = 1e-3, 1e5  # the smallest ops (the KV write at batch 1) predict nanoseconds
    ax.plot([lo, hi], [lo, hi], color=fplot.INK, linewidth=1)
    ax.plot([lo, hi], [2 * lo, 2 * hi], color=fplot.AXIS, linewidth=1, linestyle="--")
    ax.plot([lo, hi], [lo / 2, hi / 2], color=fplot.AXIS, linewidth=1, linestyle="--")
    for i, row in enumerate(rows):
        pts = [(o["predicted_us"], o["nsys_us"] or o["profiler_us"]) for o in row["ops"]]
        pts = [(p, m) for p, m in pts if m]
        ax.scatter(
            [p for p, _ in pts],
            [m for _, m in pts],
            s=14,
            color=fplot.COLORS[i % len(fplot.COLORS)],
            label=row["case"]["name"],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted (roofline), microseconds")
    ax.set_ylabel("measured kernel time, microseconds")
    ax.set_title("Each op of one Qwen3-8B layer: measured against predicted")
    ax.text(
        0.02,
        0.97,
        "solid: equal; dashed: 2x off",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        color=fplot.INK_SECONDARY,
    )
    ax.legend(loc="lower right")
    fplot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calls", type=int, default=20, help="layer calls under each profiler")
    parser.add_argument("--no-nsys", action="store_true", help="skip the Nsight Systems trace")
    parser.add_argument("--peak-tflops", type=float, help="override the datasheet peak")
    parser.add_argument("--peak-tbs", type=float, help="override the datasheet bandwidth")
    parser.add_argument("--force", action="store_true", help="run even if the result exists")
    args = parser.parse_args()
    path = OUT / "step6_measure.json"
    if gpu.done(path, args.force):
        return

    torch = gpu.require_cuda()
    hw = gpu.hardware(args.peak_tflops, args.peak_tbs)
    shape = roofline.load_shape()
    case_list = cases()
    sheets = [roofline.sheet(shape, c, hw) for c in case_list]
    print(f"{gpu.gpu_name()}: predictions from {hw.name} peaks, ridge {hw.ridge:.0f} FLOP/byte")

    layer = qwen3_layer.Qwen3Layer(shape, "cuda")
    measured = {}
    with torch.inference_mode():
        for case in case_list:
            measured[case.name] = measure_in_process(torch, layer, case, args.calls)
            print(
                f"  measured {case.name}: wall "
                f"{measured[case.name]['wall_eager']['median_s'] * 1e6:.1f} us per layer"
            )
    del layer
    torch.cuda.empty_cache()

    nsys = None if args.no_nsys else run_nsys(case_list, args.calls)
    rows = build_rows(sheets, measured, nsys)

    print(
        f"\n{'case':<18} {'predicted':>10} {'kernels':>10} {'wall':>10} {'graph':>10} "
        f"{'busy':>6}   (microseconds per layer)"
    )
    for r in rows:
        k = r["nsys_layer_us"] or r["profiler_layer_us"]
        g = f"{r['wall_graph_us']:.1f}" if r["wall_graph_us"] else "failed"
        print(
            f"{r['case']['name']:<18} {r['predicted_us']:>10.1f} {k:>10.1f} "
            f"{r['wall_eager_us']:>10.1f} {g:>10} {r['gpu_busy_share']:>6.0%}"
        )
    misses = []
    for r in rows:
        for o in r["ops"]:
            if o["miss_over_2x"]:
                misses.append(
                    {
                        "case": r["case"]["name"],
                        "op": o["op"],
                        "bound": o["bound"],
                        "predicted_us": o["predicted_us"],
                        "ratio": o["ratio"],
                        "kernels_per_call": o["nsys_kernels_per_call"],
                        "top_kernels": o["nsys_top_kernels"],
                    }
                )
    print(f"\nOps that miss the prediction by more than 2x ({len(misses)}):")
    for m in misses:
        kernels = m["kernels_per_call"]
        print(
            f"  {m['case']:<18} {m['op']:<15} {m['bound']:>7}-bound  predicted "
            f"{m['predicted_us']:8.2f} us  measured/predicted {m['ratio']:6.2f}"
            + (f"  {kernels:.0f} kernels" if kernels else "")
        )
    memory_ops = [o for r in rows for o in r["ops"] if o["bound"] == "memory" and o["ratio"]]
    within = [o for o in memory_ops if not o["miss_over_2x"]]
    print(f"\nMemory-bound ops within 2x of the prediction: {len(within)} of {len(memory_ops)}")

    OUT.mkdir(parents=True, exist_ok=True)
    plot(rows, OUT / "step6_measure.png")
    result = {
        "gpu": gpu.gpu_name(),
        "hardware": hw.__dict__ | {"ridge": hw.ridge},
        "model": "one Qwen3-8B decoder layer, random bf16 weights (qwen3_layer.py)",
        "calls_per_profile": args.calls,
        "timing": "wall: median of 50 calls after 10 warm-up, synchronised; kernels: per call",
        "nsys": None if nsys is None else {k: v for k, v in nsys.items() if k != "cases"},
        "rows": rows,
        "misses_over_2x": misses,
        "memory_bound_ops_within_2x": {"within": len(within), "of": len(memory_ops)},
    }
    print(f"wrote {write_result(path, result)}")


if __name__ == "__main__":
    main()
