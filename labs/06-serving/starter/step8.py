# Same as solution/step8.py: nothing to write in this file.
"""Step 8: close the loop. Measure TPOT against batch size on both engines, with bf16 and with
FP8 weights, at the two context lengths of step 4, set the measurements next to step 4's
predictions, and fix the cost model with a reason for each change.

Status: ran on 31 December 2026 on one H100 80 GB, both engines
(results/step8_cost_model_check.json and results/step8/).

Run with ./run.sh step8. `--plan` prints the runs and starts nothing; `--analyse` only redoes
the comparison from the result files that exist.

A point is a batch of B requests that decode together, each holding about C tokens of
context. To get there without the prefill of one request overlapping the decode of another,
the step first sends the B prompts with one output token each, which leaves them in the
prefix cache, and then sends all B again at once for 128 tokens: their prompts are now cache
hits, so all B start decoding within a few steps. The prompt is C - 64 tokens, so the context
averages C over the 128 decode steps, which is the context step 4's prediction is taken at.
The step time is read from the client's token times while all B are decoding
(loadgen.steady_step_time), and checked against the engine's own inter-token latency from
/metrics. Two repeats with different token ids.

Comparison and fix (analysis.py):

1. Step 4's predictions, read from results/step4_cost_model.json, which recomputing them from
   costmodel.tpot must reproduce: the prediction compared here is the one written down before
   any measurement.
2. A fit of two parameters per engine on the bf16 points at context 1,000, the share of
   bandwidth a decode step reaches and the fixed time per step. The bf16 points at context
   8,000 and every FP8 point are held out, and the brief's criterion (within 25% across batch
   sizes) is checked on them.

On a GPU other than an H100 (a dry run on an L4) the predictions come from the roofline with
that GPU's datasheet numbers, and nothing is compared with step 4's file.
"""

from __future__ import annotations

import argparse
import statistics as st
from dataclasses import replace
from pathlib import Path

from flab import write_result

from .analysis import errors, fit_bandwidth_and_overhead, step4_prediction
from .costmodel import bound, max_batch, tpot
from .engines import BASELINE, ENGINES, Server, with_knob
from .loadgen import TokenBook, Turn, metric_deltas, run_closed, steady_step_time
from .roofline import H100, L4, QWEN3_8B, Hardware, kv_capacity_tokens
from .step4 import GPU_PRICE as STEP4_PRICE
from .tier1 import GPU_PRICE, OUT, SMALL, gpu_name, load, stored

STEP4 = Path("results") / "step4_cost_model.json"  # the committed predictions, in every mode
CONTEXTS = (1000,) if SMALL else (1000, 8000)
BATCHES = (1, 4, 16) if SMALL else (1, 2, 4, 8, 16, 32, 64, 128, 256)
OUT_TOKENS = 64 if SMALL else 128
REPEATS = 2
FP8 = replace(QWEN3_8B, weight_bytes=1.0)  # step 4's "fp8 weights" model
WEIGHTS = {
    "bf16": (QWEN3_8B, BASELINE),
    "fp8 weights": (FP8, with_knob("fp8_weights", True)),
}
FIT_ON = ("bf16", 1000)  # weights and context of the points the fit uses


def hardware_for(name: str) -> tuple[Hardware, bool]:
    """The roofline's hardware for the GPU nvidia-smi names, and whether it is the H100 that
    step 4 predicted for."""
    if "H100" in name:
        return H100, True
    if "L4" in name:
        return L4, False
    raise ValueError(f"no roofline numbers for {name!r}; add them to roofline.py")


def batches_for(model, hw: Hardware, context: int) -> list[int]:
    """Step 4's batch sizes that fit in the KV cache the cost model predicts."""
    return [b for b in BATCHES if b <= max_batch(model, hw, context)]


def config_path(engine: str, weights: str):
    return OUT / "step8" / f"{engine}-{weights.replace(' ', '-')}.json"


def measure_point(server: Server, context: int, batch: int, repeat: int) -> dict:
    prompt_len = context - OUT_TOKENS // 2
    book = TokenBook(f"step8-{context}-{batch}-rep{repeat}")
    prompts = [book.segment(f"p{i}", prompt_len) for i in range(batch)]
    fill = [Turn(f"fill{i}", prompt=p, max_tokens=1) for i, p in enumerate(prompts)]
    run_closed(server.base_url, fill, min(batch, 64))
    turns = [Turn(f"r{i}", prompt=p, max_tokens=OUT_TOKENS) for i, p in enumerate(prompts)]
    before = server.metrics()
    records, wall = run_closed(server.base_url, turns, batch)
    counters = metric_deltas(before, server.metrics())
    steady = steady_step_time(records)
    itl_sum = counters.get(f"{server.engine}:inter_token_latency_seconds_sum")
    itl_n = counters.get(f"{server.engine}:inter_token_latency_seconds_count")
    good = [r for r in records if r.ok]
    row = {
        "context": context,
        "batch": batch,
        "repeat": repeat,
        "prompt_tokens": prompt_len,
        "output_tokens": OUT_TOKENS,
        "step_s": steady["step_s"],
        "window_s": steady["window_s"],
        "requests_in_window": steady["requests_in_window"],
        "client_tpot_median_s": st.median(r.tpot for r in good),
        "server_itl_mean_s": itl_sum / itl_n if itl_sum and itl_n else None,
        "cached_share": sum(r.cached_tokens for r in good) / sum(r.prompt_tokens for r in good),
        "errors": len(records) - len(good),
        "wall_s": wall,
    }
    print(
        f"  context {context} batch {batch:3} repeat {repeat}: step {row['step_s'] * 1000:.2f} ms"
        f" (server ITL {row['server_itl_mean_s']}), cache share {row['cached_share']:.2f}",
        flush=True,
    )
    return row


def usd_per_million(price_per_hour: float, batch: int, step_s: float) -> float:
    """Dollars per million output tokens when `batch` sequences each get a token every
    `step_s` seconds: the formula of costmodel.output_cost_per_million."""
    return price_per_hour / 3600 / (batch / step_s) * 1e6


def mean_points(rows: list[dict]) -> dict[tuple[int, int], list[float]]:
    """Measured step seconds by (batch, context), one value per repeat."""
    out: dict[tuple[int, int], list[float]] = {}
    for r in rows:
        out.setdefault((r["batch"], r["context"]), []).append(r["step_s"])
    return out


def analyse(engines, hw: Hardware, is_h100: bool) -> dict | None:
    step4 = load(STEP4) if is_h100 else None
    out: dict = {"hardware": hw.name, "compared_with_step4": is_h100, "engines": {}}
    for engine in engines:
        data = {}
        for weights in WEIGHTS:
            path = config_path(engine, weights)
            if not stored(path):
                print(f"{path} is missing; rerun this step to finish it")
                return None
            data[weights] = load(path)
        points = {w: mean_points(d["points"]) for w, d in data.items()}
        fit_points = [
            (b, c, st.mean(v))
            for (b, c), v in points[FIT_ON[0]].items()
            if c == FIT_ON[1] and bound(WEIGHTS[FIT_ON[0]][0], hw, b, c) == "memory"
        ]
        fitted = fit_bandwidth_and_overhead(WEIGHTS[FIT_ON[0]][0], hw, fit_points)
        rows, held_out = [], []
        for weights, (model, _) in WEIGHTS.items():
            for (b, c), v in sorted(points[weights].items(), key=lambda kv: (kv[0][1], kv[0][0])):
                measured = st.mean(v)
                if step4 is not None:
                    predicted = step4_prediction(step4, weights, c)[b]
                    recomputed = tpot(model, hw, b, c)
                    if abs(recomputed / predicted - 1) > 1e-9:
                        raise RuntimeError(
                            "step 4's file and costmodel.tpot disagree; rerun step 4"
                        )
                else:
                    predicted = tpot(model, hw, b, c)
                after = tpot(model, fitted, b, c)
                is_fit = weights == FIT_ON[0] and c == FIT_ON[1]
                row = {
                    "weights": weights,
                    "context": c,
                    "batch": b,
                    "measured_s": measured,
                    "repeats_s": v,
                    "predicted_before_s": predicted,
                    "error_before": predicted / measured - 1,
                    "predicted_after_s": after,
                    "error_after": after / measured - 1,
                    "used_in_fit": is_fit,
                    "usd_per_million_output_tokens_measured": usd_per_million(
                        GPU_PRICE, b, measured
                    ),
                    "usd_per_million_output_tokens_at_step4_price": usd_per_million(
                        STEP4_PRICE, b, measured
                    ),
                }
                rows.append(row)
                if not is_fit:
                    held_out.append(abs(row["error_after"]))
        servers = {w: d["server"] for w, d in data.items()}
        out["engines"][engine] = {
            "fitted": {"mbu": fitted.mbu, "overhead_s": fitted.overhead_s},
            "assumed": {"mbu": hw.mbu, "overhead_s": hw.overhead_s, "mfu": hw.mfu},
            "fit_points": len(fit_points),
            "rows": rows,
            "worst_abs_error_before": max(abs(r["error_before"]) for r in rows),
            "worst_abs_error_after_held_out": max(held_out) if held_out else None,
            "within_25_percent_held_out": bool(held_out) and max(held_out) <= 0.25,
            "check_errors_fitted_points": errors(WEIGHTS[FIT_ON[0]][0], fitted, fit_points),
            "kv_cache_tokens": {
                w: {
                    "engine": servers[w]["kv_cache_tokens"],
                    "cost_model": kv_capacity_tokens(WEIGHTS[w][0], hw),
                }
                for w in WEIGHTS
            },
        }
        e = out["engines"][engine]
        print(
            f"{engine}: fitted mbu {fitted.mbu:.3f} (assumed {hw.mbu}), overhead "
            f"{fitted.overhead_s * 1000:.2f} ms (assumed {hw.overhead_s * 1000:.2f}); worst error "
            f"before {e['worst_abs_error_before']:.0%}, after on held-out points "
            f"{e['worst_abs_error_after_held_out']}"
        )
    out["gpu_price_usd_per_hour"] = GPU_PRICE
    out["step4_example_price_usd_per_hour"] = STEP4_PRICE
    return out


def draw(out: dict, path) -> None:
    from flab import plot

    plot.use_style()
    engines = list(out["engines"])
    fig, axes = plot.plt.subplots(
        len(engines), len(CONTEXTS), figsize=(5 * len(CONTEXTS), 3.8 * len(engines)), squeeze=False
    )
    fig.subplots_adjust(hspace=0.35)
    for i, engine in enumerate(engines):
        for j, c in enumerate(CONTEXTS):
            ax = axes[i][j]
            for color, weights in zip(plot.COLORS, WEIGHTS, strict=False):
                rows = [
                    r
                    for r in out["engines"][engine]["rows"]
                    if r["weights"] == weights and r["context"] == c
                ]
                xs = [r["batch"] for r in rows]
                ax.plot(
                    xs,
                    [r["measured_s"] * 1000 for r in rows],
                    "o",
                    color=color,
                    label=f"{weights} measured",
                )
                ax.plot(
                    xs,
                    [r["predicted_before_s"] * 1000 for r in rows],
                    "--",
                    color=color,
                    label=f"{weights} step 4",
                )
                ax.plot(
                    xs,
                    [r["predicted_after_s"] * 1000 for r in rows],
                    "-",
                    color=color,
                    label=f"{weights} after fit",
                )
            ax.set_xscale("log", base=2)
            ax.set_xlabel("batch size")
            ax.set_ylabel("TPOT (ms)")
            ax.set_title(f"{engine}, context {c}", fontsize=10)
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--engines", nargs="+", default=list(ENGINES), choices=ENGINES)
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    p.add_argument("--analyse", action="store_true", help="only compare the existing results")
    p.add_argument("--gpu", help="the GPU to predict for, if nvidia-smi is not there (H100, L4)")
    args = p.parse_args(argv)
    gpu = args.gpu or gpu_name() or "H100"
    hw, is_h100 = hardware_for(gpu)
    print(f"GPU {gpu}: predictions for {hw.name}" + ("" if is_h100 else ", not step 4's H100"))

    for engine in args.engines:
        for weights, (model, knobs) in WEIGHTS.items():
            path = config_path(engine, weights)
            rows = load(path)["points"] if stored(path) else []
            have = {(r["context"], r["batch"], r["repeat"]) for r in rows}
            todo = [
                (c, b, rep)
                for rep in range(REPEATS)
                for c in CONTEXTS
                for b in batches_for(model, hw, c)
                if (c, b, rep) not in have
            ]
            server = Server(engine, knobs)
            print(f"{engine} {weights}: {len(todo)} points to do. Server: {' '.join(server.cmd)}")
            if args.plan or args.analyse or not todo:
                continue
            with server:
                info = server.info()
                run_closed(server.base_url, [Turn("w", prompt=[1000] * 256, max_tokens=16)], 1)
                for c, b, rep in todo:
                    try:
                        rows.append(measure_point(server, c, b, rep))
                    except ValueError as e:  # the batch never decoded together: say so, go on
                        print(f"  context {c} batch {b} repeat {rep}: {e}; not recorded")
                        continue
                    result = {
                        "engine": engine,
                        "weights": weights,
                        "gpu": gpu,
                        "server": info,
                        "points": rows,
                    }
                    write_result(path, result)
    if args.plan:
        return
    out = analyse(args.engines, hw, is_h100)
    if out is None:
        return
    print(f"wrote {write_result(OUT / 'step8_cost_model_check.json', out)}")
    draw(out, OUT / "step8_cost_model_check.png")


if __name__ == "__main__":
    main()
