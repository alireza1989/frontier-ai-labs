# Same as solution/step2.py: nothing to write in this file.
"""Step 2: compare static, continuous and chunked-prefill batching on synthetic traces.

Run with ./run.sh step2 (about a minute). Writes step2_simulation.json and two figures.

Every number comes from the simulator with a roofline for Qwen3-8B on an H100 whose
efficiencies are assumptions (roofline.py). It shows how the scheduling policies compare in
that model; it does not predict what vLLM or SGLang do on a real H100. Tier 1 checks that.

Traces: unique prompts, log-normal lengths, Poisson arrivals, and a share of long (8,000 to
16,000 token) prompts. TTFT is the time from arrival to the first token. TPOT is a request's
mean time per output token after the first, so a stall while someone else's prompt is
processed counts toward it. ITL (inter-token latency) is the gap between two consecutive
tokens of one request, pooled over all requests; its far tail shows single stalls that a mean
hides. Goodput counts requests per second with TTFT under 1 s and TPOT under 50 ms.
"""

from __future__ import annotations

import numpy as np

from flab import plot, results_dir, write_result

from .shared import HARDWARE, MAIN_RATE, MODEL, N_REQUESTS, RATES, SEEDS, SMALL
from .simulator import SimConfig, simulate
from .workloads import agent_trace, synthetic_trace

OUT = results_dir(__package__)
STATIC_BATCH = 64
BUDGETS = (256, 512, 1024, 2048, 4096, 16384)
CONFIGS = {
    "static": SimConfig("static", max_seqs=STATIC_BATCH),
    "continuous": SimConfig("continuous"),
    "chunked 2048": SimConfig("chunked", token_budget=2048),
    "chunked 512": SimConfig("chunked", token_budget=512),
}
KEYS = (
    "ttft_p50_s",
    "ttft_p99_s",
    "tpot_p50_s",
    "tpot_p99_s",
    "itl_p99_s",
    "itl_p999_s",
    "itl_max_s",
    "goodput_req_per_s",
    "output_tokens_per_s",
)


def run(cfg: SimConfig, trace) -> dict:
    return simulate(MODEL, HARDWARE, cfg, trace).summary()


def across_seeds(cfg: SimConfig, **trace_kwargs) -> dict:
    """Mean over seeds of each metric, and the lowest and highest seed."""
    runs = [run(cfg, synthetic_trace(N_REQUESTS, seed=s, **trace_kwargs)) for s in SEEDS]
    return {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "min": min(r[k] for r in runs),
            "max": max(r[k] for r in runs),
        }
        for k in KEYS
    }


def table(
    rows: dict[str, dict],
    keys=("ttft_p50_s", "ttft_p99_s", "tpot_p99_s", "itl_p999_s", "goodput_req_per_s"),
) -> None:
    print(f"  {'':14}" + "".join(f"{k:>20}" for k in keys))
    for name, r in rows.items():
        print(f"  {name:14}" + "".join(f"{r[k]['mean']:20.4f}" for k in keys), flush=True)


def draw_main(rows: dict[str, dict], path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (key, title) in zip(
        axes,
        (
            ("ttft_p99_s", "TTFT, p99 (s)"),
            ("tpot_p99_s", "TPOT, p99 (s)"),
            ("itl_max_s", "Longest gap between tokens (s)"),
        ),
        strict=True,
    ):
        names = list(rows)
        ax.bar(
            range(len(names)),
            [rows[n][key]["mean"] for n in names],
            color=plot.COLORS[: len(names)],
        )
        ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
        ax.set_title(title)
        if key == "ttft_p99_s":
            ax.set_yscale("log")
    fig.suptitle(
        f"Rate {MAIN_RATE:g} requests/s, {N_REQUESTS} requests, mean of {len(SEEDS)} seed(s)",
        x=0.01,
        y=1.05,
        ha="left",
    )
    plot.save(fig, path)


def draw_sweeps(rates: dict, budgets: dict, path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 3, figsize=(11, 3.8))
    for color, name in zip(plot.COLORS, ("continuous", "chunked 2048"), strict=False):
        r = rates[name]
        axes[0].plot(
            RATES, [r[str(x)]["tpot_p99_s"] for x in RATES], marker="o", color=color, label=name
        )
    axes[0].set_xlabel("arrival rate (requests/s)")
    axes[0].set_ylabel("TPOT, p99 (s)")
    axes[0].legend()
    xs = list(budgets)
    axes[1].plot(
        xs,
        [budgets[b]["itl_max_s"] for b in xs],
        marker="o",
        color=plot.COLORS[0],
        label="longest gap between tokens",
    )
    axes[1].plot(
        xs,
        [budgets[b]["tpot_p99_s"] for b in xs],
        marker="o",
        color=plot.COLORS[1],
        label="TPOT, p99",
    )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("chunked prefill token budget per step")
    axes[1].set_ylabel("seconds")
    axes[1].legend()
    axes[2].plot(
        xs,
        [budgets[b]["ttft_p99_s"] for b in xs],
        marker="o",
        color=plot.COLORS[2],
        label="TTFT, p99",
    )
    axes[2].plot(
        xs,
        [budgets[b]["ttft_p50_s"] for b in xs],
        marker="o",
        color=plot.COLORS[3],
        label="TTFT, p50",
    )
    axes[2].set_xscale("log", base=2)
    axes[2].set_xlabel("chunked prefill token budget per step")
    axes[2].set_ylabel("seconds")
    axes[2].legend()
    plot.save(fig, path)


def main() -> None:
    print(f"Main comparison: rate {MAIN_RATE:g}/s, {N_REQUESTS} requests, seeds {SEEDS}")
    main_rows = {name: across_seeds(cfg, rate=MAIN_RATE) for name, cfg in CONFIGS.items()}
    table(main_rows)

    print("Control: the same comparison with no long prompts")
    no_long = {
        name: across_seeds(CONFIGS[name], rate=MAIN_RATE, long_share=0.0)
        for name in ("continuous", "chunked 2048", "chunked 512")
    }
    table(no_long)

    print("Arrival rate sweep (first seed)")
    rates = {}
    for name in ("static", "continuous", "chunked 2048"):
        rates[name] = {
            str(x): run(CONFIGS[name], synthetic_trace(N_REQUESTS, rate=x, seed=SEEDS[0]))
            for x in RATES
        }
        print(
            f"  {name}: TTFT p99 "
            + ", ".join(f"{rates[name][str(x)]['ttft_p99_s']:.2f}" for x in RATES),
            flush=True,
        )

    print("Chunk size sweep (first seed, main rate)")
    trace = synthetic_trace(N_REQUESTS, rate=MAIN_RATE, seed=SEEDS[0])
    budgets = {b: run(SimConfig("chunked", token_budget=b), trace) for b in BUDGETS}
    for b, r in budgets.items():
        print(
            f"  budget {b:6}: TTFT p99 {r['ttft_p99_s']:.3f}  TPOT p99 {r['tpot_p99_s']:.4f}  "
            f"longest gap {r['itl_max_s']:.3f}",
            flush=True,
        )

    print("Static batch size sweep (first seed, main rate)")
    statics = {b: run(SimConfig("static", max_seqs=b), trace) for b in (8, 16, 32, 64, 256)}
    for b, r in statics.items():
        print(
            f"  batch {b:4}: TTFT p50 {r['ttft_p50_s']:.1f} s  "
            f"goodput {r['goodput_req_per_s']:.3f}",
            flush=True,
        )

    print("Agent trace (shared system prompt, growing history): prefix caching off and on")
    n_sessions = 20 if SMALL else 150
    agent = agent_trace(n_sessions, session_rate=0.5, seed=SEEDS[0])
    agent_rows = {}
    for policy in ("continuous", "chunked"):
        for caching in (False, True):
            cfg = SimConfig(policy, prefix_caching=caching, token_budget=2048)
            r = run(cfg, agent)
            agent_rows[f"{policy}, prefix cache {'on' if caching else 'off'}"] = r
            print(
                f"  {policy:10} cache {'on ' if caching else 'off'}: "
                f"TTFT p50 {r['ttft_p50_s']:.3f} p99 {r['ttft_p99_s']:.3f}  "
                f"hit share {r['prefix_hit_share']:.2f}  goodput {r['goodput_req_per_s']:.2f}",
                flush=True,
            )

    print("Memory pressure: an 8,000-token KV pool (preemption by recompute)")
    small_pool = SimConfig("continuous", num_blocks=500)
    pressure = {
        "no_cache": run(
            small_pool,
            synthetic_trace(
                N_REQUESTS, rate=MAIN_RATE, seed=SEEDS[0], max_prompt=4000, long_share=0.0
            ),
        ),
    }
    print(f"  preemptions: {pressure['no_cache']['preemptions']}", flush=True)

    draw_main(main_rows, OUT / "step2_policies.png")
    draw_sweeps(rates, {b: budgets[b] for b in BUDGETS}, OUT / "step2_sweeps.png")
    path = write_result(
        OUT / "step2_simulation.json",
        {
            "model": MODEL.name,
            "hardware_assumed": HARDWARE.name,
            "hardware_note": "A roofline with assumed efficiencies, not a measurement.",
            "requests": N_REQUESTS,
            "seeds": list(SEEDS),
            "main_rate": MAIN_RATE,
            "slo": {"ttft_s": 1.0, "tpot_s": 0.05},
            "configs": {k: vars(v) for k, v in CONFIGS.items()},
            "main": main_rows,
            "no_long_prompts": no_long,
            "rate_sweep": rates,
            "chunk_budget_sweep": {str(b): r for b, r in budgets.items()},
            "static_batch_sweep": {str(b): r for b, r in statics.items()},
            "agent_trace": agent_rows,
            "memory_pressure": pressure,
        },
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
