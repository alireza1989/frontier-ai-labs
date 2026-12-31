# Same as solution/step5.py: nothing to write in this file.
"""Step 5: two engines, two workloads. Serve Qwen3-8B with vLLM and with SGLang, replay a
unique-prompt trace and an agent trace at several arrival rates, and report TTFT, TPOT and
goodput (requests per second with TTFT under 1 s and TPOT under 50 ms).

Status: ran on 31 December 2026 on one H100 80 GB (results/step5_engines.json and
results/step5/); README.md says what the numbers show.

Run with ./run.sh step5 on a Linux machine with an NVIDIA GPU (an H100 for the lab's numbers).
`./run.sh step5 --plan` prints the server commands and the runs without starting anything,
and works on a laptop.

The traces are step 2's (workloads.py), at the same seed, replayed by loadgen.py against each
engine in turn: the client, the requests and their timing are identical, only the server
changes. Each run's arrival rate and repeat give it its own token ids (the salt), so no run
finds an earlier run's prompts in the cache.

- unique: `synthetic_trace`, log-normal prompts (median 500 tokens) with 5% long documents of
  8,000 to 16,000 tokens, log-normal outputs (median 150), Poisson arrivals.
- agent: `agent_trace`, sessions that share a 3,000-token system prompt and grow by an output
  and a tool answer each turn. It is synthetic (no recorded Harbor runs exist; see README).
  The trace's turn times are the earliest a turn may go out; a turn also waits for the
  session's previous reply, so when the server falls behind, the agents slow down too.

Every run writes its own file under results/step5/<engine>/, so a rerun after a spot VM was
taken back skips what is done. When all runs exist, step5_engines.json collects the summaries
and step5_engines.png plots them.
"""

from __future__ import annotations

import argparse
import random

from flab import write_result

from .engines import ENGINES, Server
from .loadgen import Turn, metric_deltas, replay, run_closed, sessions_from_trace, summarize
from .tier1 import MAX_MODEL_LEN, OUT, SMALL, TPOT_SLO, TTFT_SLO, done, load, stored
from .workloads import agent_trace, synthetic_trace

SEED = 1  # step 2's first seed

if SMALL:  # one L4, a few minutes per engine
    UNIQUE = dict(n=40, kwargs=dict(long_range=(2000, 4000), max_prompt=3000))
    AGENT = dict(n=6, kwargs=dict(system_len=1500, turns=(2, 4)))
    RATES = {"unique": (1.0, 2.0), "agent": (0.5,)}
else:
    UNIQUE = dict(n=600, kwargs={})
    AGENT = dict(n=100, kwargs={})
    RATES = {"unique": (2.0, 4.0, 8.0, 12.0), "agent": (0.25, 0.5, 1.0, 2.0)}
WORKLOADS = tuple(RATES)


def make_trace(workload: str, rate: float):
    """The trace of `workload` at `rate` (requests per second for unique prompts, new
    sessions per second for the agent trace)."""
    if workload == "unique":
        return synthetic_trace(UNIQUE["n"], rate, seed=SEED, **UNIQUE["kwargs"])
    return agent_trace(AGENT["n"], session_rate=rate, seed=SEED, **AGENT["kwargs"])


def warm_up(base_url: str, salt: str) -> None:
    """A few short requests first, one at a time and then 8 together, so the measured run
    doesn't pay for anything the engine does lazily on its first requests."""
    rng = random.Random(salt)

    def turns(n):
        return [
            Turn(f"w{i}", prompt=[rng.randrange(100, 150_000) for _ in range(256)], max_tokens=16)
            for i in range(n)
        ]

    run_closed(base_url, turns(3), 1)
    run_closed(base_url, turns(8), 8)


def measure(server: Server, workload: str, rate: float, repeat: int) -> dict:
    """Replay one trace against a running server and summarise it."""
    salt = f"{workload}-{rate}-rep{repeat}"
    sessions, dropped = sessions_from_trace(make_trace(workload, rate), salt, MAX_MODEL_LEN)
    warm_up(server.base_url, "warmup-" + salt)
    before = server.metrics()
    records, span = replay(server.base_url, sessions)
    after = server.metrics()
    summary = summarize(records, span, TTFT_SLO, TPOT_SLO)
    print(
        f"  {server.engine} {workload} rate {rate}: TTFT p50 {summary.get('ttft_p50_s', 0):.3f} s "
        f"p99 {summary.get('ttft_p99_s', 0):.3f} s, TPOT p50 {summary.get('tpot_p50_s', 0):.4f} s "
        f"p99 {summary.get('tpot_p99_s', 0):.4f} s, goodput "
        f"{summary.get('goodput_req_per_s', 0):.2f} req/s, cache share "
        f"{summary.get('prefix_hit_share', 0):.2f}, errors {summary['errors']}",
        flush=True,
    )
    return {
        "workload": workload,
        "rate": rate,
        "repeat": repeat,
        "salt": salt,
        "trace": {
            "seed": SEED,
            "sessions": len(sessions),
            "turns": sum(len(s) for s in sessions),
            "dropped_turns_too_long": dropped,
            "max_model_len": MAX_MODEL_LEN,
        },
        "targets": {"ttft_s": TTFT_SLO, "tpot_s": TPOT_SLO},
        "summary": summary,
        "server_counters": metric_deltas(before, after),
        "requests": [r.compact() for r in sorted(records, key=lambda r: r.sent)],
    }


def run_path(engine: str, workload: str, rate: float, repeat: int):
    return OUT / "step5" / engine / f"{workload}-rate{rate:g}-rep{repeat}.json"


def collect(engines, repeats: int) -> dict | None:
    """All runs' summaries in one table, or None while some are missing."""
    rows = []
    for engine in engines:
        for w in WORKLOADS:
            for rate in RATES[w]:
                for rep in range(repeats):
                    path = run_path(engine, w, rate, rep)
                    if not stored(path):
                        return None
                    row = {"engine": engine, "workload": w, "rate": rate, "repeat": rep}
                    rows.append(row | load(path)["summary"])
    return {"rows": rows}


def draw(table: dict, path) -> None:
    from flab import plot

    plot.use_style()
    metrics = [
        ("ttft_p50_s", "TTFT p50 (s)"),
        ("ttft_p99_s", "TTFT p99 (s)"),
        ("tpot_p50_s", "TPOT p50 (s)"),
        ("tpot_p99_s", "TPOT p99 (s)"),
        ("goodput_req_per_s", "goodput (req/s)"),
    ]
    fig, axes = plot.plt.subplots(len(WORKLOADS), len(metrics), figsize=(16, 7.5))
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    for i, w in enumerate(WORKLOADS):
        for j, (m, label) in enumerate(metrics):
            ax = axes[i][j]
            for color, engine in zip(plot.COLORS, ENGINES, strict=False):
                rows = [r for r in table["rows"] if r["engine"] == engine and r["workload"] == w]
                rows.sort(key=lambda r: r["rate"])
                xs = [r["rate"] for r in rows]
                ys = [r.get(m, float("nan")) for r in rows]
                if rows:
                    ax.plot(xs, ys, marker="o", color=color, label=engine)
            if m.startswith("ttft"):
                ax.set_yscale("log")
            ax.set_xlabel("sessions per second" if w == "agent" else "requests per second")
            ax.set_title(f"{w}: {label}", fontsize=9)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    plot.save(fig, path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--engines", nargs="+", default=list(ENGINES), choices=ENGINES)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--plan", action="store_true", help="print what would run, start nothing")
    args = p.parse_args(argv)

    for engine in args.engines:
        pending = [
            (w, rate, rep)
            for w in WORKLOADS
            for rate in RATES[w]
            for rep in range(args.repeats)
            if not stored(run_path(engine, w, rate, rep))
        ]
        server = Server(engine)
        print(f"{engine}: {len(pending)} runs to do. Server: {' '.join(server.cmd)}")
        for w, rate, rep in pending:
            trace = make_trace(w, rate)
            print(f"  {w} rate {rate} repeat {rep}: {len(trace)} requests")
        if args.plan or not pending:
            continue
        with server:
            info = server.info()
            for w, rate, rep in pending:
                path = run_path(engine, w, rate, rep)
                if done(path):
                    continue
                result = measure(server, w, rate, rep)
                result["server"] = info
                write_result(path, result)
    if args.plan:
        return
    table = collect(args.engines, args.repeats)
    if table is None:
        print("some runs are missing; rerun this step to finish them")
        return
    table["targets"] = {"ttft_s": TTFT_SLO, "tpot_s": TPOT_SLO}
    print(f"wrote {write_result(OUT / 'step5_engines.json', table)}")
    draw(table, OUT / "step5_engines.png")


if __name__ == "__main__":
    main()
