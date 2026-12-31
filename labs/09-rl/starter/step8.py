# Same as solution/step8.py: nothing to write in this file.
"""Step 8: synchronous against one-step and two-step off-policy lag.

Run with ./run.sh step8 on the GPU machine after step 6, or with --smoke on a laptop.

Runs `lag1` and `lag2` of tier1.toml, which differ from `main` only in the lag (and are 100
steps long), and sets them against the first 100 steps of `main` (lag 0, synchronous). With the
split layout the sampler then works on the next batch while the trainer trains, so a step can
take less wall-clock time; the samples are older. Plots reward against steps and against
wall-clock time, and reports each run's time per step, the lag it actually had (the sampler
always takes the newest adapter, so it can be below the limit), its reward at the end and its
reward when the fastest run finished. Writes step8_sync_async.json and step8_sync_async.png.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import curves, loop, rlconfig

RUNS = ("main", "lag1", "lag2")


def plot(runs: dict[str, list[dict]], path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for name, rows in runs.items():
        sm = curves.smooth([r["reward_mean"] for r in rows])
        label = {"main": "synchronous", "lag1": "lag 1", "lag2": "lag 2"}[name]
        left.plot([r["step"] for r in rows], sm, label=label)
        right.plot([r["elapsed_seconds"] / 60 for r in rows], sm, label=label)
    left.set_xlabel("optimizer step")
    right.set_xlabel("wall-clock minutes")
    left.set_ylabel("mean training reward (last 10 steps)")
    left.set_title("Step 8: reward per step")
    right.set_title("reward per minute")
    left.legend()
    fplot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    records = {name: loop.ensure(name, a.smoke, __package__) for name in RUNS}
    steps = cfg["runs"]["lag1"]["steps"]
    runs = {name: loop.metrics_of(root, name)[:steps] for name in RUNS}
    plot(runs, out / "step8_sync_async.png")
    summary = curves.sync_vs_async(runs, steps)
    result = {
        "summary": summary,
        "layout": cfg["runs"]["main"]["layout"],
        "runs": {
            k: {kk: vv for kk, vv in v.items() if kk != "skipped"} for k, v in records.items()
        },
        "curves": {
            n: [{k: r[k] for k in ("step", "reward_mean", "elapsed_seconds", "lag")} for r in rows]
            for n, rows in runs.items()
        },
    }
    for name, s in summary["runs"].items():
        print(name, s)
    print(f"wrote {write_result(out / 'step8_sync_async.json', result)}")


if __name__ == "__main__":
    main()
