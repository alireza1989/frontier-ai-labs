# Same as solution/step9.py: nothing to write in this file.
"""Step 9: the mismatch between the trainer's and vLLM's log-probabilities.

Run with ./run.sh step9 on the GPU machine after steps 6 and 8, or with --smoke on a laptop.

Every run logs, at every step, an estimate of KL(vLLM || trainer) over the tokens vLLM sampled
(grpo.mismatch_sums). This step runs `no_tis` (truncated importance sampling off) and `fp16`
(vLLM and the trainer in float16), which differ from `main` only in that setting, and plots the
KL and the reward of their 100 steps beside the first 100 of `main` and the two lag runs (whose
KL also includes how stale their samples are). The check: the KL stays small and steady. The
step lists the spikes (steps above 10 times the run's median) and the reward collapses (the
smoothed reward 0.2 below its best so far), and the collapses that start within 10 steps after a
spike. Writes step9_mismatch.json and step9_mismatch.png.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import curves, loop, rlconfig

RUNS = ("main", "no_tis", "fp16", "lag1", "lag2")


def plot(runs: dict[str, list[dict]], path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for name, rows in runs.items():
        steps = [r["step"] for r in rows]
        top.plot(steps, [r["mismatch_kl"] for r in rows], linewidth=1, label=name)
        bottom.plot(steps, curves.smooth([r["reward_mean"] for r in rows]), label=name)
    if any(r["mismatch_kl"] > 0 for rows in runs.values() for r in rows):
        top.set_yscale("log")
    top.set_ylabel("mismatch KL per token")
    top.set_title("Step 9: KL(vLLM || trainer) and reward")
    bottom.set_ylabel("mean reward (last 10 steps)")
    bottom.set_xlabel("optimizer step")
    top.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))  # beside the lines, not on them
    fplot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    records = {name: loop.ensure(name, a.smoke, __package__) for name in RUNS}
    steps = cfg["runs"]["no_tis"]["steps"]
    runs = {name: loop.metrics_of(root, name)[:steps] for name in RUNS}
    plot(runs, out / "step9_mismatch.png")
    per_run = {}
    for name, rows in runs.items():
        k = curves.kl_spikes(rows)
        drops = curves.collapses(rows)
        per_run[name] = {
            **k,
            "collapse_steps": drops,
            "spike_then_collapse": curves.aligned(k["spike_steps"], drops),
            "tis_over_cap_share_mean": sum(r["tis_over_cap_share"] for r in rows) / len(rows),
            "reward_last_20": sum(r["reward_mean"] for r in rows[-20:]) / len(rows[-20:]),
            "nonfinite_loss_steps": [r["step"] for r in rows if r["loss"] != r["loss"]],
            # steps whose update was skipped (nan or inf; float16's loss scaler skips on purpose)
            "skipped_update_steps": [r["step"] for r in rows if r.get("update_skipped")],
        }
    result = {
        "steps": steps,
        "per_run": per_run,
        "runs": {
            k: {kk: vv for kk, vv in v.items() if kk != "skipped"} for k, v in records.items()
        },
        "kl": {n: [r["mismatch_kl"] for r in rows] for n, rows in runs.items()},
        "reward": {n: [r["reward_mean"] for r in rows] for n, rows in runs.items()},
    }
    for name, r in per_run.items():
        print(name, {k: r[k] for k in ("median", "max", "spike_steps", "collapse_steps")})
    print(f"wrote {write_result(out / 'step9_mismatch.json', result)}")


if __name__ == "__main__":
    main()
