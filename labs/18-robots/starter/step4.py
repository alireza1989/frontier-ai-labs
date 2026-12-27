# Same as solution/step4.py: nothing to write in this file.
"""Step 4: add latency. Delay every inference by 0, 100, 200 and 400 ms.

Run with ./run.sh step4 (about 15 minutes on an M1 Pro). Needs the ACT chunk-50 policy from
step 2. Writes step4_latency.json and step4_latency.png.

The delay is simulated: one simulator step is 100 ms, so the delays are 0, 1, 2 and 4 steps
(rollout.py explains what the robot does during them). The policy runs 25 of its 50 actions per
inference rather than all 50, because the asynchronous loop throws away the first `delay`
actions of each chunk and needs room behind them: with all 50 in use there would be nothing
left to run once the next chunk is late. That setting is not a retrain; it is how many actions
of the same chunk are used.

Check: with 0 ms the synchronous and asynchronous loops are the same schedule, and the
result file says whether every episode came out the same.
"""

from __future__ import annotations

import numpy as np

from flab import plot, results_dir, write_result

from . import policies, rollout
from .shared import MAX_STEPS, SMALL, STEP_MS, WORK, seeds, show, summarise
from .train import checkpoint

OUT = results_dir(__package__)
DELAYS_MS = [0, 100, 200, 400]
CHUNK, N_PLAY = 50, 25


def draw(rows: list[dict], path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, ci, label, scale in (
        (axes[0], "success_rate", "success_wilson_95", "success rate (95% Wilson)", 100),
        (axes[1], "mean_max_reward", "mean_max_reward_95", "mean best coverage reward (95%)", 1),
    ):
        for color, mode in zip(plot.COLORS[1:], ("sync", "async"), strict=False):
            pts = [r for r in rows if r["mode"] == mode]
            y = [scale * r[key] for r in pts]
            lo = [scale * (r[key] - r[ci][0]) for r in pts]
            hi = [scale * (r[ci][1] - r[key]) for r in pts]
            ax.errorbar(
                [r["delay_ms"] for r in pts],
                y,
                yerr=[lo, hi],
                marker="o",
                color=color,
                capsize=3,
                label=mode,
            )
        ax.set_xlabel("added latency per inference (ms)")
        ax.set_ylabel(label, fontsize=8)
        ax.set_xticks(DELAYS_MS)
    axes[0].legend()
    plot.save(fig, path)


def main() -> None:
    ckpt = checkpoint(WORK / f"act_chunk{CHUNK}")
    if not ckpt.exists():
        raise SystemExit(f"No policy at {ckpt}. Run step 2 first.")
    policy, pre, post = policies.load_policy(ckpt)
    predict = policies.make_predict(policy, pre, post)
    env = rollout.make_env(MAX_STEPS)
    rows, episodes = [], {}
    for delay_ms in DELAYS_MS:
        for mode in ("sync", "async"):
            eps = rollout.evaluate(
                env,
                predict,
                seeds(),
                delay=delay_ms // STEP_MS,
                mode=mode,
                n_action_steps=N_PLAY,
                max_steps=MAX_STEPS,
            )
            episodes[(delay_ms, mode)] = eps
            s = summarise(eps) | {
                "delay_ms": delay_ms,
                "delay_steps": delay_ms // STEP_MS,
                "mode": mode,
            }
            show(f"{delay_ms:3} ms {mode}", s)
            rows.append(s)
    pairs = list(zip(episodes[(0, "sync")], episodes[(0, "async")], strict=True))
    # Same actions, same outcome. Rewards are compared to 1e-9: the coverage is a geometric
    # computation whose last digit can differ between runs of the same actions.
    same = all(
        a.success == b.success
        and a.steps == b.steps
        and np.array_equal(a.actions, b.actions)
        and abs(a.max_reward - b.max_reward) < 1e-9
        for a, b in pairs
    )
    print(f"0 ms: synchronous and asynchronous episodes identical: {same}")
    draw(rows, OUT / "step4_latency.png")
    for r in rows:
        r.pop("per_episode")
    result = {
        "policy": f"act_chunk{CHUNK}",
        "actions_run_per_inference": N_PLAY,
        "step_ms": STEP_MS,
        "zero_delay_identical": same,
        "rows": rows,
        "small": SMALL,
    }
    print(f"wrote {write_result(OUT / 'step4_latency.json', result)}")


if __name__ == "__main__":
    main()
