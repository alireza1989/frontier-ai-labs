# Same as solution/step6.py: nothing to write in this file.
"""Step 6: train Qwen3-1.7B on the SQL tasks with GRPO, LoRA and vLLM.

Run with ./run.sh step6 on the GPU machine (two GPUs for the split layout in tier1.toml), or
./run.sh step6 --smoke on a laptop (a tiny random model on the CPU).

First the base model answers every training task 8 times with the training sampling settings,
and the tasks it solves between 20% and 80% of the time become the training set (the brief's
band from step 3, measured again here at full precision and temperature 1). Then the `main` run
of tier1.toml trains on them: 200 steps of 16 prompts x 8 samples, synchronous, with truncated
importance sampling. The check: the mean training reward of steps 30 to 49 is above that of
steps 0 to 9 by more than twice its standard error. Writes step6_train.json and step6_reward.png.
A stopped run resumes from its last checkpoint when the step is run again.
"""

from __future__ import annotations

import argparse

from flab import write_result

from . import curves, loop, rlconfig


def plot(rows: list[dict], path) -> None:
    import matplotlib.pyplot as plt

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots()
    steps = [r["step"] for r in rows]
    reward = [r["reward_mean"] for r in rows]
    ax.plot(steps, reward, alpha=0.35, linewidth=1, label="mean reward per step")
    ax.plot(steps, curves.smooth(reward), label="mean of the last 10 steps")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("mean training reward")
    ax.set_title("Step 6: training reward, run main")
    ax.legend()
    fplot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rlconfig.load(a.smoke)  # checks tier1.toml before anything runs
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    calib = loop.ensure_calibration(a.smoke, __package__)
    print(f"calibration: {len(calib['selected'])} of {calib['tasks']} tasks in the band")
    record = loop.ensure("main", a.smoke, __package__)
    rows = loop.metrics_of(root, "main")
    check = curves.rises(rows)
    plot(rows, out / "step6_reward.png")
    result = {
        "calibration": {k: v for k, v in calib.items() if k not in ("settings_digest", "skipped")},
        "run": {k: v for k, v in record.items() if k != "skipped"},
        "check_reward_rises": check,
        "curve": [
            {k: r[k] for k in ("step", "reward_mean", "pass_rate", "groups_with_zero_advantage")}
            for r in rows
        ],
    }
    print("check:", check)
    print(f"wrote {write_result(out / 'step6_train.json', result)}")


if __name__ == "__main__":
    main()
