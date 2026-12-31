# Same as solution/step10.py: nothing to write in this file.
"""Step 10: compare the plateau predicted from the first 30% of `main` with how it ended.

Run with ./run.sh step10 after step 6, or with --smoke on a laptop.

The prediction is not made here: the training loop fits the ScaleRL sigmoid (sigmoid.py) to the
first 30% of `main`'s steps as soon as it gets there, and writes step10_prediction.json with the
date, before any later step exists. That file is never overwritten. This step reads it, takes the
actual plateau as the mean reward of the last 10% of the steps, fits the same curve to the whole
run for comparison, and plots both. Writes step10_plateau.json and step10_plateau.png.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from flab import write_result

from . import curves, loop, rlconfig, sigmoid


def plot(rows, prediction, full, path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    from flab import plot as fplot

    fplot.use_style()
    fig, ax = plt.subplots()
    steps = [r["step"] for r in rows]
    reward = [r["reward_mean"] for r in rows]
    ax.plot(steps, reward, alpha=0.35, linewidth=1, label="mean reward per step")
    c = np.arange(1, len(rows) + 1)
    for name, f, style in (
        ("predicted from the first 30%", prediction["fit"], "--"),
        ("fitted to the whole run", full, ":"),
    ):
        if f["ok"]:
            ax.plot(
                c - 1,
                sigmoid.scalerl_curve(c, f["a"], f["b"], f["c_mid"], f["r0"]),
                style,
                label=name,
            )
    ax.axvline(prediction["steps_seen"] - 0.5, color="#c2c2c2", linewidth=1)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("mean training reward")
    ax.set_title("Step 10: predicted and actual plateau, run main")
    ax.legend()
    fplot.save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = rlconfig.load(a.smoke)
    root, out = rlconfig.root(__package__, a.smoke), rlconfig.results(__package__, a.smoke)
    s = cfg["sigmoid"]
    name = s["run"]
    if not loop.finished(root, name):
        raise SystemExit(f"run {name} has not finished: run step 6 first")
    path = out / "step10_prediction.json"
    if not path.exists():
        raise SystemExit(
            f"{path} is missing: the training loop writes it at {s['fit_share']:.0%} of the run. "
            "A prediction made now, with the whole curve in view, would not be a prediction."
        )
    prediction = json.loads(path.read_text())
    rows = loop.metrics_of(root, name)
    reward = [r["reward_mean"] for r in rows]
    seen = json.dumps(reward[: prediction["steps_seen"]])
    if hashlib.sha256(seen.encode()).hexdigest() != prediction["rewards_sha256"]:
        raise SystemExit(
            f"{path} was made from other rewards than this run's first "
            f"{prediction['steps_seen']} steps (a rerun?); it can't be compared with this run"
        )
    tail = max(1, round(len(reward) * s["plateau_share"]))
    actual = sum(reward[-tail:]) / tail
    full = sigmoid.fit(reward, s["r0_steps"])
    plot(rows, prediction, full, out / "step10_plateau.png")
    result = {
        "prediction": prediction,
        "actual_plateau": actual,
        "actual_plateau_steps": [len(reward) - tail, len(reward) - 1],
        "predicted_minus_actual": prediction["predicted_plateau"] - actual
        if prediction["predicted_plateau"] is not None
        else None,
        "predicted_reward_at_last_step": prediction["predicted_reward_at_last_step"],
        "smoothed_reward_at_last_step": curves.smooth(reward)[-1],
        "fit_to_whole_run": full,
    }
    print({k: v for k, v in result.items() if k != "prediction"})
    print(f"wrote {write_result(out / 'step10_plateau.json', result)}")


if __name__ == "__main__":
    main()
