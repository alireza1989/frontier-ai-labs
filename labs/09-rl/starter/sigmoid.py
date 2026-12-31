# Starter version of solution/sigmoid.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Step 10: a ScaleRL-style sigmoid fitted to the start of a reward curve, to predict its plateau.

ScaleRL (Khatri et al., 2025, "The Art of Scaling Reinforcement Learning Compute for LLMs",
https://arxiv.org/abs/2510.13786) models reward against compute C as

    R(C) = R0 + (A - R0) / (1 + (C_mid / C) ** B)

where R0 is the starting reward, A the plateau the curve tends to, C_mid the compute at which
half of the gain is reached and B how steep the rise is. Here C is the number of optimizer
steps (every step has the same batch, so compute grows in proportion), and R is the mean
training reward of each step. The paper fits held-out reward against GPU-hours; this lab fits
the training reward the loop logs, which is noisier.

The prediction is made while the run trains: when it passes `fit_share` of its steps, the loop
fits the curve to those steps only and writes the prediction, with the date, to a file that is
never overwritten (`predict_and_freeze`). Step 10 compares it with the finished run.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from datetime import UTC, datetime
from pathlib import Path


def scalerl_curve(c, a: float, b: float, c_mid: float, r0: float):
    """R0 + (A - R0) / (1 + (C_mid / C) ** B), for a number or a numpy array of C > 0."""
    raise NotImplementedError("TODO: write scalerl_curve, see its docstring")


def fit(rewards: list[float], r0_steps: int = 5) -> dict:
    """Fit A, B and C_mid to per-step rewards (step s has compute C = s + 1), with R0 fixed at
    the mean of the first `r0_steps` rewards. A is kept between 0 and 1 (the reward's range),
    B between 0.1 and 10, C_mid between 1 and 100 times the number of steps given."""
    import numpy as np
    from scipy.optimize import curve_fit

    y = np.asarray(rewards, dtype=float)
    c = np.arange(1, len(y) + 1, dtype=float)
    r0 = float(y[:r0_steps].mean())
    start = [min(max(float(y[-max(1, len(y) // 5) :].mean()), 0.0), 1.0), 1.0, len(y) / 2]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # scipy warns when it can't estimate the covariance
            (a, b, c_mid), _ = curve_fit(
                lambda c_, a_, b_, m_: scalerl_curve(c_, a_, b_, m_, r0),
                c,
                y,
                p0=start,
                bounds=([0.0, 0.1, 1.0], [1.0, 10.0, 100.0 * len(y)]),
                maxfev=20000,
            )
    except (RuntimeError, ValueError) as err:
        return {"ok": False, "error": str(err), "r0": r0, "points": len(y)}
    resid = y - scalerl_curve(c, a, b, c_mid, r0)
    return {
        "ok": True,
        "r0": r0,
        "a": float(a),
        "b": float(b),
        "c_mid": float(c_mid),
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "points": len(y),
    }


def fit_steps(total_steps: int, share: float) -> int:
    """How many steps the prediction sees: `share` of the run, rounded up, at least 3."""
    return max(3, math.ceil(round(total_steps * share, 6)))


def predict_and_freeze(
    rewards: list[float], total_steps: int, path: Path, run: str, r0_steps: int
) -> dict | None:
    """Fit the first rewards and write the prediction to `path`, unless a prediction is already
    there (it is never replaced, so it stays a prediction). Returns what was written, or None."""
    path = Path(path)
    if path.exists():
        return None
    f = fit(rewards, r0_steps)
    record = {
        "predicted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run": run,
        "steps_seen": len(rewards),
        "total_steps": total_steps,
        "rewards_sha256": hashlib.sha256(json.dumps(rewards).encode()).hexdigest(),
        "fit": f,
        "predicted_plateau": f.get("a"),
        "predicted_reward_at_last_step": float(
            scalerl_curve(total_steps, f["a"], f["b"], f["c_mid"], f["r0"])
        )
        if f["ok"]
        else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.rename(path)
    return record
