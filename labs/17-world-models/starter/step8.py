# Same as solution/step8.py: nothing to write in this file.
"""Step 8: watch Dreamer imagine: DreamerV3 on Crafter for a few hours, then compare what its
world model imagines with what really happened.

Run with ./run.sh step8 on a Linux machine with an NVIDIA GPU (it uses the environment in
tier1-dreamer/, with JAX). The first run downloads DreamerV3's code into vendor/.

Training is the DreamerV3 README's command (`--configs crafter --run.train_ratio 32`) with
two changes: the logdir is fixed (outputs/dreamer/crafter) instead of a new timestamped
folder, so that running the step again resumes from the last checkpoint, and one extra
logger output saves the open-loop report videos losslessly (dreamer.py). Training stops
after --hours of training time (default 4), counted over all runs together.

Then, for every report DreamerV3 made while training (one every 5 minutes): the model
watched 16 real frames of 6 replayed sequences and imagined the next 16 from the actions
alone. The step measures the error of each imagined frame against the real one, by how
far ahead it is, and compares it with repeating the last real frame (dreamer.py,
horizon_errors). Writes results/step8_dreamer.json, a plot of the error by horizon early
and late in training (step8_error.png) and real against imagined frames from the last
report (step8_imagined.jpg). `--analyze-only` skips training and reads what is there.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from flab import plot, results_dir, write_result

from . import dreamer, pictures

OUT = results_dir(__package__)
LOGDIR = Path("outputs") / "dreamer" / "crafter"
SMOKE_LOGDIR = Path("outputs") / "dreamer" / "smoke"
HORIZONS = [1, 2, 4, 8, 16]


def report_summary(step: int, video: np.ndarray) -> dict:
    true, pred = dreamer.split_openloop(video)
    errs = dreamer.horizon_errors(true, pred)
    return {"step": step, "frames": int(true.shape[1]), "sequences": int(true.shape[0]), **errs}


def mean_curves(reports: list[dict]) -> dict:
    return {
        key: np.mean([r[key] for r in reports], axis=0).tolist()
        for key in ("watched", "imagined", "copy_last")
    }


def error_plot(groups: dict[str, dict], path: Path) -> None:
    plot.use_style()
    fig, ax = plot.plt.subplots()
    # Each group gets its own baseline (dashed, same colour): repeating the last real frame
    # of the same sequences, so every imagined curve is compared with its own.
    for i, (label, curves) in enumerate(groups.items()):
        h = np.arange(1, len(curves["imagined"]) + 1)
        ax.plot(h, curves["imagined"], marker="o", color=plot.COLORS[i], label=f"imagined, {label}")
        ax.plot(
            h,
            curves["copy_last"],
            linestyle="--",
            color=plot.COLORS[i],
            label="repeat last real frame, same reports",
        )
    ax.set_xlabel("frames into the imagined part")
    ax.set_ylabel("mean squared error per pixel (0 to 1 scale)")
    ax.set_title("DreamerV3 on Crafter: imagined against real frames")
    ax.legend(fontsize=8)
    plot.save(fig, path)


def frames_sheet(video: np.ndarray, path: Path, sequences: int = 3) -> None:
    true, pred = dreamer.split_openloop(video)
    ctx = true.shape[1] // 2
    picks = [ctx - 1] + [ctx - 1 + h for h in HORIZONS if ctx - 1 + h < true.shape[1]]
    rows, names = [], []
    for b in range(min(sequences, true.shape[0])):
        rows += [[true[b, t] for t in picks], [pred[b, t] for t in picks]]
        names += [f"seq {b} real", f"seq {b} model"]
    labels = ["last watched"] + [f"+{t - (ctx - 1)}" for t in picks[1:]]
    pictures.sheet(rows, path, width=128, row_labels=names, col_labels=labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, default=4.0, help="training time in all runs")
    parser.add_argument("--analyze-only", action="store_true", help="read results, don't train")
    parser.add_argument(
        "--replot",
        action="store_true",
        help="redraw step8_error.png from step8_dreamer.json alone (no logdir needed)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="DreamerV3's debug config (tiny networks) for 3 minutes, to outputs/",
    )
    args, extra = parser.parse_known_args()
    if args.replot:
        saved = json.loads((OUT / "step8_dreamer.json").read_text())["result"]
        error_plot(saved["curves"], OUT / "step8_error.png")
        print(f"redrew {OUT / 'step8_error.png'} from {OUT / 'step8_dreamer.json'}")
        return

    if args.smoke:
        logdir, out, hours = SMOKE_LOGDIR, Path("outputs") / "step8-smoke", 0.05
        platform = "cuda" if shutil.which("nvidia-smi") else "cpu"
        flags = ["--configs", "crafter", "debug", "--jax.platform", platform, *extra]
    else:
        logdir, out, hours = LOGDIR, OUT, args.hours
        flags = [*dreamer.README_FLAGS, *extra]

    training = None
    if not args.analyze_only:
        training = dreamer.run_training(logdir, hours, flags)
        print(f"training time so far: {training['seconds_total'] / 3600:.2f} h")

    raw = dreamer.load_reports(logdir)
    if not raw:
        raise SystemExit(f"no report videos in {logdir / 'openloop'} yet")
    reports = [report_summary(step, video) for step, video in raw]
    n = len(reports)
    late = reports[-max(1, n // 5) :]
    groups = {
        f"first report (step {reports[0]['step']:,})": mean_curves(reports[:1]),
        f"middle report (step {reports[n // 2]['step']:,})": mean_curves([reports[n // 2]]),
        f"last {len(late)} reports (from step {late[0]['step']:,})": mean_curves(late),
    }
    error_plot(groups, out / "step8_error.png")
    frames_sheet(raw[-1][1], out / "step8_imagined.jpg")

    scores = dreamer.read_jsonl(logdir / "scores.jsonl")
    metrics = dreamer.read_jsonl(logdir / "metrics.jsonl")
    ep = [s["episode/score"] for s in scores if "episode/score" in s]
    last_fps = next((m for m in reversed(metrics) if "fps/train" in m), {})
    result = {
        "code_commit": dreamer.DREAMER_COMMIT,
        "flags": flags,
        "logdir": str(logdir),
        "hours_requested": hours,
        "training": training,
        "training_seconds_total": dreamer.Budget(logdir / "flab_time.json").used,
        "env_steps_reached": max((m.get("step", 0) for m in metrics), default=None),
        "last_train_fps": last_fps.get("fps/train"),
        "last_policy_fps": last_fps.get("fps/policy"),
        "episodes": len(ep),
        "score_first_20_episodes": float(np.mean(ep[:20])) if ep else None,
        "score_last_20_episodes": float(np.mean(ep[-20:])) if ep else None,
        "reports": n,
        "curves": groups,
        "per_report": [
            {
                "step": r["step"],
                "watched_mean": float(np.mean(r["watched"])),
                "imagined": {h: r["imagined"][h - 1] for h in HORIZONS if h <= len(r["imagined"])},
                "copy_last": {
                    h: r["copy_last"][h - 1] for h in HORIZONS if h <= len(r["copy_last"])
                },
            }
            for r in reports
        ],
    }
    print(f"{n} reports; last: {result['per_report'][-1]}")
    print(f"wrote {write_result(out / 'step8_dreamer.json', result)}")


if __name__ == "__main__":
    main()
