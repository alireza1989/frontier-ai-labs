# Same as solution/step3.py: nothing to write in this file.
"""Step 3: vary the chunk size. Retrain ACT with chunks of 1, 10 and 50 actions.

Run with ./run.sh step3 (about 24 minutes on an M1 Pro: two more ACT trainings of 10 minutes,
and three evaluations; the chunk-50 policy is the one from step 2). Writes step3_chunks.json,
step3_chunks.png and logs in step3_logs/.

ACT's chunk length is `--policy.chunk_size`. Here `--policy.n_action_steps` is set to the
same number, so a chunk of 1 looks and thinks at every step, and a chunk of 50 runs 5 seconds
of motion between looks. Everything else is the same as in step 2: same data, same 2,000
steps, same 50 starting positions.
"""

from __future__ import annotations

from flab import plot, results_dir, write_result

from . import train
from .shared import SMALL, STEPS, WORK, evaluate_checkpoint, show

OUT = results_dir(__package__)
CHUNKS = [1, 10, 50]


def ensure(chunk: int):
    name = f"act_chunk{chunk}"
    out = WORK / name
    seconds = None
    if not train.checkpoint(out).exists():
        cmd = train.train_command("act", out, STEPS, chunk=chunk)
        seconds = train.run_training(cmd, OUT / "step3_logs" / f"{name}.log")
    return train.checkpoint(out), seconds


def draw(rows: list[dict], path) -> None:
    plot.use_style()
    fig, axes = plot.plt.subplots(1, 3, figsize=(12, 3.8))
    xs = [r["chunk"] for r in rows]
    panels = (
        ("success_rate", "success_wilson_95", "success rate (50 episodes, 95% Wilson)", 100),
        ("mean_max_reward", "mean_max_reward_95", "mean best coverage reward (95% interval)", 1),
        ("smoothness", "smoothness_95", "roughness: mean second difference (lower is smoother)", 1),
    )
    for ax, (key, ci, label, scale) in zip(axes, panels, strict=True):
        y = [scale * r[key] for r in rows]
        lo = [y[i] - scale * rows[i][ci][0] for i in range(len(rows))]
        hi = [scale * rows[i][ci][1] - y[i] for i in range(len(rows))]
        ax.errorbar(xs, y, yerr=[lo, hi], marker="o", color=plot.COLORS[1], capsize=3)
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel("ACT chunk size (actions per inference)")
        ax.set_ylabel(label, fontsize=8)
    plot.save(fig, path)


def main() -> None:
    rows = []
    for chunk in CHUNKS:
        ckpt, seconds = ensure(chunk)
        s = evaluate_checkpoint(ckpt) | {
            "chunk": chunk,
            "training_steps": STEPS,
            "training_seconds": seconds,
        }
        show(f"ACT chunk {chunk}", s)
        rows.append(s)
    draw(rows, OUT / "step3_chunks.png")
    for r in rows:
        r.pop("per_episode")
    print(f"wrote {write_result(OUT / 'step3_chunks.json', {'rows': rows, 'small': SMALL})}")


if __name__ == "__main__":
    main()
