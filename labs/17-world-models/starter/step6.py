# Same as solution/step6.py: nothing to write in this file.
"""Step 6: stress Matrix-Game 3.0's memory: walk away from an object and come back, 20 times.

Run with ./run.sh step6 on a Linux machine with an NVIDIA GPU (tier1-matrixgame/), after
step 5 or `./run.sh mg-download`.

Every trial starts from the same picture (demo 005, the pink graffiti in an alley) with the
same prompt, and follows the same path (camera.py's MEMORY_PATH): 8 still frames, a
180 degree turn to the right, 48 frames walking away, another 180 degree turn to face the
graffiti, 48 frames walking back. The camera is then exactly where it started, and stays
still for the last 33 frames of the 9-chunk video (377 frames). Only the seed changes, so
the 20 trials differ only in the model's random noise (the brief's check: same object,
path and number of steps each time).

Five control trials use the same picture, prompt and length with the camera never moving.
memory.py explains the score and the failure rule. The model setting is step 5's "readme"
(int8, MG-LightVAE).

Each trial is saved to outputs/step6/ as soon as it is done, so a rerun skips finished
trials. Writes results/step6_memory.json, a contact sheet (step6_memory.jpg) and a plot of
the similarity along the path (step6_similarity.png). If results/step6_labels.json exists
(a label per walk trial: "same", "changed" or "gone", given after looking at the sheet), it
also reports the failure rate from those labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flab import plot, results_dir, write_result

from . import camera, memory, mg, pictures

OUT = results_dir(__package__)
WORK = Path("outputs") / "step6"
CHUNKS = 9
WALK_SEEDS = list(range(20))
CONTROL_SEEDS = list(range(100, 105))
STARTS = camera.segment_starts(camera.MEMORY_PATH)  # [0, 8, 128, 176, 296, 344]
BEFORE = STARTS[1]  # the last still frame before turning
AWAY = STARTS[2] + 24  # halfway along the walk away, facing away from the graffiti
BACK = STARTS[-1]  # the camera is back in its starting pose from here on
SHEET_FRAMES = {"input": None, "before": BEFORE, "away": AWAY, "back+8": BACK + 8}


def trial_name(kind: str, seed: int) -> str:
    return f"{kind}_{seed:03d}"


def actions(kind: str):
    total = camera.num_frames(CHUNKS)
    if kind == "walk":
        return camera.script(camera.MEMORY_PATH, total)
    return camera.script([], total)


def run_trial(runner, embedder, image, prompt, kind: str, seed: int, work: Path) -> dict:
    keyboard, mouse = actions(kind)
    roll = runner.rollout(image, prompt, seed, CHUNKS, keyboard, mouse)
    reference = memory.crop(np.asarray(image))
    crops = [memory.crop(f) for f in roll.frames]
    emb = embedder([reference, *crops])
    sims = memory.cosine(emb[1:], emb[0])
    record = {
        "trial": trial_name(kind, seed),
        "kind": kind,
        "seed": seed,
        "frames": int(len(roll.frames)),
        "actions": "MEMORY_PATH" if kind == "walk" else "still",
        "similarity": [round(float(s), 5) for s in sims],
        "before": float(sims[BEFORE]),
        "away": float(sims[AWAY]),
        "return_score": memory.return_similarity(sims, BACK),
        "seconds": roll.total_seconds,
        "chunks": roll.chunks,
    }
    small = [pictures.shrink(reference, 168)]
    small += [pictures.shrink(crops[f], 168) for f in list(SHEET_FRAMES.values())[1:]]
    np.savez_compressed(work / f"{record['trial']}.npz", crops=np.stack(small))
    if seed in (WALK_SEEDS[0], CONTROL_SEEDS[0]):
        save_video(roll.frames, work / f"{record['trial']}.mp4")
    return record


def save_video(frames: np.ndarray, path: Path) -> None:
    """A half-size MP4 to watch (not committed: outputs/ is ignored by git)."""
    import imageio.v2 as imageio

    with imageio.get_writer(path, fps=16, codec="libx264", quality=7) as writer:
        for frame in frames:
            writer.append_data(pictures.shrink(frame, 640))


def similarity_plot(records: list[dict], path: Path) -> None:
    plot.use_style()
    fig, ax = plot.plt.subplots(figsize=(8, 3.8))
    for kind, color, label in (
        ("walk", plot.COLORS[0], "walk away and back"),
        ("control", plot.COLORS[1], "camera still"),
    ):
        curves = np.array([r["similarity"] for r in records if r["kind"] == kind])
        if not len(curves):
            continue
        x = np.arange(curves.shape[1])
        label = f"{label} ({len(curves)} trials), median"
        ax.plot(x, np.median(curves, axis=0), color=color, label=label)
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.15)
    for frame, name in zip(
        STARTS[1:], ["turn", "walk away", "turn back", "walk back", "back"], strict=True
    ):
        ax.axvline(frame, color=plot.INK_SECONDARY, linewidth=0.6)
        ax.text(frame + 2, 0.98, name, fontsize=8, color=plot.INK_SECONDARY, rotation=90, va="top")
    ax.set_xlabel("frame")
    ax.set_ylabel("similarity to the input picture\n(inside the graffiti's box)")
    ax.set_ylim(0, 1)
    ax.set_title("Does the graffiti come back? Lines: median; bands: lowest to highest")
    ax.legend(loc="lower left", fontsize=8)
    plot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attention", default="auto", choices=["auto", "flash2", "sdpa"])
    parser.add_argument(
        "--smoke", action="store_true", help="one walk and one control trial, to outputs/"
    )
    args = parser.parse_args()
    walk_seeds = WALK_SEEDS[:1] if args.smoke else WALK_SEEDS
    control_seeds = CONTROL_SEEDS[:1] if args.smoke else CONTROL_SEEDS
    work = WORK.with_name("step6-smoke") if args.smoke else WORK
    out = work if args.smoke else OUT
    work.mkdir(parents=True, exist_ok=True)

    # The path must bring the camera back exactly where it started.
    poses = camera.integrate(*actions("walk"))
    assert np.allclose(poses[BACK:, :3], 0, atol=1e-3), poses[BACK]
    assert abs(camera.wrap_degrees(float(poses[BACK, 4]))) < 1e-3, poses[BACK]

    trials = [("walk", s) for s in walk_seeds] + [("control", s) for s in control_seeds]
    todo = [t for t in trials if not (work / f"{trial_name(*t)}.json").exists()]
    image, prompt = mg.scene(memory.SCENE)
    if todo:
        runner = mg.Runner(
            [prompt], use_int8=True, vae_type="mg_lightvae", attention=args.attention
        )
        embedder = memory.Embedder()
        for kind, seed in todo:
            record = run_trial(runner, embedder, image, prompt, kind, seed, work)
            (work / f"{record['trial']}.json").write_text(json.dumps(record))
            print(
                f"{record['trial']}: before {record['before']:.3f}, away {record['away']:.3f}, "
                f"back {record['return_score']:.3f} ({record['seconds']:.0f} s)"
            )
        runner.close()

    records = [json.loads((work / f"{trial_name(*t)}.json").read_text()) for t in trials]
    walks = [r for r in records if r["kind"] == "walk"]
    controls = [r for r in records if r["kind"] == "control"]
    verdict = memory.failures(
        [r["return_score"] for r in walks], [r["return_score"] for r in controls]
    )
    result = {
        "model": mg.HF_REPO,
        "revision": mg.HF_REVISION,
        "code_commit": mg.MG_COMMIT,
        "setting": "int8, mg_lightvae, 3 steps",
        "scene": memory.SCENE,
        "prompt": prompt,
        "box": memory.BOX,
        "embedding": {"model": memory.DINO_REPO, "revision": memory.DINO_REVISION},
        "path": camera.MEMORY_PATH,
        "frames": camera.num_frames(CHUNKS),
        "frames_compared": {"before": BEFORE, "away": AWAY, "back_from": BACK},
        "rule": "a walk trial fails if its return score is below every control's",
        "threshold": verdict["threshold"],
        "failures": sum(verdict["failed"]),
        "walk_trials": len(walks),
        "failure_rate": verdict["failure_rate"],
        "trials": [
            {
                k: r[k]
                for k in ("trial", "kind", "seed", "frames", "actions", "before", "away")
                + ("return_score", "seconds")
            }
            for r in records
        ],
        "failed_trials": [w["trial"] for w, f in zip(walks, verdict["failed"], strict=True) if f],
        "median_similarity_by_frame": {
            kind: np.round(np.median([r["similarity"] for r in group], axis=0), 4).tolist()
            for kind, group in (("walk", walks), ("control", controls))
        },
    }
    labels_path = OUT / "step6_labels.json"
    if labels_path.exists() and not args.smoke:
        labels = json.loads(labels_path.read_text())["labels"]
        result["hand_labels"] = memory.summarise_labels(labels, [r["trial"] for r in walks])

    failed = {w["trial"] for w, f in zip(walks, verdict["failed"], strict=True) if f}
    rows, names = [], []
    for r in records:
        rows.append(list(np.load(work / f"{r['trial']}.npz")["crops"]))
        names.append(
            f"{r['trial']} {r['return_score']:.2f}" + (" FAIL" if r["trial"] in failed else "")
        )
    pictures.sheet(
        rows, out / "step6_memory.jpg", width=168, row_labels=names, col_labels=list(SHEET_FRAMES)
    )
    similarity_plot(records, out / "step6_similarity.png")
    print(f"failures: {result['failures']} of {len(walks)} (threshold {verdict['threshold']:.3f})")
    print(f"wrote {write_result(out / 'step6_memory.json', result)}")


if __name__ == "__main__":
    main()
