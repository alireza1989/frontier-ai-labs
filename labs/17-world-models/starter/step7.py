# Same as solution/step7.py: nothing to write in this file.
"""Step 7: check Matrix-Game 3.0's controls: does the camera move the way each command says?

Run with ./run.sh step7 on a Linux machine with an NVIDIA GPU (tier1-matrixgame/), after
step 5 or `./run.sh mg-download`.

For each of the nine commands in camera.py (still, forward, back, step left, step right,
turn left, turn right, look up, look down), the command is held for a whole 2-chunk video
(97 frames), from three demo pictures (001 a cartoon town, 005 an alley, 008 a corridor)
with two seeds each: 54 videos. RAFT optical flow (flow.py, set up as in WMEval) is
measured on every fourth pair of consecutive frames from frame 4 on, 23 pairs a video.

A command passes in one video when more than half of its frame pairs move the expected
way (flow.judge_clip): the picture slides left for "turn right" and "step right", right for
the opposite commands, spreads out from the centre for "forward", closes in for "back",
and slides down for "look up" and up for "look down". "Still" passes when its mean flow is
under a quarter of the median flow of the moving videos. For the two turns the rate is also
measured, in degrees per frame, against the commanded 1.5.

For the two look commands the key's name and Matrix-Game's camera geometry disagree: the
camera path it computes for "look up" (I) tilts the camera down (camera.py,
expected_image_motion). So those two are judged both ways, and the result says which one
the pictures follow.

Each video's numbers are saved in outputs/step7/ as soon as they are measured; a rerun
skips them. Writes results/step7_controls.json and a sheet of frames (step7_controls.jpg).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flab import results_dir, write_result

from . import camera, flow, mg, pictures

OUT = results_dir(__package__)
WORK = Path("outputs") / "step7"
SCENES = ["001", "005", "008"]
SEEDS = [0, 1]
CHUNKS = 2
COMMANDS = list(camera.PRIMITIVES)
FOCAL_X = mg.WIDTH / 2  # Matrix-Game's intrinsics: a 90 degree field of view across
COMMANDED_TURN = camera.MOUSE_SENSITIVITY * camera.CAM  # 1.5 degrees per frame
STILL_FRACTION = 0.25
SHEET_FRAMES = [0, 32, 64, 96]


def clip_name(scene: str, seed: int, command: str) -> str:
    return f"{scene}_{seed}_{command}"


def expected_by_geometry(command: str) -> tuple[str, int] | None:
    """The expected (summary, sign) from Matrix-Game's own camera path, for the commands
    whose motion is a slide (u or v); forward and back keep their radial expectation."""
    if command not in camera.EXPECTED_BY_NAME:
        return None
    key, sign = camera.EXPECTED_BY_NAME[command]
    if key == "radial":
        return key, sign
    dx, dy = camera.expected_image_motion(command)
    return key, int(np.sign(dx if key == "u" else dy))


def run_clip(runner, raft, image, prompt, scene, seed, command, work: Path) -> dict:
    total = camera.num_frames(CHUNKS)
    keyboard, mouse = camera.script([(command, total)])
    roll = runner.rollout(image, prompt, seed, CHUNKS, keyboard, mouse)
    pairs = flow.frame_pairs(len(roll.frames))
    stats = [flow.flow_stats(f) for f in raft(roll.frames, pairs)]
    record = {
        "clip": clip_name(scene, seed, command),
        "scene": scene,
        "seed": seed,
        "command": command,
        "pairs": pairs,
        "pair_stats": stats,
        "magnitude": float(np.mean([s["magnitude"] for s in stats])),
        "seconds": roll.total_seconds,
    }
    if command in camera.EXPECTED_BY_NAME:
        record["by_name"] = flow.judge_clip(stats, *camera.EXPECTED_BY_NAME[command])
        record["by_geometry"] = flow.judge_clip(stats, *expected_by_geometry(command))
    if command in ("turn_left", "turn_right"):
        rates = [flow.turn_degrees(s["u_centre"], FOCAL_X) for s in stats]
        record["turn_degrees_per_frame"] = float(np.mean(rates))
    small = [pictures.shrink(roll.frames[f], 240) for f in SHEET_FRAMES]
    np.savez_compressed(work / f"{record['clip']}.npz", frames=np.stack(small))
    return record


def summarise(records: list[dict]) -> dict:
    moving = [r["magnitude"] for r in records if r["command"] != "idle"]
    still_limit = STILL_FRACTION * float(np.median(moving)) if moving else float("nan")
    out = {}
    for command in COMMANDS:
        rs = [r for r in records if r["command"] == command]
        if not rs:
            continue
        entry = {
            "videos": len(rs),
            "mean_magnitude_px": float(np.mean([r["magnitude"] for r in rs])),
        }
        if command == "idle":
            entry["passed"] = sum(r["magnitude"] < still_limit for r in rs)
            entry["rule"] = (
                f"mean flow under {still_limit:.2f} px ({STILL_FRACTION} x median moving)"
            )
        else:
            for how in ("by_name", "by_geometry"):
                entry[how] = {
                    "expected": [rs[0][how]["key"], rs[0][how]["expected_sign"]],
                    "passed": sum(r[how]["passed"] for r in rs),
                    "mean_agree_fraction": float(np.mean([r[how]["agree_fraction"] for r in rs])),
                    "mean_value_px": float(np.mean([r[how]["mean"] for r in rs])),
                }
        if command in ("turn_left", "turn_right"):
            rates = [r["turn_degrees_per_frame"] for r in rs]
            entry["turn_degrees_per_frame"] = {
                "mean": float(np.mean(rates)),
                "min": float(np.min(rates)),
                "max": float(np.max(rates)),
                "commanded": COMMANDED_TURN if command == "turn_right" else -COMMANDED_TURN,
            }
        out[command] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attention", default="auto", choices=["auto", "flash2", "sdpa"])
    parser.add_argument(
        "--smoke", action="store_true", help="one picture, one seed, three commands, to outputs/"
    )
    args = parser.parse_args()
    scenes = SCENES[:1] if args.smoke else SCENES
    seeds = SEEDS[:1] if args.smoke else SEEDS
    commands = ["idle", "turn_right", "forward"] if args.smoke else COMMANDS
    work = WORK.with_name("step7-smoke") if args.smoke else WORK
    out = work if args.smoke else OUT
    work.mkdir(parents=True, exist_ok=True)

    clips = [(sc, se, c) for sc in scenes for se in seeds for c in commands]
    todo = [c for c in clips if not (work / f"{clip_name(*c)}.json").exists()]
    if todo:
        prompts = {sc: mg.scene(sc) for sc in scenes}
        runner = mg.Runner(
            [p for _, p in prompts.values()],
            use_int8=True,
            vae_type="mg_lightvae",
            attention=args.attention,
        )
        raft = flow.Raft()
        for scene, seed, command in todo:
            image, prompt = prompts[scene]
            record = run_clip(runner, raft, image, prompt, scene, seed, command, work)
            (work / f"{record['clip']}.json").write_text(json.dumps(record))
            verdict = record.get("by_name", {}).get("passed", "-")
            print(f"{record['clip']}: flow {record['magnitude']:.2f} px, passed by name: {verdict}")
        runner.close()

    records = [json.loads((work / f"{clip_name(*c)}.json").read_text()) for c in clips]
    sheet_scene, sheet_seed = scenes[min(1, len(scenes) - 1)], seeds[0]
    pictures.sheet(
        [
            list(np.load(work / f"{clip_name(sheet_scene, sheet_seed, c)}.npz")["frames"])
            for c in commands
        ],
        out / "step7_controls.jpg",
        width=240,
        row_labels=commands,
        col_labels=[f"frame {f}" for f in SHEET_FRAMES],
    )
    result = {
        "model": mg.HF_REPO,
        "revision": mg.HF_REVISION,
        "code_commit": mg.MG_COMMIT,
        "setting": "int8, mg_lightvae, 3 steps",
        "scenes": scenes,
        "seeds": seeds,
        "frames_per_video": camera.num_frames(CHUNKS),
        "flow": {"model": "torchvision raft_large", "weights": flow.RAFT_WEIGHTS, "scale": 0.5},
        "mouse_value": camera.CAM,
        "expected_by_name": camera.EXPECTED_BY_NAME,
        "expected_by_geometry": {c: expected_by_geometry(c) for c in camera.EXPECTED_BY_NAME},
        "sheet": {"scene": sheet_scene, "seed": sheet_seed},
        "summary": summarise(records),
        "clips": [{k: v for k, v in r.items() if k != "pair_stats"} for r in records],
    }
    for command, entry in result["summary"].items():
        name = entry.get("by_name", {}).get("passed", entry.get("passed"))
        print(f"{command}: passed {name} of {entry['videos']} by name")
    print(f"wrote {write_result(out / 'step7_controls.json', result)}")


if __name__ == "__main__":
    main()
