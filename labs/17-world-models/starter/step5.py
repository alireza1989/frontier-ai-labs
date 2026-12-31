# Same as solution/step5.py: nothing to write in this file.
"""Step 5: run Matrix-Game 3.0 on one GPU and measure frames per second and latency at 720p.

Run with ./run.sh step5 on a Linux machine with an NVIDIA GPU (it uses the environment in
tier1-matrixgame/). The first run downloads Matrix-Game's code (into vendor/) and the
model (about 44 GB, into the Hugging Face cache); `./run.sh mg-download` does only that.

Each setting makes the same 12-chunk video (497 frames at 1,280 x 704) of demo picture 001
with its prompt, seed 42 and the pipeline's own random benchmark actions, which is what
Matrix-Game's README command makes. The settings:

- readme: the README command's options: distilled model, 3 steps, int8 attention
  projections, MG-LightVAE (decoder pruned by 50%), compiled VAE decoder.
- paper_vae: the same with MG-LightVAE v2 (75% pruned), the VAE of the report's speed table.
- full_vae: int8 with the original Wan2.2 VAE decoder.
- no_int8: MG-LightVAE v2 without int8.

The report's 40 fps comes from 8 GPUs running the diffusion transformer plus a ninth that
only decodes, so a one-GPU number is not expected to match it; the README compares them.
Each setting's numbers are saved in outputs/step5/ as soon as they are measured, so a
rerun after a spot machine is taken back skips the settings already done.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flab import results_dir, write_result

from . import mg, pictures

OUT = results_dir(__package__)
WORK = Path("outputs") / "step5"
SCENE, SEED, CHUNKS = "001", 42, 12
CONFIGS = {  # name: (int8, vae type)
    "readme": (True, "mg_lightvae"),
    "paper_vae": (True, "mg_lightvae_v2"),
    "full_vae": (True, "wan"),
    "no_int8": (False, "mg_lightvae_v2"),
}
# From the technical report (assets/pdf/report.pdf at commit 51913b2), section 3.4,
# section 5.2.3 and Table 1.
REPORTED = {
    "fps_full": 40,
    "fps_without_int8": 27.38,
    "fps_without_mg_lightvae": 25.79,
    "fps_without_gpu_memory_retrieval": 6.60,
    "setup": (
        "asynchronous 8+1: 8 GPUs run the diffusion transformer, 1 GPU decodes; "
        "FlashAttention 3 on H-series and 2 on A-series GPUs; MG-LightVAE with 75% pruning"
    ),
    "vae_decode_seconds_17_frames_720p": {"wan2.2": 0.76, "50%": 0.30, "75%": 0.13},
}
SHEET_FRAMES = [0, 56, 136, 256, 376, 496]


def measure(runner: mg.Runner, name: str, chunks: int, sheet_path: Path | None, image, prompt):
    roll = runner.rollout(image, prompt, SEED, chunks)
    use_int8, vae = CONFIGS[name]
    record = {
        "setting": name,
        "int8": use_int8,
        "vae": vae,
        "attention": "flash-attention 2" if runner.fa_version == "2" else "pytorch sdpa",
        "steps": mg.STEPS,
        "chunks": chunks,
        "frames": int(len(roll.frames)),
        "total_seconds": roll.total_seconds,
        "peak_gpu_gib": roll.peak_gpu_gib,
        "model_load_seconds": runner.load_seconds,
        "dit_parameters_and_buffers": runner.dit_parameters(),
        "per_chunk": roll.chunks,
        "steady_state": mg.steady_state(roll.chunks),
        "first_chunk_seconds": roll.chunks[0]["seconds"],
    }
    if sheet_path is not None:
        picks = [f for f in SHEET_FRAMES if f < len(roll.frames)]
        pictures.sheet(
            [[roll.frames[f] for f in picks]],
            sheet_path,
            width=320,
            col_labels=[f"frame {f}" for f in picks],
        )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--attention", default="auto", choices=["auto", "flash2", "sdpa"])
    parser.add_argument(
        "--smoke", action="store_true", help="one setting, 4 chunks, to outputs/ (a quick check)"
    )
    args = parser.parse_args()
    settings = ["readme"] if args.smoke else args.settings
    chunks = 4 if args.smoke else CHUNKS
    work = WORK.with_name("step5-smoke") if args.smoke else WORK
    work.mkdir(parents=True, exist_ok=True)
    image, prompt = mg.scene(SCENE)

    records, runner = {}, None
    # Settings that share the int8 choice share one loaded model; the VAE is swapped.
    for name in sorted(settings, key=lambda n: not CONFIGS[n][0]):
        done = work / f"{name}.json"
        if done.exists():
            records[name] = json.loads(done.read_text())
            print(f"{name}: already measured ({done})")
            continue
        use_int8, vae = CONFIGS[name]
        if runner is not None and runner.use_int8 != use_int8:
            runner.close()
            runner = None
        if runner is None:
            runner = mg.Runner([prompt], use_int8=use_int8, vae_type=vae, attention=args.attention)
        runner.set_vae(vae)
        sheet = (work if args.smoke else OUT) / "step5_frames.jpg" if name == "readme" else None
        record = measure(runner, name, chunks, sheet, image, prompt)
        done.write_text(json.dumps(record, indent=2))
        records[name] = record
        s = record["steady_state"]
        print(
            f"{name}: {s['fps']:.1f} fps, {s['chunk_seconds']:.2f} s per chunk of 40 frames, "
            f"first chunk {record['first_chunk_seconds']:.1f} s, peak {record['peak_gpu_gib']:.1f}"
            " GiB"
        )
    if runner is not None:
        runner.close()

    result = {
        "model": mg.HF_REPO,
        "revision": mg.HF_REVISION,
        "code_commit": mg.MG_COMMIT,
        "scene": SCENE,
        "prompt": prompt,
        "seed": SEED,
        "size": mg.SIZE,
        "settings": [records[n] for n in settings if n in records],
        "reported_in_the_paper": REPORTED,
    }
    path = (work if args.smoke else OUT) / "step5_benchmark.json"
    print(f"wrote {write_result(path, result)}")


if __name__ == "__main__":
    main()
