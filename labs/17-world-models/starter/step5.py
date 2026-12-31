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
- no_int8: MG-LightVAE v2 without int8.
- full_vae: int8 with the original Wan2.2 VAE decoder.
- readme_segment1, full_vae_segment1: as readme and full_vae, but the VAE decodes one
  latent frame at a time instead of Matrix-Game's default four (its WAN_VAE_SEGMENT_SIZE
  setting). On a 40 GB A100 the full VAE ran out of memory decoding the first chunk four
  latent frames at a time; this pair shows whether it fits one at a time, and what the
  smaller pieces cost the lighter VAE.

Every setting runs in its own process, so nothing one setting leaves on the GPU (memory
held by PyTorch's allocator, a compiled decoder) can affect the next. A setting that runs
out of GPU memory is recorded as skipped, with the error, and the step goes on.

The report's 40 fps comes from 8 GPUs running the diffusion transformer plus a ninth that
only decodes, so a one-GPU number is not expected to match it; the README compares them.
Each setting's numbers are saved in outputs/step5/ as soon as they are measured, so a
rerun after a spot machine is taken back skips the settings already done.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from flab import results_dir, write_result

from . import mg, pictures

OUT = results_dir(__package__)
WORK = Path("outputs") / "step5"
SCENE, SEED, CHUNKS = "001", 42, 12
CONFIGS = {  # name: (int8, vae type, latent frames the VAE decodes at a time)
    "readme": (True, "mg_lightvae", 4),
    "paper_vae": (True, "mg_lightvae_v2", 4),
    "no_int8": (False, "mg_lightvae_v2", 4),
    "full_vae": (True, "wan", 4),
    "readme_segment1": (True, "mg_lightvae", 1),
    "full_vae_segment1": (True, "wan", 1),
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


def describe(name: str) -> dict:
    use_int8, vae, segment = CONFIGS[name]
    return {
        "setting": name,
        "int8": use_int8,
        "vae": vae,
        "vae_segment_size": segment,
        "own_process": True,
        "pytorch_alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF"),
    }


def measure(runner: mg.Runner, name: str, chunks: int, sheet_path: Path | None, image, prompt):
    roll = runner.rollout(image, prompt, SEED, chunks)
    record = {
        **describe(name),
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


def run_one(name: str, chunks: int, work: Path, out: Path, attention: str) -> None:
    """Measure one setting in this process and save it (or why it was skipped)."""
    import torch

    use_int8, vae, segment = CONFIGS[name]
    os.environ["WAN_VAE_SEGMENT_SIZE"] = str(segment)  # read by Matrix-Game at every decode
    image, prompt = mg.scene(SCENE)
    sheet = out / "step5_frames.jpg" if name == "readme" else None
    try:
        runner = mg.Runner([prompt], use_int8=use_int8, vae_type=vae, attention=attention)
        record = measure(runner, name, chunks, sheet, image, prompt)
    except (torch.OutOfMemoryError, mg.DecodeFailed) as err:
        if isinstance(err, mg.DecodeFailed) and not err.out_of_memory:
            raise
        record = {
            **describe(name),
            "skipped": f"CUDA out of memory: {err}",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_total_gib": (
                torch.cuda.get_device_properties(0).total_memory / 2**30
                if torch.cuda.is_available()
                else None
            ),
        }
        print(f"{name}: skipped, out of GPU memory")
    (work / f"{name}.json").write_text(json.dumps(record, indent=2))
    if "steady_state" in record:
        s = record["steady_state"]
        print(
            f"{name}: {s['fps']:.1f} fps, {s['chunk_seconds']:.2f} s per chunk of 40 frames, "
            f"first chunk {record['first_chunk_seconds']:.1f} s, peak {record['peak_gpu_gib']:.1f}"
            " GiB"
        )


def load_record(path: Path) -> dict:
    record = json.loads(path.read_text())
    # Records from before each setting had its own process (readme and paper_vae of the
    # first A100 run, measured one after the other in one process, with the default VAE
    # segment size of 4).
    record.setdefault("vae_segment_size", 4)
    record.setdefault("own_process", False)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--attention", default="auto", choices=["auto", "flash2", "sdpa"])
    parser.add_argument(
        "--smoke", action="store_true", help="one setting, 4 chunks, to outputs/ (a quick check)"
    )
    parser.add_argument("--one", choices=list(CONFIGS), help=argparse.SUPPRESS)  # child process
    args = parser.parse_args()
    settings = ["readme"] if args.smoke else args.settings
    chunks = 4 if args.smoke else CHUNKS
    work = WORK.with_name("step5-smoke") if args.smoke else WORK
    out = work if args.smoke else OUT
    work.mkdir(parents=True, exist_ok=True)
    if args.one:
        run_one(args.one, chunks, work, out, args.attention)
        return

    for name in settings:
        done = work / f"{name}.json"
        if done.exists():
            print(f"{name}: already done ({done}); delete that file to measure it again")
            continue
        cmd = [sys.executable, "-m", f"{__package__}.step5", "--one", name]
        cmd += ["--attention", args.attention] + (["--smoke"] if args.smoke else [])
        subprocess.run(cmd, check=True)
    records = {n: load_record(work / f"{n}.json") for n in settings}
    _, prompt = mg.scene(SCENE)

    result = {
        "model": mg.HF_REPO,
        "revision": mg.HF_REVISION,
        "code_commit": mg.MG_COMMIT,
        "scene": SCENE,
        "prompt": prompt,
        "seed": SEED,
        "size": mg.SIZE,
        "settings": [records[n] for n in settings],
        "reported_in_the_paper": REPORTED,
    }
    path = out / "step5_benchmark.json"
    print(f"wrote {write_result(path, result)}")


if __name__ == "__main__":
    main()
