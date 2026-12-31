# Same as solution/step5.py: nothing to write in this file.
"""Step 5: benchmark an open text-to-image model at 4, 8, 20 and 50 steps, with and without CFG.

Run with ./run.sh step5 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in tier1/).

The model is Stable Diffusion XL base 1.0, at its native 1,024 x 1,024 pixels, with the same 20
prompts and the same starting noise per prompt for every setting (see t2i.py). "Without guidance"
is guidance scale 1, where diffusers skips classifier-free guidance (it runs it only for a scale
above 1) and runs the UNet on a batch of one instead of two; "with guidance" is 5. Writes
step5_sdxl.json, with seconds per image and the CLIP score of every image, and two contact sheets
(JPEG) of six prompts by step count.
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import t2i

OUT = results_dir(__package__)
REPO = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
STEPS = [4, 8, 20, 50]
GUIDANCES = [1.0, 5.0]
SIZE = 1024
SHEET_PROMPTS = [0, 2, 3, 6, 11, 17]


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    pipe = t2i.load_text2image(REPO, REVISION)
    scorer = t2i.ClipScorer()
    rows, images = t2i.run_grid(pipe, STEPS, GUIDANCES, SIZE, scorer)
    for g in GUIDANCES:
        t2i.contact_sheet(images, STEPS, g, SHEET_PROMPTS, OUT / f"step5_sdxl_guidance{g:g}.jpg")
    result = {
        "model": REPO,
        "revision": REVISION,
        "size": SIZE,
        "steps": STEPS,
        "guidances": GUIDANCES,
        "seed": t2i.SEED,
        "prompts": t2i.PROMPTS,
        "clip": {"model": t2i.CLIP_REPO, "revision": t2i.CLIP_REVISION},
        "rows": rows,
    }
    print(f"wrote {write_result(OUT / 'step5_sdxl.json', result)}")


if __name__ == "__main__":
    main()
