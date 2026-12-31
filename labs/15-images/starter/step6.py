# Same as solution/step6.py: nothing to write in this file.
"""Step 6: the same benchmark on a distilled checkpoint of the same family, SDXL-Turbo.

Run with ./run.sh step6 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in tier1/).

SDXL-Turbo is SDXL distilled with adversarial diffusion distillation to sample in 1 to 4 steps, at
512 x 512 pixels and with guidance off (its model card). It runs here at its native 512 pixels,
at 1, 2, 4 and 8 steps and at step 5's 20 and 50, with guidance off (1) and on (5), on the same 20
prompts and starting noise. The model card's license is Stability AI's non-commercial community
license (sai-nc-community).
Writes step6_sdxl_turbo.json and two contact sheets (JPEG).
"""

from __future__ import annotations

import argparse

from flab import results_dir, write_result

from . import t2i

OUT = results_dir(__package__)
REPO = "stabilityai/sdxl-turbo"
REVISION = "71153311d3dbb46851df1931d3ca6e939de83304"
STEPS = [1, 2, 4, 8, 20, 50]
GUIDANCES = [1.0, 5.0]
SIZE = 512
SHEET_PROMPTS = [0, 2, 3, 6, 11, 17]


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    pipe = t2i.load_text2image(REPO, REVISION)
    scorer = t2i.ClipScorer()
    rows, images = t2i.run_grid(pipe, STEPS, GUIDANCES, SIZE, scorer)
    for g in GUIDANCES:
        t2i.contact_sheet(images, STEPS, g, SHEET_PROMPTS, OUT / f"step6_turbo_guidance{g:g}.jpg")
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
    print(f"wrote {write_result(OUT / 'step6_sdxl_turbo.json', result)}")


if __name__ == "__main__":
    main()
