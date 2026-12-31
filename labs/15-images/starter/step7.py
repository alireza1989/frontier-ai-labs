# Same as solution/step7.py: nothing to write in this file.
"""Step 7: do 200 synthetic images of a rare defect help a small classifier on real examples?

Run with ./run.sh step7 on a machine with an NVIDIA GPU (it uses the Tier 1 environment in tier1/).

For each of five seeds (see synth.py): split MVTec AD's capsule photos into a real training set
(10 scratches, 182 good) and a real test set (13 scratches, 60 good); make 200 scratched capsules
from that seed's good training photos with SDXL-Turbo; train the classifier on the real training
set alone and on it plus the 200 synthetic images; score both on the real test set only. The real
training set is the same in both arms (the brief's check). Writes step7_synthetic.json and a
JPEG sheet of 16 synthetic images from the first seed.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from flab import results_dir, write_result

from . import synth

OUT = results_dir(__package__)
SEEDS = [0, 1, 2, 3, 4]
N_SYNTHETIC = 200


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    good, bad = synth.capsule_files(Path("outputs/hf"))
    print(f"{len(good)} good and {len(bad)} scratched capsules", flush=True)
    feats = synth.Features()
    cache = {}  # features of real photos, computed once

    def f(paths):
        missing = [p for p in paths if p not in cache]
        for p, v in zip(missing, feats(missing), strict=True):
            cache[p] = v
        return [cache[p] for p in paths]

    runs = []
    for seed in SEEDS:
        s = synth.split(good, bad, seed)
        fake = synth.make_synthetic(s["train_good"], N_SYNTHETIC, seed)
        if seed == SEEDS[0]:
            sheet(fake[:16], OUT / "step7_synthetic_examples.jpg")
        x_real = f(s["train_good"]) + f(s["train_bad"])
        y_real = [0] * len(s["train_good"]) + [1] * len(s["train_bad"])
        x_test = f(s["test_good"]) + f(s["test_bad"])
        y_test = [0] * len(s["test_good"]) + [1] * len(s["test_bad"])
        real = synth.train_and_score(x_real, y_real, x_test, y_test)
        both = synth.train_and_score(x_real + feats(fake), y_real + [1] * len(fake), x_test, y_test)
        runs.append({"seed": seed, "real_only": real, "real_plus_synthetic": both})
        print(runs[-1], flush=True)

    def mean(arm, key):
        return statistics.mean(r[arm][key] for r in runs)

    result = {
        "dataset": {"repo": synth.DATASET, "revision": synth.DATASET_REVISION},
        "category": synth.CATEGORY,
        "defect": synth.DEFECT,
        "real_good": len(good),
        "real_defect": len(bad),
        "test_per_seed": {"defect": synth.TEST_DEFECTS, "good": synth.TEST_GOOD},
        "synthetic_per_seed": N_SYNTHETIC,
        "generator": {"model": synth.TURBO[0], "revision": synth.TURBO[1], "prompt": synth.PROMPT},
        "runs": runs,
        "mean": {
            arm: {k: mean(arm, k) for k in ("auc", "recall", "false_alarm_rate")}
            for arm in ("real_only", "real_plus_synthetic")
        },
    }
    print(f"wrote {write_result(OUT / 'step7_synthetic.json', result)}")


def sheet(images, path: Path, cell: int = 160, cols: int = 8) -> None:
    from PIL import Image

    rows = (len(images) + cols - 1) // cols
    out = Image.new("RGB", (cell * cols, cell * rows), "white")
    for k, img in enumerate(images):
        out.paste(img.resize((cell, cell)), ((k % cols) * cell, (k // cols) * cell))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, quality=85)


if __name__ == "__main__":
    main()
