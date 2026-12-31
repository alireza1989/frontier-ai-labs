"""Step 7's parts: real defect photos, synthetic ones, and a small classifier.

The real data is MVTec AD's capsule category (CC BY-NC-SA 4.0), from the copy at
Voxel51/mvtec-ad on the Hugging Face Hub, pinned to one revision: 242 photos of good capsules
and 23 with a scratch. MVTec's own training split holds only good images, so the splits here are
my own: for each seed, 13 scratches and 60 good capsules are held out as the test set, and the
rest are the real training set.

The synthetic scratches are made from the training set's good photos only, so no test image is
ever a source: SDXL-Turbo in image-to-image mode, asked for a scratch, at strength 0.5. The
classifier is a logistic regression on CLIP ViT-L/14 image features, with balanced class
weights. It is trained twice on the same real training set, once alone and once with the
synthetic scratches added, and scored on the real test set only.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

DATASET = "Voxel51/mvtec-ad"
DATASET_REVISION = "30a183a3b96e3aef953f230784b123b719b09d97"
CATEGORY, DEFECT = "capsule", "scratch"
TEST_DEFECTS, TEST_GOOD = 13, 60
TURBO = ("stabilityai/sdxl-turbo", "71153311d3dbb46851df1931d3ca6e939de83304")
PROMPT = "close-up photo of a pill capsule with a long thin scratch across its surface"


def _label(field) -> str:
    return field.get("label") if isinstance(field, dict) else field


def capsule_files(cache: Path) -> tuple[list[Path], list[Path]]:
    """Download the good and scratched capsule photos; return (good paths, scratch paths)."""
    from huggingface_hub import hf_hub_download

    def get(name):
        return Path(
            hf_hub_download(
                DATASET, name, repo_type="dataset", revision=DATASET_REVISION, cache_dir=cache
            )
        )

    samples = json.loads(get("samples.json").read_text())["samples"]
    good, bad = [], []
    for s in samples:
        if _label(s["category"]) != CATEGORY:
            continue
        kind = _label(s["defect"])
        if kind == "good":
            good.append(get(s["filepath"]))
        elif kind == DEFECT:
            bad.append(get(s["filepath"]))
    return sorted(good), sorted(bad)


def split(good: list, bad: list, seed: int) -> dict:
    """A test set of TEST_DEFECTS scratches and TEST_GOOD good photos; the rest is training."""
    # BEGIN SOLUTION
    rng = random.Random(seed)
    good, bad = good[:], bad[:]
    rng.shuffle(good)
    rng.shuffle(bad)
    return {
        "test_good": good[:TEST_GOOD],
        "test_bad": bad[:TEST_DEFECTS],
        "train_good": good[TEST_GOOD:],
        "train_bad": bad[TEST_DEFECTS:],
    }
    # END SOLUTION


def make_synthetic(sources: list[Path], n: int, seed: int, device: str = "cuda") -> list:
    """`n` images of scratched capsules made from `sources` (good training photos only)."""
    import torch
    from diffusers import AutoPipelineForImage2Image
    from PIL import Image

    pipe = AutoPipelineForImage2Image.from_pretrained(
        TURBO[0], revision=TURBO[1], torch_dtype=torch.float16, variant="fp16"
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    rng = random.Random(seed)
    out = []
    for k in range(n):
        src = Image.open(rng.choice(sources)).convert("RGB").resize((512, 512))
        g = torch.Generator(device=device).manual_seed(seed * 1000 + k)
        # SDXL-Turbo: guidance off, and steps x strength must be at least 1
        img = pipe(
            PROMPT, image=src, strength=0.5, num_inference_steps=2, guidance_scale=0.0, generator=g
        ).images[0]
        out.append(img)
    return out


class Features:
    """CLIP ViT-L/14 image embeddings, normalised to length 1."""

    def __init__(self, device: str = "cuda"):
        from transformers import CLIPModel, CLIPProcessor

        from .t2i import CLIP_REPO, CLIP_REVISION

        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION).to(device)
        self.processor = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION)

    def __call__(self, images) -> list[list[float]]:
        import torch
        from PIL import Image

        out = []
        for i in range(0, len(images), 32):
            batch = [
                Image.open(x).convert("RGB") if isinstance(x, (str, Path)) else x
                for x in images[i : i + 32]
            ]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out_ = self.model.get_image_features(pixel_values=inputs["pixel_values"])
                f = out_.pooler_output  # the projected embedding, in transformers 5
            out += (f / f.norm(dim=-1, keepdim=True)).cpu().tolist()
        return out


def train_and_score(x_train, y_train, x_test, y_test) -> dict:
    """Logistic regression with balanced class weights; AUC, and recall and false alarms at 0.5."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    # BEGIN SOLUTION
    clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(x_train, y_train)
    p = clf.predict_proba(x_test)[:, 1]
    pred = p >= 0.5
    bad = [y == 1 for y in y_test]
    return {
        "auc": float(roc_auc_score(y_test, p)),
        "recall": sum(pr and b for pr, b in zip(pred, bad, strict=True)) / sum(bad),
        "false_alarm_rate": sum(pr and not b for pr, b in zip(pred, bad, strict=True))
        / (len(bad) - sum(bad)),
    }
    # END SOLUTION
