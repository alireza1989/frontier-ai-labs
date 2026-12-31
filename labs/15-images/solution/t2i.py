"""What steps 5 and 6 share: 20 fixed prompts, a grid over steps and guidance, timing and a score.

These run in the Tier 1 environment (`tier1/`), on an NVIDIA GPU. diffusers and transformers are
imported inside the functions, so the lab's CPU tests can import this file without them.

Every image of a prompt starts from the same noise: the generator is seeded with SEED plus the
prompt's index, for every step count and guidance setting, so differences come from the steps and
the guidance alone (the brief's check). Quality is scored with CLIP: the cosine similarity of the
image and its prompt in CLIP ViT-L/14's embedding space, times 100 (the CLIPScore convention). It
says whether the image matches the prompt, not whether it looks good, so the README adds a look at
the contact sheets.
"""

from __future__ import annotations

import time
from pathlib import Path

SEED = 1234
CLIP_REPO = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"

PROMPTS = [
    "a red bicycle leaning against a brick wall",
    "a bowl of ramen with a soft-boiled egg, top view",
    "a lighthouse on a rocky coast at sunset",
    "a golden retriever puppy sitting in snow",
    "a glass of orange juice on a wooden table, morning light",
    "an old stone bridge over a narrow river",
    "a yellow taxi on a rainy city street at night",
    "a stack of three books with a pair of glasses on top",
    "a hot air balloon over green hills",
    "a close-up of a monarch butterfly on a purple flower",
    "a snowy mountain cabin with smoke from the chimney",
    "a chess board in the middle of a game, two black knights visible",
    "a vintage typewriter with a sheet of paper in it",
    "a sailboat on a calm lake with mountains behind it",
    "a plate of pancakes with blueberries and maple syrup",
    "a cat sleeping on a windowsill in the sun",
    "a desert road with a single cactus beside it",
    "a bunch of five ripe bananas on a white background",
    "a wooden rowing boat tied to a dock in fog",
    "a robot watering plants in a greenhouse",
]


def load_text2image(repo: str, revision: str, device: str = "cuda"):
    """A diffusers text-to-image pipeline in half precision on the GPU."""
    import torch
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(
        repo, revision=revision, torch_dtype=torch.float16, variant="fp16"
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def generate(pipe, prompt: str, steps: int, guidance: float, seed: int, size: int):
    """One image, and the seconds it took, with the GPU synchronised before the clock stops."""
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    image = pipe(
        prompt,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        height=size,
        width=size,
    ).images[0]
    torch.cuda.synchronize()
    return image, time.perf_counter() - t0


class ClipScorer:
    """CLIPScore: 100 times the cosine similarity of an image and a caption, at least 0."""

    def __init__(self, device: str = "cuda"):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(CLIP_REPO, revision=CLIP_REVISION).to(device)
        self.processor = CLIPProcessor.from_pretrained(CLIP_REPO, revision=CLIP_REVISION)

    def __call__(self, images, prompts: list[str]) -> list[float]:
        import torch

        # BEGIN SOLUTION
        inputs = self.processor(
            text=prompts, images=images, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with torch.no_grad():
            # transformers 5 returns an output object; the projected embedding is pooler_output
            img = self.model.get_image_features(pixel_values=inputs["pixel_values"]).pooler_output
            txt = self.model.get_text_features(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).pooler_output
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        return (100 * (img * txt).sum(-1)).clamp(min=0).tolist()
        # END SOLUTION


def run_grid(pipe, steps_list, guidances, size: int, scorer: ClipScorer) -> tuple[list, dict]:
    """Every prompt at every (steps, guidance). Returns one summary row per setting, and the
    images keyed by (steps, guidance, prompt index) for the contact sheets."""
    import statistics

    generate(pipe, PROMPTS[0], steps_list[0], guidances[0], SEED, size)  # warm-up, not timed
    rows, images = [], {}
    for guidance in guidances:
        for steps in steps_list:
            outs, seconds = [], []
            for i, prompt in enumerate(PROMPTS):
                image, s = generate(pipe, prompt, steps, guidance, SEED + i, size)
                outs.append(image)
                seconds.append(s)
                images[(steps, guidance, i)] = image
            scores = scorer(outs, PROMPTS)
            rows.append(
                {
                    "steps": steps,
                    "guidance": guidance,
                    "seconds_per_image_median": statistics.median(seconds),
                    "clip_score_mean": statistics.mean(scores),
                    "clip_score_sd": statistics.stdev(scores),
                    "clip_scores": scores,
                }
            )
            print(rows[-1] | {"clip_scores": "..."}, flush=True)
    return rows, images


def contact_sheet(images: dict, steps_list, guidance: float, prompt_ids, path: Path, cell=192):
    """A grid: one row per prompt, one column per step count, at one guidance setting."""
    from PIL import Image

    sheet = Image.new("RGB", (cell * len(steps_list), cell * len(prompt_ids)), "white")
    for r, i in enumerate(prompt_ids):
        for c, steps in enumerate(steps_list):
            img = images[(steps, guidance, i)].resize((cell, cell))
            sheet.paste(img, (c * cell, r * cell))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=85)  # JPEG keeps the committed sheets small
    return path
