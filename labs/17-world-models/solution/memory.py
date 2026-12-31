"""Step 6's scoring: is the object still there, and the same, when the camera comes back?

The object is the pink graffiti in Matrix-Game's demo picture 005 (an alley at night).
`BOX` is where it is in the 1,280 x 704 frames the model makes, read off the picture by
eye. Each trial's frames are compared with the input picture inside that box, by the
cosine similarity of DINOv2-small image embeddings (a picture model whose embeddings
change little when an object shifts by a few pixels, and a lot when it changes).

What counts as "changed or gone" is decided by control trials, made the same way except
that the camera never moves. Each trial gets one return score: the median of its
similarities over the frames after the camera is back (`return_similarity`). A walk trial
fails when its return score is lower than the lowest return score of the controls
(`failures`). So a failure means the object looks less like itself than in any video where
the camera stayed put. That is a strict bar: a camera that never moved has nothing to get
wrong on the way back. I picked the rule before running anything; the README says what it
misses.

Everything except `Embedder` needs only numpy, so the CPU tests can check it.
"""

from __future__ import annotations

import numpy as np

SCENE = "005"  # Matrix-Game-3/demo_images/005: "A vibrant pink graffiti on a wall ..."
BOX = (400, 0, 736, 400)  # x0, y0, x1, y1 of the graffiti in a 1,280 x 704 frame
DINO_REPO = "facebook/dinov2-small"
DINO_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
LABELS = ("same", "changed", "gone")


def crop(frame: np.ndarray, box=BOX) -> np.ndarray:
    """The part of a (H, W, 3) frame inside box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row of `a` with the vector `b` (or row by row)."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def return_similarity(similarities: np.ndarray, return_frame: int) -> float:
    """One number for "how much does the object look like itself after coming back".

    `similarities[t]` is frame t's similarity to the input picture. The camera is back
    in its starting pose at `return_frame` and stays still until the end of the video.
    The score is the median over those last frames, so one odd frame does not decide it.
    """
    # BEGIN SOLUTION
    tail = np.asarray(similarities[return_frame:], dtype=np.float64)
    if tail.size == 0:
        raise ValueError(f"the video ends before frame {return_frame}")
    return float(np.median(tail))
    # END SOLUTION


def failures(walk_scores: list[float], control_scores: list[float]) -> dict:
    """Which walk trials count as "changed or gone": those scoring below every control.

    Returns the threshold (the lowest control score), a list of booleans (True for a
    failure), and the failure rate.
    """
    # BEGIN SOLUTION
    if not control_scores:
        raise ValueError("need at least one control trial to set the threshold")
    threshold = float(min(control_scores))
    failed = [bool(s < threshold) for s in walk_scores]
    rate = sum(failed) / len(failed) if failed else float("nan")
    return {"threshold": threshold, "failed": failed, "failure_rate": rate}
    # END SOLUTION


def summarise_labels(labels: dict[str, str], trials: list[str]) -> dict:
    """Counts of hand labels ("same", "changed" or "gone") for the named trials.

    Every trial must have one of the three labels; anything else is an error, so a
    half-filled file can't produce a rate.
    """
    missing = [t for t in trials if t not in labels]
    if missing:
        raise ValueError(f"no label for {missing}")
    bad = {t: labels[t] for t in trials if labels[t] not in LABELS}
    if bad:
        raise ValueError(f"labels must be one of {LABELS}, not {bad}")
    counts = {name: sum(labels[t] == name for t in trials) for name in LABELS}
    failed = counts["changed"] + counts["gone"]
    return {"counts": counts, "failure_rate": failed / len(trials)}


class Embedder:
    """DINOv2-small's CLS embedding of image crops, on the GPU, at a pinned revision."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(DINO_REPO, revision=DINO_REVISION)
        self.model = AutoModel.from_pretrained(DINO_REPO, revision=DINO_REVISION).to(device)
        self.model.eval()

    def __call__(self, crops: list[np.ndarray], batch: int = 32) -> np.ndarray:
        import torch

        out = []
        for i in range(0, len(crops), batch):
            inputs = self.processor(images=list(crops[i : i + batch]), return_tensors="pt")
            with torch.no_grad():
                hidden = self.model(pixel_values=inputs["pixel_values"].to(self.device))
            out.append(hidden.last_hidden_state[:, 0].float().cpu().numpy())
        return np.concatenate(out)
