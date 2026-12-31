"""Optical flow for step 7: does the picture move the way each command says?

WMEval (https://github.com/hao-ai-lab/WMEval, commit 923b751) checks a world model's
controls by estimating optical flow on its video with RAFT and comparing it with the motion
the command should cause. Its RAFT setup is in evaluation/modules/flow_utils.py:
torchvision's `raft_large` with the C_T_SKHT_V2 weights, frames scaled to [0, 1] before
the weights' own transform. `raft_flows` below does the same. WMEval compares with a
reference video from a game engine or with a synthetic flow field; there is no engine
behind Matrix-Game's pictures, so this step uses the simplest version of the synthetic
idea: for each command, the sign of one summary of the flow field (see camera.py's
EXPECTED_BY_NAME) and, for turning, the rate in degrees per frame.

Everything except `raft_flows` needs only numpy, so the CPU tests can check it.
"""

from __future__ import annotations

import math

import numpy as np

RAFT_WEIGHTS = "C_T_SKHT_V2"  # the same named weights as WMEval's flow_utils.py
CENTRE = 0.05  # flow within 5% of the image size from the centre is left out of "radial"


def flow_stats(flow: np.ndarray) -> dict:
    """Summaries of one flow field (H, W, 2) in pixels: x to the right, y down.

    - u, v: the mean flow across and down the image.
    - radial: the mean of each pixel's flow along the line from the image centre through
      that pixel. Positive when the picture spreads out from the centre (moving forward),
      negative when it closes in (moving back). Pixels very close to the centre, where
      that line has no clear direction, are left out.
    - magnitude: the mean length of the flow vectors.
    - u_centre, v_centre: the median flow in the middle tenth of the image, where a camera
      turn moves the picture by f * tan(angle) pixels (f is the focal length in pixels).
    """
    # BEGIN SOLUTION
    h, w = flow.shape[:2]
    u, v = flow[..., 0], flow[..., 1]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xs - (w - 1) / 2.0, ys - (h - 1) / 2.0
    dist = np.hypot(dx, dy)
    keep = dist > CENTRE * max(h, w)
    radial = (u[keep] * dx[keep] + v[keep] * dy[keep]) / dist[keep]
    ch, cw = slice(int(h * 0.45), int(h * 0.55) + 1), slice(int(w * 0.45), int(w * 0.55) + 1)
    return {
        "u": float(u.mean()),
        "v": float(v.mean()),
        "radial": float(radial.mean()),
        "magnitude": float(np.hypot(u, v).mean()),
        "u_centre": float(np.median(u[ch, cw])),
        "v_centre": float(np.median(v[ch, cw])),
    }
    # END SOLUTION


def turn_degrees(centre_shift: float, focal: float) -> float:
    """The camera turn, in degrees, that moves the centre of the picture by
    `centre_shift` pixels, for a focal length of `focal` pixels. Turning right moves the
    picture left (a negative shift), so a right turn comes out positive."""
    return math.degrees(math.atan2(-centre_shift, focal))


def judge_clip(pair_stats: list[dict], key: str, sign: int) -> dict:
    """Did one held command move the picture the expected way?

    `pair_stats` has one `flow_stats` result per frame pair of the clip. `key` names the
    summary to look at ("u", "v" or "radial") and `sign` the direction it should have
    (+1 or -1). Returns the mean of that summary over the pairs, the fraction of pairs
    whose summary has the expected sign, and `passed`: whether more than half do.
    """
    # BEGIN SOLUTION
    values = np.array([s[key] for s in pair_stats], dtype=float)
    agree = float(np.mean(np.sign(values) == sign)) if len(values) else 0.0
    return {
        "key": key,
        "expected_sign": sign,
        "mean": float(values.mean()) if len(values) else float("nan"),
        "agree_fraction": agree,
        "passed": agree > 0.5,
    }
    # END SOLUTION


def frame_pairs(n_frames: int, start: int = 4, every: int = 4) -> list[tuple[int, int]]:
    """Consecutive frame pairs (t, t + 1), every `every` frames from `start` on. The
    first few frames are left out: frame 0 is the input picture itself."""
    return [(t, t + 1) for t in range(start, n_frames - 1, every)]


class Raft:
    """RAFT optical flow (torchvision's raft_large), loaded once.

    `raft(frames, pairs)` returns one flow field per frame pair. `frames` is (T, H, W, 3)
    uint8. The frames are shrunk by `scale` first (RAFT needs sides divisible by 8;
    704 x 1280 at 0.5 is 352 x 640), and the flow is scaled back up so that its units are
    pixels of the original frame. Each field is (H', W', 2) at the shrunk size.
    """

    def __init__(self, device: str = "cuda", scale: float = 0.5):
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        weights = Raft_Large_Weights[RAFT_WEIGHTS]
        self.transform = weights.transforms()
        self.model = raft_large(weights=weights, progress=False).to(device).eval()
        self.device, self.scale = device, scale

    def __call__(self, frames: np.ndarray, pairs) -> list[np.ndarray]:
        import torch
        import torch.nn.functional as F

        h, w = frames.shape[1:3]
        size = (int(round(h * self.scale / 8)) * 8, int(round(w * self.scale / 8)) * 8)
        flows = []
        with torch.no_grad():
            for a, b in pairs:
                pair = torch.from_numpy(frames[[a, b]]).permute(0, 3, 1, 2).float() / 255.0
                pair = F.interpolate(
                    pair.to(self.device), size=size, mode="bilinear", align_corners=False
                )
                t0, t1 = self.transform(pair[:1], pair[1:])
                flow = self.model(t0, t1)[-1][0].permute(1, 2, 0).cpu().numpy()
                flow[..., 0] *= w / size[1]
                flow[..., 1] *= h / size[0]
                flows.append(flow.astype(np.float32))
        return flows
