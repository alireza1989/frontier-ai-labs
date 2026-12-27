# Same as solution/ae_check.py: nothing to write in this file.
"""Why the MiniGrid autoencoder has group normalisation: train it with and without, on DoorKey.

Run with ./run.sh ae_check. Writes ae_check_doorkey.json to results/.

DoorKey's layout (walls, door, key) changes every episode, so an autoencoder has to learn to
draw the agent, the key and the door, small objects on a big flat floor. The reference point
is the error of always answering with the average frame. Without normalisation, my first
autoencoder stayed at about that error. This script trains both versions on the same frames
for the same number of steps and records the error every 500 steps.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from flab import results_dir, seed_everything, write_result

from .devices import add_device_argument, free_memory
from .gridmodel import Z_NOISE, GridAE
from .gridworld import make_env, play_episode, to_tensor

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"
EPISODES, STEPS, BATCH = (4, 200, 128) if SMALL else (40, 3000, 128)


def without_norm(ae: GridAE) -> GridAE:
    """The same autoencoder with its GroupNorm layers taken out."""
    for name in ("encoder", "decoder"):
        layers = [m for m in getattr(ae, name) if not isinstance(m, nn.GroupNorm)]
        setattr(ae, name, nn.Sequential(*layers))
    return ae


def train(ae: GridAE, frames: torch.Tensor, device: str, seed: int) -> list[dict]:
    seed_everything(seed)
    ae.to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    curve = []
    for step in range(1, STEPS + 1):
        x = frames[torch.randint(len(frames), (BATCH,))].to(device)
        z = ae.encode(x)
        z = z + Z_NOISE * torch.randn_like(z)
        loss = F.mse_loss(ae.decode(z), x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == STEPS:
            curve.append({"step": step, "mse": loss.item()})
            print(f"  step {step}: mse {loss.item():.5f}")
    free_memory(device)
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_device_argument(parser)
    args = parser.parse_args()
    seed_everything(0)
    rng = np.random.default_rng(0)
    env = make_env("doorkey")
    n_actions = 5

    def random_policy(obs):
        return torch.from_numpy(rng.integers(n_actions, size=len(obs)))

    frames = np.concatenate(
        [play_episode(env, "doorkey", random_policy, i).frames for i in range(EPISODES)]
    )
    x = to_tensor(frames)
    mean_image_mse = float(((x - x.mean(0)) ** 2).mean())
    print(f"{len(x)} frames; error of the average frame: {mean_image_mse:.5f}")
    out = {"frames": len(x), "mean_image_mse": mean_image_mse, "steps": STEPS, "z_noise": Z_NOISE}
    for name, make in (
        ("with_group_norm", lambda: GridAE(40)),
        ("without_group_norm", lambda: without_norm(GridAE(40))),
    ):
        print(name)
        t0 = time.perf_counter()
        out[name] = {
            "curve": train(make(), x, args.device, seed=0),
            "seconds": time.perf_counter() - t0,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"wrote {write_result(OUT / 'ae_check_doorkey.json', out)}")


if __name__ == "__main__":
    main()
