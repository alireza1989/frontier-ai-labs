# Same as solution/step1.py: nothing to write in this file.
"""Step 1: a latent world model of CarRacing, in the style of Ha and Schmidhuber.

Run with ./run.sh step1. Writes step1_carracing.json and two figures to results/.

1. Data: a random driver (mostly gas, sticky turns) plays 104 episodes of 100 agent steps,
   each step repeating its action for 4 frames. 100 episodes train the model, 4 are held out.
   (CarRacing stops an episode after 1,000 frames, 50 of which are the zoom-in, so 100
   steps of 4 frames leave room for the driver to leave the road without ending the episode.)
2. VAE: 64 x 64 frames to a 32-number latent, trained on the 10,100 training frames.
3. Dynamics: a GRU that reads (latent, action) and predicts the next latent, trained on
   random 32-step windows of the training episodes, with a little noise on its inputs so
   that it copes with its own slightly wrong predictions when it runs free.

The check is the brief's: decode some reconstructions and some predicted next frames, and
make sure the predictions respond to the action. Here that is measured, on held-out
windows (8 real steps of context, then 8 imagined), by predicting with the true action and
with another window's actions, and by comparing both with "the next frame is the last
frame", which ignores the action and the road.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from flab import plot, results_dir, seed_everything, write_result

from .carracing import ACTION_NAMES, collect
from .devices import add_device_argument, free_memory
from .worldmodel import VAE, Dynamics, imagine, vae_loss

OUT = results_dir(__package__)
SMALL = os.environ.get("FLAB_SMALL") == "1"

N_EPISODES, N_HELD_OUT = (8, 2) if SMALL else (104, 4)
STEPS = 40 if SMALL else 100
VAE_EPOCHS = 2 if SMALL else 30
VAE_BATCH = 128
DYN_STEPS = 100 if SMALL else 4000
DYN_BATCH, DYN_WINDOW, INPUT_NOISE = 64, 32, 0.1
CONTEXT, HORIZON = 8, 8
SEED = 0


def to_tensor(frames: np.ndarray, device: str) -> torch.Tensor:
    """(N, 64, 64, 3) uint8 to (N, 3, 64, 64) floats in [0, 1]."""
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255


def train_vae(frames: np.ndarray, device: str, epochs: int) -> tuple[VAE, list[float]]:
    vae = VAE().to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    flat = frames.reshape(-1, *frames.shape[2:])
    curve = []
    for epoch in range(epochs):
        order = np.random.permutation(len(flat))
        total, n = 0.0, 0
        for i in range(0, len(order) - VAE_BATCH + 1, VAE_BATCH):
            x = to_tensor(flat[np.sort(order[i : i + VAE_BATCH])], device)
            recon, mu, logvar = vae(x)
            loss = vae_loss(x, recon, mu, logvar)
            opt.zero_grad()
            loss.total.backward()
            opt.step()
            total += loss.recon.item() / x[0].numel()
            n += 1
        curve.append(total / n)
        free_memory(device)
        print(f"  vae epoch {epoch + 1}/{epochs}: mean squared error per value {curve[-1]:.5f}")
    return vae.eval(), curve


@torch.no_grad()
def encode(vae: VAE, frames: np.ndarray, device: str) -> torch.Tensor:
    """Latent means for (E, T, 64, 64, 3) frames: (E, T, latent), on the CPU."""
    flat = frames.reshape(-1, *frames.shape[2:])
    out = []
    for i in range(0, len(flat), 256):
        out.append(vae.encode(to_tensor(flat[i : i + 256], device))[0].cpu())
        free_memory(device)
    return torch.cat(out).view(*frames.shape[:2], -1)


def train_dynamics(
    z: torch.Tensor, actions: torch.Tensor, device: str, steps: int
) -> tuple[Dynamics, list[float]]:
    dyn = Dynamics().to(device)
    opt = torch.optim.Adam(dyn.parameters(), lr=1e-3)
    n_ep, n_steps = actions.shape
    curve, running = [], 0.0
    for step in range(1, steps + 1):
        ep = torch.randint(n_ep, (DYN_BATCH,))
        start = torch.randint(n_steps - DYN_WINDOW + 1, (DYN_BATCH,))
        idx = start[:, None] + torch.arange(DYN_WINDOW)
        zin = z[ep[:, None], idx].to(device)
        target = z[ep[:, None], idx + 1].to(device)
        a = actions[ep[:, None], idx].to(device)
        pred, _ = dyn(zin + INPUT_NOISE * torch.randn_like(zin), a)
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        running += float(loss)
        if step % 500 == 0 or step == steps:
            curve.append(running / (500 if step % 500 == 0 else step % 500))
            running = 0.0
            print(f"  dynamics step {step}/{steps}: mean squared error in latent {curve[-1]:.4f}")
    return dyn.eval(), curve


def windows(n_ep: int, n_steps: int, stride: int) -> list[tuple[int, int]]:
    """(episode, start) of every held-out window of CONTEXT + HORIZON frames."""
    return [
        (e, s) for e in range(n_ep) for s in range(0, n_steps + 1 - (CONTEXT + HORIZON), stride)
    ]


def mse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-value squared error between images, averaged over each image: (B, K, ...) to (B, K)."""
    return ((a - b) ** 2).flatten(2).mean(2)


@torch.no_grad()
def evaluate(vae, dyn, frames, actions, z, device, rng) -> dict:
    """Held-out errors of the decoded predictions, with the true actions and with wrong ones."""
    wins = windows(len(frames), actions.shape[1], stride=4)
    e = torch.tensor([w[0] for w in wins])
    s = torch.tensor([w[1] for w in wins])
    c_idx = s[:, None] + torch.arange(CONTEXT)
    zc, ac = z[e[:, None], c_idx].to(device), actions[e[:, None], c_idx].to(device)
    f_idx = s[:, None] + CONTEXT + torch.arange(HORIZON)  # frames being predicted
    a_idx = s[:, None] + CONTEXT + torch.arange(HORIZON - 1)
    af = actions[e[:, None], a_idx].to(device)
    real = torch.stack(
        [
            to_tensor(frames[ei, fi.numpy()], device)
            for ei, fi in zip(e.tolist(), f_idx, strict=True)
        ]
    )
    last = torch.stack(
        [
            to_tensor(frames[ei, si + CONTEXT - 1 : si + CONTEXT], device)
            for ei, si in zip(e.tolist(), s.tolist(), strict=True)
        ]
    )

    def decoded(ac_, af_):
        zs = imagine(dyn, zc, ac_, af_)
        out = torch.cat([vae.decode(zs[:, k]).unsqueeze(1) for k in range(HORIZON)], dim=1)
        free_memory(device)
        return out

    # Wrong actions: those of another window, shifted by a random amount so none is its own.
    shift = int(rng.integers(1, len(wins)))
    roll = (torch.arange(len(wins)) + shift) % len(wins)
    same = (actions[e[:, None], c_idx] == actions[e[roll][:, None], c_idx[roll]]).all(1)
    pred_true = decoded(ac, af)
    pred_wrong = decoded(ac[roll], af[roll])
    copy_last = last.expand(-1, HORIZON, -1, -1, -1)
    recon = torch.cat(
        [vae.decode(vae.encode(real[:, k])[0]).unsqueeze(1) for k in range(HORIZON)], dim=1
    )
    err = {
        "reconstruction": mse(recon, real).mean(0),
        "true_actions": mse(pred_true, real).mean(0),
        "wrong_actions": mse(pred_wrong, real).mean(0),
        "copy_last_frame": mse(copy_last, real).mean(0),
    }
    # In latent space, where the model is trained: does the true action beat a wrong one?
    zt = z[e[:, None], f_idx].to(device)
    zp_true = imagine(dyn, zc, ac, af)
    zp_wrong = imagine(dyn, zc, ac[roll], af[roll])
    lat_true = ((zp_true - zt) ** 2).mean((0, 2))
    lat_wrong = ((zp_wrong - zt) ** 2).mean((0, 2))
    return {
        "n_windows": len(wins),
        "windows_with_identical_context_actions": int(same.sum()),
        "pixel_mse_by_step": {k: [float(x) for x in v.cpu()] for k, v in err.items()},
        "latent_mse_by_step": {
            "true_actions": [float(x) for x in lat_true.cpu()],
            "wrong_actions": [float(x) for x in lat_wrong.cpu()],
        },
        "one_step_true_beats_wrong": float(
            (mse(pred_true, real)[:, 0] < mse(pred_wrong, real)[:, 0]).float().mean()
        ),
        "one_step_true_beats_copy": float(
            (mse(pred_true, real)[:, 0] < mse(copy_last, real)[:, 0]).float().mean()
        ),
        "_pred_true": pred_true.cpu(),
        "_pred_wrong": pred_wrong.cpu(),
        "_real": real.cpu(),
        "_wins": wins,
    }


@torch.no_grad()
def counterfactuals(
    vae, dyn, frames, actions, z, device, ep: int, start: int
) -> dict[str, torch.Tensor]:
    """From one real context, imagine HORIZON frames under four constant actions."""
    idx = start + torch.arange(CONTEXT)
    zc = z[ep, idx][None].to(device)
    ac = actions[ep, idx][None].to(device)
    out = {}
    for name in ("left", "right", "gas", "brake"):
        a = ACTION_NAMES.index(name)
        af = torch.full((1, HORIZON - 1), a, device=device)
        ac_cf = ac.clone()
        ac_cf[:, -1] = a
        zs = imagine(dyn, zc, ac_cf, af)
        out[name] = torch.cat([vae.decode(zs[:, k]) for k in range(HORIZON)]).cpu()
    return out


def draw_reconstructions(vae, frames, device, path: Path) -> None:
    plot.use_style()
    idx = np.linspace(0, frames.shape[1] - 1, 10).astype(int)
    real = to_tensor(frames[0, idx], device)
    with torch.no_grad():
        rec = vae.decode(vae.encode(real)[0]).cpu()
    fig, axes = plot.plt.subplots(2, len(idx), figsize=(1.3 * len(idx), 2.9))
    for j in range(len(idx)):
        axes[0, j].imshow(real[j].cpu().permute(1, 2, 0))
        axes[1, j].imshow(rec[j].permute(1, 2, 0))
        axes[0, j].set_title(f"frame {idx[j]}", fontsize=8)
    axes[0, 0].set_ylabel("real", rotation=0, labelpad=22)
    axes[1, 0].set_ylabel("decoded", rotation=0, labelpad=26)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Held-out episode: frames and what the VAE rebuilds from 32 numbers", x=0.02, ha="left"
    )
    plot.save(fig, path)


def draw_predictions(info, cf, vae, frames, ep_start, device, path: Path) -> None:
    """Top: real frames, imagined with the true actions, imagined with wrong actions.
    Bottom: from one context, imagined under four constant actions."""
    plot.use_style()
    w = info["_wins"]
    picks = [0, len(w) // 2]
    rows = []
    for p in picks:
        rows += [
            (f"window {p}: real", info["_real"][p]),
            ("true actions", info["_pred_true"][p]),
            ("another window's actions", info["_pred_wrong"][p]),
        ]
    rows += [(f"always {name}", imgs) for name, imgs in cf.items()]
    fig, axes = plot.plt.subplots(
        len(rows), HORIZON, figsize=(1.2 * HORIZON + 1.6, 1.25 * len(rows))
    )
    for i, (label, imgs) in enumerate(rows):
        for k in range(HORIZON):
            axes[i, k].imshow(imgs[k].permute(1, 2, 0).clamp(0, 1))
            axes[i, k].set_xticks([])
            axes[i, k].set_yticks([])
        axes[i, 0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    for k in range(HORIZON):
        axes[0, k].set_title(f"{k + 1} ahead", fontsize=8)
    ep, start = ep_start
    fig.suptitle(
        "Held-out predictions. Rows 1 to 6: two windows. Last four: one window (episode "
        f"{ep}, step {start}), the same context, a different constant action",
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=9,
    )
    fig.subplots_adjust(top=0.94, hspace=0.12)
    plot.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_device_argument(parser)
    args = parser.parse_args()
    device = args.device
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    timings = {}

    t0 = time.perf_counter()
    cache = Path("outputs/work") / f"carracing_{N_EPISODES}x{STEPS}.npz"
    if cache.exists():
        data = dict(np.load(cache))
        print(f"loaded {cache}")
    else:
        print(f"driving {N_EPISODES} episodes of {STEPS} steps (4 frames each) ...")
        data = collect(N_EPISODES, STEPS, SEED)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **data)
    timings["collect_s"] = time.perf_counter() - t0
    frames, actions = data["frames"], torch.from_numpy(data["actions"].astype(np.int64))
    n_train = N_EPISODES - N_HELD_OUT
    print(f"{frames.shape[0]} episodes, {frames.shape[1]} frames each; {n_train} to train")

    t0 = time.perf_counter()
    vae, vae_curve = train_vae(frames[:n_train], device, VAE_EPOCHS)
    timings["train_vae_s"] = time.perf_counter() - t0
    z = encode(vae, frames, device)

    t0 = time.perf_counter()
    dyn, dyn_curve = train_dynamics(z[:n_train], actions[:n_train], device, DYN_STEPS)
    timings["train_dynamics_s"] = time.perf_counter() - t0

    held = slice(n_train, None)
    info = evaluate(vae, dyn, frames[held], actions[held], z[held], device, rng)
    ep, start = 0, 60 if not SMALL else 10
    cf = counterfactuals(vae, dyn, frames[held], actions[held], z[held], device, ep, start)
    draw_reconstructions(vae, frames[held], device, OUT / "step1_reconstructions.png")
    draw_predictions(
        info, cf, vae, frames[held], (ep, start), device, OUT / "step1_predictions.png"
    )

    # How different are the four counterfactual rollouts from each other at the last step?
    last = torch.stack([v[-1] for v in cf.values()])
    spread = float(
        ((last[:, None] - last[None]) ** 2).mean((2, 3, 4))[~torch.eye(4, dtype=bool)].mean()
    )
    result = {
        "device": device,
        "episodes": N_EPISODES,
        "held_out_episodes": N_HELD_OUT,
        "agent_steps_per_episode": STEPS,
        "action_repeat_frames": 4,
        "train_frames": n_train * (STEPS + 1),
        "vae_epochs": VAE_EPOCHS,
        "dynamics_steps": DYN_STEPS,
        "vae_train_mse_per_epoch": vae_curve,
        "dynamics_train_latent_mse": dyn_curve,
        "timings_s": timings,
        "counterfactual_spread_mse_at_last_step": spread,
        **{k: v for k, v in info.items() if not k.startswith("_")},
    }
    path = write_result(OUT / "step1_carracing.json", result)
    pm = result["pixel_mse_by_step"]
    print(
        f"pixel MSE, step 1 ahead: recon {pm['reconstruction'][0]:.5f}, true actions "
        f"{pm['true_actions'][0]:.5f}, wrong actions {pm['wrong_actions'][0]:.5f}, "
        f"copy last frame {pm['copy_last_frame'][0]:.5f}"
    )
    print(
        f"pixel MSE, step {HORIZON} ahead: true {pm['true_actions'][-1]:.5f}, wrong "
        f"{pm['wrong_actions'][-1]:.5f}, copy {pm['copy_last_frame'][-1]:.5f}"
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
