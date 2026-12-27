"""A latent world model of MiniGrid, and the imagined environment built from it.

The model has four parts, all small:

  GridAE    image -> 32-number latent z, and back. Trained to rebuild its input.
  next z    an MLP: (z_t, action_t) -> z_{t+1}, as z_t plus a learned change.
  reward    an MLP: (z_t, action_t, t / max_steps) -> reward. The step count goes in because
            the goal reward 1 - 0.9 * t / max_steps depends on it and a picture does not show it.
  done      an MLP: (z_t, action_t) -> chance that the episode ends with this action.

The latent lies in [-1, 1] (the encoder ends in tanh, and a predicted latent is clamped to
the same range), so a long imagined rollout cannot run off to infinity. The latent is not a
probability distribution and has no KL term. That makes it easy to read and train, and it
means the dynamics are learned on whatever the encoder happens to produce.
Noise added to z while the autoencoder trains makes the decoder, and the heads that read z,
tolerate a latent that is a little off, which is what a prediction is.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .gridworld import TASKS, Episode, to_tensor

LATENT = 32
Z_NOISE = 0.05  # standard deviation of the noise added to z while the autoencoder trains


class GridAE(nn.Module):
    """Convolutions with group normalisation. Without the normalisation, the autoencoder sat at
    the error of predicting the average frame for thousands of steps on DoorKey, whose layout
    changes every episode, and never learned the agent or the key (see NOTES.md)."""

    def __init__(self, size: int, latent: int = LATENT):
        super().__init__()
        self.side = size // 8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(8, 128), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * self.side**2, latent),
            nn.Tanh(),
        )  # fmt: skip
        self.from_z = nn.Linear(latent, 128 * self.side**2)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )  # fmt: skip

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(F.relu(self.from_z(z)).view(-1, 128, self.side, self.side))


def mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out),
    )


class GridWorldModel(nn.Module):
    def __init__(self, task: str, latent: int = LATENT):
        super().__init__()
        self.n_actions = len(TASKS[task].actions)
        self.max_steps = TASKS[task].max_steps
        self.ae = GridAE(TASKS[task].size, latent)
        self.dynamics = mlp(latent + self.n_actions, 256, latent)
        self.reward = mlp(latent + self.n_actions + 1, 128, 1)
        self.done = mlp(latent + self.n_actions, 128, 1)

    def _za(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.cat([z, F.one_hot(a, self.n_actions).float()], dim=-1)

    def next_z(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return (z + self.dynamics(self._za(z, a))).clamp(-1.0, 1.0)

    def reward_of(self, z: torch.Tensor, a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self._za(z, a), (t.float() / self.max_steps)[..., None]], dim=-1)
        return self.reward(x).squeeze(-1)

    def done_logit(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.done(self._za(z, a)).squeeze(-1)


class Buffer:
    """Real episodes, kept as flat arrays so a window of consecutive steps is a slice."""

    def __init__(self):
        self.episodes: list[Episode] = []

    def add(self, ep: Episode) -> None:
        self.episodes.append(ep)

    @property
    def steps(self) -> int:
        return sum(len(e.actions) for e in self.episodes)

    def arrays(self) -> dict[str, np.ndarray]:
        """One row per step: the frame before and after it, action, reward, done flag, step
        index within the episode, and the episode number."""
        cols: dict[str, list] = {
            k: [] for k in ("obs", "next_obs", "action", "reward", "term", "t", "ep")
        }
        for i, e in enumerate(self.episodes):
            n = len(e.actions)
            cols["obs"].append(e.frames[:-1])
            cols["next_obs"].append(e.frames[1:])
            cols["action"].append(e.actions)
            cols["reward"].append(e.rewards)
            term = np.zeros(n, dtype=np.float32)
            term[-1] = float(e.terminated)
            cols["term"].append(term)
            cols["t"].append(np.arange(n))
            cols["ep"].append(np.full(n, i))
        return {k: np.concatenate(v) for k, v in cols.items()}

    def first_frames(self) -> np.ndarray:
        return np.stack([e.frames[0] for e in self.episodes])


UNROLL = 4  # steps the dynamics is unrolled during training, on its own predictions


def world_model_loss(
    model: GridWorldModel,
    z: torch.Tensor,
    z_next: torch.Tensor,
    action: torch.Tensor,
    reward: torch.Tensor,
    term: torch.Tensor,
    t: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """The loss of the dynamics, reward and done heads on windows of consecutive steps.

    All arguments are (B, K): z[:, 0] is the encoded frame before the window's first step,
    and for every k, z_next[:, k] is the encoded frame after step k, action[:, k] the action,
    reward[:, k] the reward, term[:, k] 1.0 if the action ended the episode at the goal,
    t[:, k] the step index in its episode and valid[:, k] 1.0 if step k exists (a window that
    runs past the end of its episode is padded and has valid 0 there). The latents are targets:
    no gradient flows into the encoder from here.

    The model starts from z[:, 0] and predicts K steps in a row, feeding each predicted latent
    back in (not the encoded one). The loss is the mean over valid steps of three terms:
    the squared error of the predicted latent against z_next (averaged over the latent
    dimensions), the squared error of the predicted reward, and the binary cross-entropy of
    the done logit against term. The reward and done heads read the predicted latent too, so
    they learn to be right about what the model will actually show them.
    Returns the sum and each term as a float.
    """
    # BEGIN SOLUTION
    zk = z[:, 0]
    lat = rew = done = 0.0
    n_valid = valid.sum().clamp(min=1.0)
    for k in range(action.shape[1]):
        a = action[:, k]
        pred_r = model.reward_of(zk, a, t[:, k])
        logit = model.done_logit(zk, a)
        zk = model.next_z(zk, a)
        w = valid[:, k]
        lat = lat + (w * ((zk - z_next[:, k]) ** 2).mean(-1)).sum() / n_valid
        rew = rew + (w * (pred_r - reward[:, k]) ** 2).sum() / n_valid
        done = (
            done
            + (w * F.binary_cross_entropy_with_logits(logit, term[:, k], reduction="none")).sum()
            / n_valid
        )
    parts = {
        "latent": float(lat.detach()),
        "reward": float(rew.detach()),
        "done": float(done.detach()),
    }
    return lat + rew + done, parts
    # END SOLUTION


def train_world_model(
    model: GridWorldModel,
    buffer: Buffer,
    device: str,
    ae_steps: int,
    dyn_steps: int,
    batch: int = 128,
    lr: float = 1e-3,
    free=lambda device: None,
) -> dict[str, float]:
    """Fit the autoencoder on every frame in the buffer, then the dynamics and heads on windows."""
    data = buffer.arrays()
    frames = np.concatenate([data["obs"], data["next_obs"][-1:]])
    n = len(frames)
    ae_opt = torch.optim.Adam(model.ae.parameters(), lr=lr)
    recon = 0.0
    for _ in range(ae_steps):
        x = to_tensor(frames[np.random.randint(n, size=batch)]).to(device)
        z = model.ae.encode(x)
        z = z + Z_NOISE * torch.randn_like(z)
        loss = F.mse_loss(model.ae.decode(z), x)
        ae_opt.zero_grad()
        loss.backward()
        ae_opt.step()
        recon = loss.item()
    free(device)

    # Encode everything once: the targets for the dynamics.
    with torch.no_grad():
        z_all = torch.cat(
            [
                model.ae.encode(to_tensor(data["obs"][i : i + 512]).to(device))
                for i in range(0, len(data["obs"]), 512)
            ]
        )
        zn_all = torch.cat(
            [
                model.ae.encode(to_tensor(data["next_obs"][i : i + 512]).to(device))
                for i in range(0, len(data["obs"]), 512)
            ]
        )
    free(device)
    action = torch.from_numpy(data["action"]).long().to(device)
    reward = torch.from_numpy(data["reward"]).to(device)
    term = torch.from_numpy(data["term"]).to(device)
    t_idx = torch.from_numpy(data["t"]).long().to(device)
    ep = torch.from_numpy(data["ep"]).long().to(device)
    N = len(action)
    opt = torch.optim.Adam(
        [p for name, p in model.named_parameters() if not name.startswith("ae.")], lr=lr
    )
    parts = {}
    for _ in range(dyn_steps):
        start = torch.randint(N, (batch,), device=device)
        idx = (start[:, None] + torch.arange(UNROLL, device=device)).clamp(max=N - 1)
        valid = (
            (ep[idx] == ep[start][:, None])
            & (start[:, None] + torch.arange(UNROLL, device=device) < N)
        ).float()
        # Once a window leaves its episode, stay out: a later step cannot be valid again.
        valid = torch.cumprod(valid, dim=1)
        loss, parts = world_model_loss(
            model, z_all[idx], zn_all[idx], action[idx], reward[idx], term[idx], t_idx[idx], valid
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    free(device)
    return {"ae_recon_mse": recon, **parts}


@torch.no_grad()
def encode_frames(model: GridWorldModel, frames: np.ndarray, device: str) -> torch.Tensor:
    return torch.cat(
        [
            model.ae.encode(to_tensor(frames[i : i + 512]).to(device))
            for i in range(0, len(frames), 512)
        ]
    )


class DreamEnv:
    """An environment made of the model: n imagined games that start from real first frames.

    A game ends when the done head says so (probability above 0.5) or after max_steps; then
    it restarts from another real first frame. Same interface as VecGrid. `steps` counts
    imagined steps, which cost no real experience.
    """

    def __init__(self, model: GridWorldModel, starts: torch.Tensor, n: int):
        self.model, self.starts, self.n = model, starts, n
        self.steps = 0
        self.z = starts[torch.randint(len(starts), (n,), device=starts.device)]
        self.t = torch.zeros(n, dtype=torch.long, device=starts.device)

    def observe(self) -> torch.Tensor:
        return self.z

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reward = self.model.reward_of(self.z, actions, self.t)
        done = torch.sigmoid(self.model.done_logit(self.z, actions)) > 0.5
        self.z = self.model.next_z(self.z, actions)
        self.t = self.t + 1
        done = done | (self.t >= self.model.max_steps)
        fresh = self.starts[torch.randint(len(self.starts), (self.n,), device=self.z.device)]
        self.z = torch.where(done[:, None], fresh, self.z)
        self.t = torch.where(done, torch.zeros_like(self.t), self.t)
        self.steps += self.n
        return self.z, reward, done.float()
