"""PPO, small enough to read, used on a real environment and on an imagined one.

The same code trains both agents of step 2. The model-free agent runs it on `VecGrid`, the
real MiniGrid. The imagination agent runs it on `DreamEnv`, the learned model. Either is an
object with `n` copies, `observe()` for the current observations and `step(actions)` for
(new observations, rewards, dones), as in gridworld.py. The learning is the one of
Schulman et al., https://arxiv.org/abs/1707.06347, with generalised advantage estimation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

GAMMA, LAMBDA = 0.99, 0.95
CLIP, VF_COEF, ENT_COEF = 0.2, 0.5, 0.01


class PixelNet(nn.Module):
    """A convolutional actor-critic on (3, H, W) images."""

    def __init__(self, size: int, n_actions: int):
        super().__init__()
        conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten(),
        )  # fmt: skip
        flat = conv(torch.zeros(1, 3, size, size)).shape[1]
        self.body = nn.Sequential(conv, nn.Linear(flat, 256), nn.ReLU())
        self.pi = nn.Linear(256, n_actions)
        self.v = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)


class LatentNet(nn.Module):
    """An actor-critic on the world model's latent vectors."""

    def __init__(self, latent: int, n_actions: int):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(latent, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.pi = nn.Linear(256, n_actions)
        self.v = nn.Linear(256, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.pi(h), self.v(h).squeeze(-1)


def gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation.

    rewards, values and dones are (T, N): the reward after the action at step t, the critic's
    value of the observation before it, and 1.0 if the episode ended with that action.
    last_value (N,) is the critic's value of the observation after step T - 1. After a done,
    the next value is not used (the next observation belongs to a new episode).
    Returns the advantages (T, N) and the returns, advantages + values.
    """
    # BEGIN SOLUTION
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        running = delta + gamma * lam * not_done * running
        adv[t] = running
    return adv, adv + values
    # END SOLUTION


def ppo_loss(
    logits: torch.Tensor,
    value: torch.Tensor,
    action: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret: torch.Tensor,
    clip: float = CLIP,
    vf_coef: float = VF_COEF,
    ent_coef: float = ENT_COEF,
) -> tuple[torch.Tensor, dict[str, float]]:
    """The PPO loss for one minibatch: clipped policy term, value error, entropy bonus.

    logits (B, A) and value (B,) come from the network being trained; action, old_logp, adv
    and ret are from the rollout. The advantage is normalised over the batch first.
    The loss is policy_loss + vf_coef * value_loss - ent_coef * entropy, where the policy
    loss is -mean(min(ratio * adv, clip(ratio, 1 - clip, 1 + clip) * adv)) and the value loss
    is the mean of half the squared error. Returns the loss and its parts as floats.
    """
    # BEGIN SOLUTION
    dist = torch.distributions.Categorical(logits=logits)
    logp = dist.log_prob(action)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = (logp - old_logp).exp()
    policy_loss = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    value_loss = 0.5 * ((value - ret) ** 2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
    parts = {
        "policy": policy_loss.item(),
        "value": value_loss.item(),
        "entropy": entropy.item(),
    }
    return loss, parts
    # END SOLUTION


@dataclass
class PPOConfig:
    n_steps: int = 128  # steps per copy per update
    epochs: int = 4
    minibatches: int = 4
    lr: float = 5e-4
    max_grad_norm: float = 0.5


def sample_actions(net: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        logits, _ = net(obs)
    return torch.distributions.Categorical(logits=logits).sample()


def train_ppo(
    net: nn.Module,
    env,
    n_updates: int,
    cfg: PPOConfig | None = None,
    after_update: Callable[[int], None] | None = None,
) -> None:
    """Run `n_updates` PPO updates of `net` on `env`, calling after_update(i) after each."""
    cfg = cfg or PPOConfig()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    for update in range(n_updates):
        obs_buf, act_buf, logp_buf, val_buf = [], [], [], []
        rew_buf, done_buf = [], []
        obs = env.observe()
        for _ in range(cfg.n_steps):
            with torch.no_grad():
                logits, value = net(obs)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            obs_buf.append(obs)
            act_buf.append(action)
            logp_buf.append(dist.log_prob(action))
            val_buf.append(value)
            obs, reward, done = env.step(action)
            rew_buf.append(reward)
            done_buf.append(done)
        with torch.no_grad():
            _, last_value = net(obs)
        rewards, dones = torch.stack(rew_buf), torch.stack(done_buf)
        values = torch.stack(val_buf)
        adv, ret = gae(rewards, values, dones, last_value)
        b_obs = torch.stack(obs_buf).flatten(0, 1)
        b_act, b_logp = torch.stack(act_buf).flatten(), torch.stack(logp_buf).flatten()
        b_adv, b_ret = adv.flatten(), ret.flatten()
        size = len(b_act)
        for _ in range(cfg.epochs):
            perm = torch.randperm(size)
            for idx in perm.chunk(cfg.minibatches):
                logits, value = net(b_obs[idx])
                loss, _ = ppo_loss(logits, value, b_act[idx], b_logp[idx], b_adv[idx], b_ret[idx])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
        if after_update is not None:
            after_update(update + 1)
