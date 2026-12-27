# Same as solution/gridworld.py: nothing to write in this file.
"""MiniGrid with pixel observations, many copies at once, and a fixed evaluation.

Two tasks, both seen as the whole grid drawn in 8-pixel tiles (the agent is a triangle that
points the way it faces):

  empty    MiniGrid-Empty-Random-6x6-v0: walk to the green square. A 48 x 48 image.
  doorkey  MiniGrid-DoorKey-5x5-v0: pick up the key, open the door, walk to the green
           square. A 40 x 40 image.

Both give 1 - 0.9 * (steps taken / max steps) for reaching the goal and 0 otherwise
(https://github.com/Farama-Foundation/Minigrid/blob/v3.3.0/minigrid/minigrid_env.py, `_reward`).
An agent that carries the key is not drawn with it, but the key is gone from the floor,
so the picture still says whether it has the key.

Only the actions that matter are offered: turn left, turn right, move forward for empty;
those and pick up and toggle (open a door) for doorkey. Drop is left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper


@dataclass(frozen=True)
class Task:
    env_id: str
    actions: tuple[int, ...]  # MiniGrid action numbers we offer, in order
    size: int  # side of the image in pixels
    max_steps: int


TASKS = {
    "empty": Task("MiniGrid-Empty-Random-6x6-v0", (0, 1, 2), 48, 144),
    "doorkey": Task("MiniGrid-DoorKey-5x5-v0", (0, 1, 2, 3, 5), 40, 250),
}


def make_env(task: str) -> gym.Env:
    return ImgObsWrapper(RGBImgObsWrapper(gym.make(TASKS[task].env_id), tile_size=8))


def to_tensor(obs: np.ndarray) -> torch.Tensor:
    """(..., H, W, 3) uint8 to (..., 3, H, W) floats in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(obs)).movedim(-1, -3).float() / 255


class VecGrid:
    """`n` copies of a task, stepped together. An episode that ends is replaced by a new one.

    The copies are reset with seeds seed, seed + 1, ... and then with a running counter, so
    two VecGrids with the same seed play the same layouts. `steps` counts every call to a
    copy's step(), which is how this lab counts real experience.
    """

    def __init__(self, task: str, n: int, seed: int):
        self.task, self.n = TASKS[task], n
        self.envs = [make_env(task) for _ in range(n)]
        self.next_seed = seed + n
        self.steps = 0
        self.returns = np.zeros(n)
        self.finished: list[tuple[float, int]] = []  # (return, length) of ended episodes
        self.lengths = np.zeros(n, dtype=int)
        self.obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])

    def observe(self) -> torch.Tensor:
        return to_tensor(self.obs)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Take one action in each copy. Returns the new observation (after any reset),
        the reward and whether the episode ended."""
        rewards, dones = np.zeros(self.n, dtype=np.float32), np.zeros(self.n, dtype=np.float32)
        for i, (env, a) in enumerate(zip(self.envs, actions.tolist(), strict=True)):
            obs, r, terminated, truncated, _ = env.step(self.task.actions[a])
            self.steps += 1
            self.returns[i] += r
            self.lengths[i] += 1
            rewards[i] = r
            if terminated or truncated:
                dones[i] = 1.0
                self.finished.append((self.returns[i], self.lengths[i]))
                self.returns[i], self.lengths[i] = 0.0, 0
                obs, _ = env.reset(seed=self.next_seed)
                self.next_seed += 1
            self.obs[i] = obs
        return self.observe(), torch.from_numpy(rewards), torch.from_numpy(dones)


def evaluate(act, task: str, n_episodes: int = 100, seed: int = 10_000) -> dict[str, float]:
    """Play one episode in each of `n_episodes` fixed layouts, all at once.

    `act` maps a batch of observations (B, 3, H, W) to actions (B,). The layouts are the
    same for every call, so two agents or two checkpoints are compared on the same games.
    These steps are measurement, not training, and are not counted as experience.
    """
    envs = [make_env(task) for _ in range(n_episodes)]
    obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(envs)])
    alive = np.ones(n_episodes, dtype=bool)
    returns = np.zeros(n_episodes)
    lengths = np.zeros(n_episodes)
    while alive.any():
        actions = act(to_tensor(obs)).tolist()
        for i in np.flatnonzero(alive):
            o, r, terminated, truncated, _ = envs[i].step(TASKS[task].actions[actions[i]])
            obs[i] = o
            returns[i] += r
            lengths[i] += 1
            if terminated or truncated:
                alive[i] = False
    return {
        "return": float(returns.mean()),
        "success": float((returns > 0).mean()),
        "length": float(lengths.mean()),
    }


@dataclass
class Episode:
    frames: np.ndarray  # (T + 1, H, W, 3) uint8
    actions: np.ndarray  # (T,) our action numbers
    rewards: np.ndarray  # (T,)
    terminated: bool  # the last step reached the goal (False if the episode timed out)


def play_episode(env: gym.Env, task: str, act, seed: int) -> Episode:
    """Play one whole episode, choosing actions with `act(obs (1, 3, H, W)) -> (1,)`."""
    obs, _ = env.reset(seed=seed)
    frames, actions, rewards = [obs], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        a = int(act(to_tensor(obs)[None])[0])
        obs, r, terminated, truncated, _ = env.step(TASKS[task].actions[a])
        frames.append(obs)
        actions.append(a)
        rewards.append(r)
    return Episode(np.stack(frames), np.array(actions), np.array(rewards, np.float32), terminated)
