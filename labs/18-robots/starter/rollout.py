# Starter version of solution/rollout.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""Run a policy in PushT, with an optional delay on every inference.

Time here is the simulator's: one step is 100 ms (PushT runs at 10 frames per second), and
a delay of 200 ms is 2 steps. Nothing sleeps. What a delay does to the robot is decided by
`execute`, which takes the environment and the policy as plain callables so that its
schedule can be tested with a fake of each.

Two ways to live with a delay of `d` steps, for a policy that returns a chunk of actions:

- synchronous: look, think (the arm holds still for `d` steps), then run `n` actions of the
  chunk. Every cycle costs `n + d` steps and the chunk starts from a view that is `d` steps old.
- asynchronous: keep running the current chunk while the next one is computed. The next chunk
  is requested `n` steps after the last one, comes back `d` steps later, and its first `d`
  actions, which are for steps that have already passed, are dropped. The arm never waits,
  except for the first `d` steps of the episode.

With `d = 0` the two are the same schedule: request at step 0, n, 2n, ..., and run `n`
actions from each. If the two disagree at 0 ms, the asynchronous loop has a bug.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Episode:
    success: bool
    max_reward: float  # the best coverage-based reward over the episode, 0 to 1
    steps: int
    actions: np.ndarray  # (steps, 2) targets sent to the arm
    inferences: int
    inference_seconds: float
    hold_steps: int = 0
    info: dict = field(default_factory=dict)


def execute(
    env,
    predict: Callable[[list], np.ndarray],
    seed: int,
    delay: int = 0,
    mode: str = "sync",
    n_action_steps: int | None = None,
    max_steps: int = 300,
) -> Episode:
    """Run one episode.

    `predict(history)` takes the list of raw observations so far (the newest last) and
    returns the next chunk of actions, shape (chunk, 2). `delay` is in steps. `mode` is
    "sync" or "async". `n_action_steps` is how many actions of a chunk to run (all of them
    if None; in async mode, at most `len(chunk) - delay`, because the first `delay` are stale).
    """
    raise NotImplementedError("TODO: write execute, see its docstring")


def make_env(max_steps: int = 300):
    """A single PushT environment with the observations the policies were trained on."""
    import gym_pusht  # noqa: F401  (registers the environment)
    import gymnasium as gym

    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=max_steps,
    )


class ObsHistory:
    """The last `n` observations, repeating the first one until there are `n` of them."""

    def __init__(self, n: int):
        self.n = n

    def take(self, history: list) -> list:
        recent = list(history[-self.n :])
        return [recent[0]] * (self.n - len(recent)) + recent


def evaluate(env, predict, seeds: list[int], **kwargs) -> list[Episode]:
    """`execute` once per seed. The same seeds give every policy the same starting positions."""
    return [execute(env, predict, seed, **kwargs) for seed in seeds]


__all__ = ["Episode", "ObsHistory", "evaluate", "execute", "make_env"]
