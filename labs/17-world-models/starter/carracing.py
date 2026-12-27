# Same as solution/carracing.py: nothing to write in this file.
"""CarRacing frames for the world model: collect with a random driver, crop, shrink to 64 x 64.

The environment is gymnasium's CarRacing-v3 with discrete actions: 0 do nothing, 1 steer
left, 2 steer right, 3 gas, 4 brake
(https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/box2d/car_racing.py).
Its 96 x 96 state image has a 12-pixel dashboard along the bottom (speed, ABS, steering and
gyro bars), which would let a model predict the next frame from numbers instead of the road,
so the bottom 12 rows are cropped. The camera zooms in for the first second (50 frames at
50 fps), so each episode starts after 50 frames of doing nothing.

One agent step repeats its action for ACTION_REPEAT = 4 environment frames. At 50 fps a
single frame barely moves the car, and a model that only has to predict one frame ahead
learns "the next frame equals this one".
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

ACTION_REPEAT = 4
SKIP_FRAMES = 50  # the zoom-in animation: t < 1 s at 50 fps
CROP_ROWS = 84  # 96 minus the 12-pixel dashboard
IMAGE_SIZE = 64
N_ACTIONS = 5
ACTION_NAMES = ("nothing", "left", "right", "gas", "brake")
# How a random driver picks its action. Mostly gas, so the car moves and the road changes.
ACTION_PROBS = (0.05, 0.2, 0.2, 0.5, 0.05)
STICKY = 0.6  # chance of keeping the previous action, so turns last several steps


def preprocess(frames: np.ndarray) -> np.ndarray:
    """(N, 96, 96, 3) uint8 frames to (N, 64, 64, 3) uint8: drop the dashboard, then shrink."""
    x = torch.from_numpy(frames[:, :CROP_ROWS]).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", antialias=True)
    return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def make_env() -> gym.Env:
    return gym.make("CarRacing-v3", continuous=False)


def random_action(rng: np.random.Generator, previous: int | None) -> int:
    if previous is not None and rng.random() < STICKY:
        return previous
    return int(rng.choice(N_ACTIONS, p=ACTION_PROBS))


def step_repeat(env: gym.Env, action: int) -> tuple[np.ndarray, float, bool]:
    """Repeat one action for ACTION_REPEAT frames. Returns the last frame, the reward sum, done."""
    total, done, frame = 0.0, False, None
    for _ in range(ACTION_REPEAT):
        frame, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
        if done:
            break
    return frame, total, done


def reset_env(env: gym.Env, seed: int) -> np.ndarray:
    """Start an episode and wait out the zoom-in. Returns the first usable frame."""
    env.reset(seed=seed)
    frame = None
    for _ in range(SKIP_FRAMES):
        frame, *_ = env.step(0)
    return frame


def collect(n_episodes: int, steps: int, seed: int) -> dict[str, np.ndarray]:
    """Drive `n_episodes` episodes of `steps` agent steps with the random driver.

    Returns frames (E, steps + 1, 64, 64, 3) uint8, actions (E, steps) int8 and rewards
    (E, steps) float32. An episode that ends early is dropped and replaced, so every
    episode has the same length.
    """
    env = make_env()
    rng = np.random.default_rng(seed)
    episodes = []
    attempt = 0
    while len(episodes) < n_episodes:
        frames = [reset_env(env, seed * 1000 + attempt)]
        attempt += 1
        actions, rewards, previous = [], [], None
        for _ in range(steps):
            previous = random_action(rng, previous)
            frame, reward, done = step_repeat(env, previous)
            frames.append(frame)
            actions.append(previous)
            rewards.append(reward)
            if done:
                break
        if len(actions) == steps:
            episodes.append((np.stack(frames), actions, rewards))
    env.close()
    return {
        "frames": preprocess(np.concatenate([e[0] for e in episodes])).reshape(
            n_episodes, steps + 1, IMAGE_SIZE, IMAGE_SIZE, 3
        ),
        "actions": np.array([e[1] for e in episodes], dtype=np.int8),
        "rewards": np.array([e[2] for e in episodes], dtype=np.float32),
    }
