"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import numpy as np
import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def fixture_for(module: str):
    @pytest.fixture(scope="session")
    def _fixture():
        return importlib.import_module(f"{CODE}.{module}")

    return _fixture


stats = fixture_for("stats")
rollout = fixture_for("rollout")
train = fixture_for("train")


class FakeEnv:
    """A one-dimensional stand-in for PushT. The arm goes where it is told; episodes never end
    by themselves, so `max_steps` is what stops them."""

    def __init__(self):
        self.t = 0
        self.sent = []

    def reset(self, seed=None):
        self.t, self.sent = 0, []
        return {"agent_pos": np.zeros(2, dtype=np.float32)}, {}

    def step(self, action):
        self.t += 1
        self.sent.append(float(action[0]))
        obs = {"agent_pos": np.asarray(action, dtype=np.float32)}
        return obs, 0.0, False, False, {"is_success": False}


def timed_policy(chunk: int):
    """A policy that plans for the time it looked: its action j is meant for step looked_at + j,
    and its value is that step number. An action that arrives late shows up as a value smaller
    than the step it is run at."""

    def predict(history):
        now = len(history) - 1
        return np.array([[now + j, 0.0] for j in range(chunk)], dtype=np.float32)

    return predict


class TerminatingEnv(FakeEnv):
    """Like FakeEnv, but the episode ends in success at step `end`."""

    def __init__(self, end):
        super().__init__()
        self.end = end

    def step(self, action):
        obs, reward, _, _, info = super().step(action)
        done = self.t >= self.end
        return obs, 0.5 if done else 0.1, done, False, {"is_success": done}
