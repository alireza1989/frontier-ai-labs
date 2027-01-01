# Same as solution/policies.py: nothing to write in this file.
"""Load a trained LeRobot policy and turn it into `predict(history) -> chunk of actions`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .rollout import ObsHistory


def device_name() -> str:
    """MPS on an Apple silicon Mac, CUDA if there is a GPU, else the CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_policy(checkpoint: Path, device: str | None = None):
    """(policy, preprocessor, postprocessor) from a `pretrained_model` folder."""
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.pretrained import PreTrainedConfig

    device = device or device_name()
    config = PreTrainedConfig.from_pretrained(str(checkpoint))
    config.device = device
    policy = get_policy_class(config.type).from_pretrained(str(checkpoint), config=config)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def make_predict(policy, pre, post, task: str | None = None):
    """A function from the list of raw observations so far to the policy's next chunk, (T, 2).

    ACT looks at the newest observation and returns `chunk_size` actions. Diffusion Policy
    looks at the last `n_obs_steps` observations and returns `n_action_steps` actions.
    A language-conditioned policy (SmolVLA in Tier 1) also needs the instruction: `task` is
    added to every observation under the key "task", as a batch of one, which is where
    lerobot-eval puts it and where the policy's preprocessor looks for it.
    """
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import OBS_STATE

    n_obs = getattr(policy.config, "n_obs_steps", 1)
    window = ObsHistory(n_obs)
    is_diffusion = policy.config.type == "diffusion"

    def observe(raw: dict) -> dict:
        obs = preprocess_observation(raw)
        if task is not None:
            obs["task"] = [task]
        return obs

    @torch.no_grad()
    def predict(history: list) -> np.ndarray:
        frames = [pre(observe(o)) for o in window.take(history)]
        if is_diffusion:
            batch = {OBS_STATE: torch.stack([f[OBS_STATE] for f in frames], dim=1)}
            # (batch, n_obs, channels, height, width), one entry per camera in `image_features`.
            for key in policy.config.image_features:
                batch[key] = torch.stack([f[key] for f in frames], dim=1)
            chunk = policy.predict_action_chunk(batch)
        else:
            chunk = policy.predict_action_chunk(frames[-1])
        return post(chunk)[0].detach().cpu().numpy()

    return predict
