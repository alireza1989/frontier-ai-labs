"""Rectified flow: the training loss, the Euler sampler and classifier-free guidance.

Time runs from t = 0 (pure noise) to t = 1 (data). A training example takes a noise
sample x0 and a data sample x1 and mixes them on the straight line between them,

    x_t = (1 - t) * x0 + t * x1,

and the network learns the velocity along that line, x1 - x0. To sample, start from
noise at t = 0 and follow the predicted velocity to t = 1 in a fixed number of Euler
steps. With many steps the path can bend; with one step it can't, which is what steps 1
and 4 are about.
"""

from __future__ import annotations

from collections.abc import Callable

import torch


def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """The point at time t on the line from noise x0 to data x1.

    x0 and x1 have the same shape, with examples along the first axis; t has one value
    per example.
    """
    # BEGIN SOLUTION
    t = t.view(-1, *([1] * (x0.dim() - 1)))
    return (1 - t) * x0 + t * x1
    # END SOLUTION


def flow_loss(model: Callable, x1: torch.Tensor, *cond: torch.Tensor) -> torch.Tensor:
    """Rectified-flow training loss for one batch of data x1.

    Draw fresh noise x0 like x1 and one time t per example, uniform in [0, 1). Call
    model(x_t, t, *cond) and return the mean squared error between its output and the
    true velocity x1 - x0.
    """
    # BEGIN SOLUTION
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    v = model(interpolate(x0, x1, t), t, *cond)
    return torch.nn.functional.mse_loss(v, x1 - x0)
    # END SOLUTION


@torch.no_grad()
def euler_sample(
    velocity: Callable, x0: torch.Tensor, steps: int, path: list | None = None
) -> torch.Tensor:
    """Follow velocity(x, t) from x0 at t = 0 to t = 1 in `steps` equal Euler steps.

    velocity takes the current points and a tensor with one time per example. If `path`
    is a list, append the points after every step to it (step 1 plots them).
    """
    # BEGIN SOLUTION
    x, dt = x0, 1.0 / steps
    for i in range(steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        x = x + dt * velocity(x, t)
        if path is not None:
            path.append(x)
    return x
    # END SOLUTION


def drop_labels(labels: torch.Tensor, p: float, null_label: int) -> torch.Tensor:
    """Replace each label by `null_label` with probability p, independently.

    Training with some labels dropped teaches the same network an unconditional model,
    which classifier-free guidance needs.
    """
    # BEGIN SOLUTION
    drop = torch.rand(labels.shape, device=labels.device) < p
    return torch.where(drop, torch.full_like(labels, null_label), labels)
    # END SOLUTION


def guided_velocity(
    model: Callable,
    x: torch.Tensor,
    t: torch.Tensor,
    labels: torch.Tensor,
    guidance: float,
    null_label: int,
) -> torch.Tensor:
    """Classifier-free guidance: uncond + guidance * (cond - uncond).

    cond is the model's velocity with the real labels, uncond with every label replaced
    by null_label. Guidance 1 gives cond alone (no guidance), so skip the second pass
    then. Otherwise run both halves as one batch of twice the size.
    """
    # BEGIN SOLUTION
    if guidance == 1:
        return model(x, t, labels)
    both = model(
        torch.cat([x, x]),
        torch.cat([t, t]),
        torch.cat([labels, torch.full_like(labels, null_label)]),
    )
    cond, uncond = both.chunk(2)
    return uncond + guidance * (cond - uncond)
    # END SOLUTION
