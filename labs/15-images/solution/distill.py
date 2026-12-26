"""Few-step distillation: a student learns to land, in two Euler steps, where the
teacher lands in 32.

The teacher's 32-step sample from a noise x0 is a fixed target. The student starts as a
copy of the teacher, takes the same x0 and label, runs two Euler steps (at t = 0 and
t = 0.5) and is trained on the squared distance between where it lands and the target.
The gradient flows through both steps. The teacher's targets were made with guidance,
so the student learns the guided result and needs one network call per step, not two.
"""

from __future__ import annotations

import torch


def student_sample(model, x0: torch.Tensor, labels: torch.Tensor, steps: int = 2) -> torch.Tensor:
    """Euler steps from t = 0 to 1 with the student's velocity, keeping the gradient.

    The same updates as flow.euler_sample, but without torch.no_grad, so training can
    backpropagate through every step.
    """
    # BEGIN SOLUTION
    x, dt = x0, 1.0 / steps
    for i in range(steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        x = x + dt * model(x, t, labels)
    return x
    # END SOLUTION


def distill_loss(
    model, x0: torch.Tensor, labels: torch.Tensor, target: torch.Tensor, steps: int = 2
) -> torch.Tensor:
    """Mean squared error between the student's `steps`-step sample and the target."""
    # BEGIN SOLUTION
    return torch.nn.functional.mse_loss(student_sample(model, x0, labels, steps), target)
    # END SOLUTION
