"""Distillation: the student's two steps, its loss and the gradient through both."""

import pytest
import torch

pytestmark = pytest.mark.cpu


class ScaledPointMass(torch.nn.Module):
    """w times the exact velocity towards the point c; exact when w = 1."""

    def __init__(self, c, w=1.0):
        super().__init__()
        self.c = c
        self.w = torch.nn.Parameter(torch.tensor(w, dtype=torch.float64))

    def forward(self, x, t, labels):
        return self.w * (self.c - x) / (1 - t.view(-1, *([1] * (x.dim() - 1))))


def test_student_sample_takes_euler_steps_and_keeps_the_gradient(distill):
    c = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    model = ScaledPointMass(c)
    out = distill.student_sample(model, torch.randn(4, 2, dtype=torch.float64), None, 2)
    assert torch.allclose(out, c.expand(4, 2))
    assert out.requires_grad


def test_distill_loss_is_zero_on_target_and_its_gradient_runs_through_both_steps(distill):
    c = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    x0 = torch.randn(8, 2, dtype=torch.float64)
    assert distill.distill_loss(ScaledPointMass(c), x0, None, c.expand(8, 2)).item() < 1e-20

    # With w != 1 the student misses, and the error of the first step feeds the second.
    # Check the gradient through both against a finite difference.
    target = torch.zeros(8, 2, dtype=torch.float64)
    model = ScaledPointMass(c, 0.7)
    loss = distill.distill_loss(model, x0, None, target)
    loss.backward()
    eps = 1e-6
    up = distill.distill_loss(ScaledPointMass(c, 0.7 + eps), x0, None, target)
    down = distill.distill_loss(ScaledPointMass(c, 0.7 - eps), x0, None, target)
    assert model.w.grad.item() == pytest.approx(((up - down) / (2 * eps)).item(), rel=1e-6)


def test_distill_loss_is_the_mean_squared_error_of_two_euler_steps(distill):
    """Two steps of 0.5 with velocity w (c - x) / (1 - t), worked out by hand."""
    c = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
    x0 = torch.randn(8, 2, dtype=torch.float64)
    target = torch.randn(8, 2, dtype=torch.float64)
    w = 0.7
    x_half = x0 + 0.5 * w * (c - x0)  # t = 0, dt = 0.5
    x_one = x_half + 0.5 * w * (c - x_half) / 0.5  # t = 0.5, dt = 0.5
    loss = distill.distill_loss(ScaledPointMass(c, w), x0, None, target)
    assert loss.item() == pytest.approx(((x_one - target) ** 2).mean().item(), rel=1e-12)
