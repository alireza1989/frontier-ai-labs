"""Rectified flow: the line between noise and data, the loss, Euler steps and guidance."""

import pytest
import torch

pytestmark = pytest.mark.cpu


def point_mass_velocity(c):
    """The exact velocity when all the data is one point c: from x at time t, the rest
    of the straight line to c, covered in the time left."""
    return lambda x, t, *_: (c - x) / (1 - t.view(-1, *([1] * (x.dim() - 1))))


def test_interpolate_runs_from_noise_to_data(flow):
    x0, x1 = torch.randn(3, 2), torch.randn(3, 2)
    t = torch.tensor([0.0, 1.0, 0.25])
    out = flow.interpolate(x0, x1, t)
    assert torch.allclose(out[0], x0[0])
    assert torch.allclose(out[1], x1[1])
    assert torch.allclose(out[2], 0.75 * x0[2] + 0.25 * x1[2])


def test_interpolate_broadcasts_t_over_image_dimensions(flow):
    x0, x1 = torch.zeros(2, 1, 4, 4), torch.ones(2, 1, 4, 4)
    out = flow.interpolate(x0, x1, torch.tensor([0.5, 0.75]))
    assert torch.allclose(out[0], torch.full((1, 4, 4), 0.5))
    assert torch.allclose(out[1], torch.full((1, 4, 4), 0.75))


def test_flow_loss_is_zero_for_the_exact_velocity(flow):
    c = torch.tensor([[2.0, -1.0]], dtype=torch.float64)
    x1 = c.repeat(64, 1)
    loss = flow.flow_loss(point_mass_velocity(c), x1)
    assert loss.item() < 1e-8


def test_flow_loss_targets_the_velocity_of_its_own_noise(flow):
    """Whatever order the noise and times are drawn in: the model sees x_t on the line
    from some noise x0 to x1, at one t per example in [0, 1), and the loss of a model
    that outputs zero is the mean of (x1 - x0)^2 for that same x0."""
    seen = {}

    def model(xt, t):
        seen["xt"], seen["t"] = xt, t
        return torch.zeros_like(xt)

    x1 = torch.randn(4096, 2, dtype=torch.float64) + 3.0
    loss = flow.flow_loss(model, x1)
    t = seen["t"]
    assert t.shape == (4096,) and t.min() >= 0 and t.max() < 1
    x0 = (seen["xt"] - t[:, None] * x1) / (1 - t[:, None])
    assert torch.allclose(loss, ((x1 - x0) ** 2).mean())
    assert abs(x0.mean()) < 0.1 and abs(x0.std() - 1) < 0.1  # standard normal noise


def test_euler_with_the_exact_velocity_lands_on_the_point(flow):
    c = torch.tensor([[2.0, -1.0]])
    x0 = torch.randn(5, 2)
    for steps in (1, 2, 7):
        path = []
        out = flow.euler_sample(point_mass_velocity(c), x0, steps, path)
        assert torch.allclose(out, c.expand(5, 2), atol=1e-5)
        assert len(path) == steps


def test_euler_evaluates_velocity_at_the_start_of_each_step(flow):
    """With velocity t, n Euler steps add dt * (0 + dt + ... + (n-1) dt) = (n-1) / (2n)."""
    x0 = torch.zeros(1, 1)
    out = flow.euler_sample(lambda x, t: t[:, None].expand_as(x), x0, 4)
    assert out.item() == pytest.approx(3 / 8)


def test_drop_labels(flow):
    labels = torch.randint(0, 10, (100_000,))
    assert torch.equal(flow.drop_labels(labels, 0.0, 10), labels)
    assert (flow.drop_labels(labels, 1.0, 10) == 10).all()
    dropped = flow.drop_labels(labels, 0.1, 10)
    kept = dropped != 10
    assert abs((~kept).float().mean().item() - 0.1) < 0.005
    assert torch.equal(dropped[kept], labels[kept])


class TwoValueModel:
    """Velocity 3 with a real label and 1 with the null label; counts its calls."""

    def __init__(self, null):
        self.null, self.calls = null, []

    def __call__(self, x, t, labels):
        self.calls.append(len(x))
        value = torch.where(labels == self.null, 1.0, 3.0)
        return value.view(-1, 1, 1, 1).expand_as(x).clone()


@pytest.mark.parametrize("guidance", [0.0, 1.0, 2.0, 4.0])
def test_guided_velocity_is_uncond_plus_guidance_times_the_difference(flow, guidance):
    model = TwoValueModel(null=10)
    x, t, labels = torch.zeros(6, 1, 2, 2), torch.rand(6), torch.arange(6)
    out = flow.guided_velocity(model, x, t, labels, guidance, null_label=10)
    assert torch.allclose(out, torch.full_like(x, 1 + guidance * (3 - 1)))


def test_guidance_1_calls_the_model_once(flow):
    model = TwoValueModel(null=10)
    x, t, labels = torch.zeros(6, 1, 2, 2), torch.rand(6), torch.arange(6)
    flow.guided_velocity(model, x, t, labels, 1.0, null_label=10)
    assert model.calls == [6]
