"""The CarRacing world model: the VAE loss, the dynamics and the imagined rollout."""

import math

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu


def test_vae_loss_kl_floor_and_reconstruction_term(worldmodel):
    x = torch.rand(4, 3, 8, 8)
    mu, logvar = torch.zeros(4, 32), torch.zeros(4, 32)  # exactly the prior: KL is 0
    out = worldmodel.vae_loss(x, x, mu, logvar)
    assert out.recon.item() == pytest.approx(0.0, abs=1e-7)
    # A KL of 0 is below the free-bits floor, so each of 32 dimensions costs 0.5 nats.
    assert out.kl.item() == pytest.approx(0.5 * 32)
    bad = worldmodel.vae_loss(x, torch.zeros_like(x), mu, logvar)
    assert bad.recon.item() == pytest.approx(float((x**2).flatten(1).sum(1).mean()), rel=1e-5)
    assert bad.total.item() == pytest.approx(bad.recon.item() + bad.kl.item())


def test_vae_loss_kl_grows_with_a_shifted_mean(worldmodel):
    x = torch.rand(2, 3, 8, 8)
    mu = torch.full((2, 32), 2.0)  # KL per dimension = 0.5 * 2^2 = 2, above the floor
    out = worldmodel.vae_loss(x, x, mu, torch.zeros(2, 32))
    assert out.kl.item() == pytest.approx(2.0 * 32)


def test_dynamics_step_by_step_equals_all_at_once(worldmodel):
    torch.manual_seed(0)
    dyn = worldmodel.Dynamics().eval()
    z = torch.randn(3, 6, worldmodel.LATENT)
    a = torch.randint(5, (3, 6))
    whole, _ = dyn(z, a)
    h, parts = None, []
    for t in range(6):
        p, h = dyn(z[:, t : t + 1], a[:, t : t + 1], h)
        parts.append(p)
    assert torch.allclose(whole, torch.cat(parts, dim=1), atol=1e-5)


def test_imagine_uses_the_context_and_only_the_future_actions(worldmodel):
    torch.manual_seed(0)
    dyn = worldmodel.Dynamics().eval()
    zc = torch.randn(2, 5, worldmodel.LATENT)
    ac = torch.randint(5, (2, 5))
    af = torch.randint(5, (2, 3))
    with torch.no_grad():
        out = worldmodel.imagine(dyn, zc, ac, af)
        assert out.shape == (2, 4, worldmodel.LATENT)
        # The first imagined latent is the model's prediction after the last context step.
        first, _ = dyn(zc, ac)
        assert torch.allclose(out[:, 0], first[:, -1], atol=1e-5)
        # Changing a future action leaves everything before it alone and changes what follows.
        af2 = af.clone()
        af2[:, 1] = (af2[:, 1] + 1) % 5
        out2 = worldmodel.imagine(dyn, zc, ac, af2)
    assert torch.allclose(out[:, :2], out2[:, :2], atol=1e-6)
    assert not torch.allclose(out[:, 2:], out2[:, 2:], atol=1e-4)


def test_preprocess_drops_the_dashboard_and_shrinks(carracing):
    frames = np.zeros((2, 96, 96, 3), dtype=np.uint8)
    frames[:, 84:] = 255  # the dashboard
    out = carracing.preprocess(frames)
    assert out.shape == (2, 64, 64, 3) and out.dtype == np.uint8
    assert out.max() == 0  # none of the dashboard is left


def test_random_driver_prefers_gas_and_repeats_actions(carracing):
    rng = np.random.default_rng(0)
    actions, prev = [], None
    for _ in range(4000):
        prev = carracing.random_action(rng, prev)
        actions.append(prev)
    counts = np.bincount(actions, minlength=carracing.N_ACTIONS)
    assert counts.argmax() == 3  # gas
    repeats = np.mean([a == b for a, b in zip(actions, actions[1:], strict=False)])
    assert repeats > 0.5


def test_one_collected_episode_has_the_promised_shapes(carracing):
    data = carracing.collect(1, 6, seed=0)
    assert data["frames"].shape == (1, 7, 64, 64, 3)
    assert data["actions"].shape == (1, 6) and data["rewards"].shape == (1, 6)
    assert math.isfinite(float(data["rewards"].sum()))
