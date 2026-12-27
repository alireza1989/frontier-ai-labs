"""PPO pieces, checked against small cases worked out by hand."""

import math

import pytest
import torch

pytestmark = pytest.mark.cpu


def test_gae_matches_a_hand_calculation(ppo):
    # One copy, two steps, gamma 0.5 and lambda 0.5, no episode end.
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[0.5], [1.0]])
    dones = torch.zeros(2, 1)
    last = torch.tensor([4.0])
    adv, ret = ppo.gae(rewards, values, dones, last, gamma=0.5, lam=0.5)
    delta1 = 2.0 + 0.5 * 4.0 - 1.0  # 3.0
    delta0 = 1.0 + 0.5 * 1.0 - 0.5  # 1.0
    assert adv[1].item() == pytest.approx(delta1)
    assert adv[0].item() == pytest.approx(delta0 + 0.5 * 0.5 * delta1)
    assert torch.allclose(ret, adv + values)


def test_gae_does_not_look_across_an_episode_end(ppo):
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.tensor([[0.0], [0.0], [0.0]])
    dones = torch.tensor([[0.0], [1.0], [0.0]])  # the episode ends with step 1
    adv, _ = ppo.gae(rewards, values, dones, torch.tensor([100.0]), gamma=1.0, lam=1.0)
    assert adv[1].item() == pytest.approx(1.0)  # no bootstrap from step 2's value
    assert adv[0].item() == pytest.approx(2.0)  # but it still sees step 1's reward
    assert adv[2].item() == pytest.approx(101.0)  # step 2 bootstraps from last_value


def test_ppo_loss_is_zero_for_the_policy_term_when_advantages_are_equal(ppo):
    logits = torch.zeros(8, 3)
    value = torch.zeros(8)
    action = torch.zeros(8, dtype=torch.long)
    old_logp = torch.log(torch.full((8,), 1 / 3))
    _, parts = ppo.ppo_loss(logits, value, action, old_logp, torch.ones(8), torch.zeros(8))
    assert parts["policy"] == pytest.approx(0.0, abs=1e-6)
    assert parts["entropy"] == pytest.approx(math.log(3), abs=1e-6)


def test_ppo_loss_clips_a_ratio_that_moved_too_far(ppo):
    # The new policy likes action 0 far more than the old one did. With a positive
    # advantage the clipped term stops the gain at ratio 1 + clip.
    logits = torch.tensor([[5.0, 0.0]] * 4)
    action = torch.zeros(4, dtype=torch.long)
    old_logp = torch.log(torch.full((4,), 0.5))
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])  # normalised inside the loss
    _, parts = ppo.ppo_loss(logits, torch.zeros(4), action, old_logp, adv, torch.zeros(4), clip=0.2)
    ratio = float(torch.softmax(logits[0], 0)[0] / 0.5)
    a = (adv - adv.mean()) / (adv.std() + 1e-8)
    expected = -torch.min(ratio * a, torch.clamp(torch.tensor(ratio), 0.8, 1.2) * a).mean().item()
    assert parts["policy"] == pytest.approx(expected, rel=1e-4)


def test_ppo_loss_value_term_is_half_the_squared_error(ppo):
    _, parts = ppo.ppo_loss(
        torch.zeros(2, 2),
        torch.tensor([1.0, 3.0]),
        torch.zeros(2, dtype=torch.long),
        torch.log(torch.full((2,), 0.5)),
        torch.zeros(2),
        torch.tensor([0.0, 0.0]),
    )
    assert parts["value"] == pytest.approx(0.5 * (1 + 9) / 2)
