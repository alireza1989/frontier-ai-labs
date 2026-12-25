"""Step 2: the reward on hand-written answers, group advantages and the clipped loss."""

import pytest
import torch

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    "letters,answer,expected",
    [
        ("c a t", "t a c", 1.0),
        ("c a t", "  t a c\n", 1.0),
        ("c a t", "t c a", 1 / 3),
        ("c a t", "c a t", 1 / 3),  # only the middle letter is in place
        ("c a t", "t a c s", 3 / 4),
        ("c a t", "t a", 2 / 3),
        ("c a t", "tac", 0.0),  # no spaces: one wrong "letter"
        ("c a t", "", 0.0),
        ("b o o k s", "The answer is s k o o b", 0.0),
    ],
)
def test_reward_on_hand_written_answers(grpo, letters, answer, expected):
    assert grpo.reversal_reward(answer, letters) == pytest.approx(expected)


def test_advantages_are_reward_minus_mean_over_std(grpo):
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.25, 0.75])
    adv = grpo.group_advantages(rewards, 4)
    groups = rewards.view(2, 4)
    expected = (groups - groups.mean(1, keepdim=True)) / (groups.std(1, keepdim=True) + 1e-4)
    torch.testing.assert_close(adv, expected.view(-1))
    # By hand for the first group: mean 0.25, sample std 0.5.
    assert adv[0].item() == pytest.approx(0.75 / (0.5 + 1e-4))
    assert adv[1].item() == pytest.approx(-0.25 / (0.5 + 1e-4))


def test_advantages_match_trl_formula(grpo):
    """TRL 1.20 (GRPOTrainer, scale_rewards="group"): (r - mean) / (nanstd + 1e-4)."""
    from trl.trainer.utils import nanstd

    rewards = torch.rand(6 * 8, generator=torch.Generator().manual_seed(0))
    groups = rewards.view(-1, 8)
    mean = groups.mean(1).repeat_interleave(8)
    std = nanstd(groups, dim=1).repeat_interleave(8)
    torch.testing.assert_close(grpo.group_advantages(rewards, 8), (rewards - mean) / (std + 1e-4))


def test_equal_rewards_give_zero_advantage_and_zero_gradient(grpo):
    rewards = torch.tensor([0.5] * 8 + [1.0] * 8 + [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    adv = grpo.group_advantages(rewards, 8)
    assert torch.equal(adv[:16], torch.zeros(16))
    logps = torch.randn(24, 5, generator=torch.Generator().manual_seed(1), requires_grad=True)
    old = logps.detach() + 0.05 * torch.randn(24, 5, generator=torch.Generator().manual_seed(2))
    loss, _ = grpo.grpo_loss(logps, old, adv, torch.ones(24, 5))
    loss.backward()
    assert torch.equal(logps.grad[:16], torch.zeros(16, 5))  # the two equal-reward groups
    assert logps.grad[16:].abs().sum() > 0


def test_loss_on_policy_is_minus_mean_advantage(grpo):
    """With ratio 1 the clipped loss is -A for every token, so the loss is -mean(A)."""
    adv = torch.tensor([1.0, -2.0, 0.5])
    logps = torch.randn(3, 4)
    loss, stats = grpo.grpo_loss(logps, logps, adv, torch.ones(3, 4))
    assert loss.item() == pytest.approx(-adv.mean().item())
    assert stats["clip_fraction"] == 0


def test_clipping_stops_the_gradient_outside_the_range(grpo):
    # ratio 1.5 with A > 0 and ratio 0.5 with A < 0 are clipped; the other two are not.
    ratios = torch.tensor([[1.5], [0.5], [1.5], [0.5]])
    adv = torch.tensor([1.0, -1.0, -1.0, 1.0])
    old = torch.zeros(4, 1)
    logps = ratios.log().clone().requires_grad_(True)
    loss, stats = grpo.grpo_loss(logps, old, adv, torch.ones(4, 1), clip_eps=0.2)
    loss.backward()
    assert logps.grad[0].item() == 0 and logps.grad[1].item() == 0
    assert logps.grad[2].item() != 0 and logps.grad[3].item() != 0
    assert stats["clip_fraction"] == pytest.approx(0.5)
    # Clipped value: -min(1.5 * 1, 1.2 * 1) = -1.2 and -min(0.5 * -1, 0.8 * -1) = 0.8.
    expected = (-1.2 + 0.8 + 1.5 - 0.5) / 4
    assert loss.item() == pytest.approx(expected)


def test_padding_is_ignored_and_each_completion_is_averaged_over_its_own_tokens(grpo):
    adv = torch.tensor([1.0, 1.0])
    logps = torch.zeros(2, 4)
    mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]])
    loss, _ = grpo.grpo_loss(logps, logps, adv, mask)
    assert loss.item() == pytest.approx(-1.0)  # not weighted by length


@pytest.mark.parametrize("value", [1 / 3, 0.6, 0.2, 5 / 6])
def test_equal_rewards_give_exactly_zero_even_when_the_mean_rounds(grpo, value):
    """In float32 the mean of eight copies of these values isn't exactly the value.

    TRL's formula then gives advantages of up to about 6e-4 instead of 0.
    """
    from trl.trainer.utils import nanstd

    rewards = torch.tensor([value] * 8)
    trl_formula = (rewards - rewards.mean()) / (nanstd(rewards) + 1e-4)
    assert trl_formula.abs().max() > 0  # the rounding this test is about
    assert torch.equal(grpo.group_advantages(rewards, 8), torch.zeros(8))


def test_group_of_one_is_refused(grpo):
    with pytest.raises(ValueError):
        grpo.group_advantages(torch.tensor([1.0, 0.0]), 1)


def test_token_logps_keeps_the_last_tokens_and_matches_log_softmax(lm):
    """`keep` must score the same tokens as the full computation, with the same values."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = LlamaForCausalLM(config).eval()
    ids = torch.randint(0, 50, (3, 9))
    attention = torch.ones_like(ids)
    attention[0, :2] = 0  # left padding
    full = lm.token_logps(model, ids, attention)
    with torch.no_grad():
        pos = (attention.cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=ids, attention_mask=attention, position_ids=pos).logits
    expected = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    torch.testing.assert_close(full, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lm.token_logps(model, ids, attention, keep=4), full[:, -4:])
