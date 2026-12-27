import math

import pytest
import torch

pytestmark = pytest.mark.cpu
MASK = 1


def test_forward_mask_never_hides_position_zero_and_keeps_the_rest(diffusion):
    x = torch.randint(2, 100, (6, 40))
    x[:, 0] = 0
    xt, hidden = diffusion.forward_mask(x, torch.full((6,), 1.0), torch.Generator().manual_seed(0))
    assert (xt[:, 0] == 0).all() and not hidden[:, 0].any()
    assert hidden[:, 1:].all() and (xt[:, 1:] == MASK).all()
    xt, hidden = diffusion.forward_mask(x, torch.full((6,), 0.5), torch.Generator().manual_seed(1))
    assert (xt[~hidden] == x[~hidden]).all() and (xt[hidden] == MASK).all()


def test_forward_mask_hides_about_t_of_the_tokens(diffusion):
    x = torch.randint(2, 100, (200, 100))
    for t in (0.1, 0.3, 0.8):
        _, hidden = diffusion.forward_mask(
            x, torch.full((200,), t), torch.Generator().manual_seed(2)
        )
        assert abs(hidden[:, 1:].float().mean().item() - t) < 0.02


def test_each_sequence_gets_its_own_time(diffusion):
    x = torch.randint(2, 100, (2, 5000))
    _, hidden = diffusion.forward_mask(
        x, torch.tensor([0.2, 0.9]), torch.Generator().manual_seed(3)
    )
    low, high = hidden[0, 1:].float().mean().item(), hidden[1, 1:].float().mean().item()
    assert abs(low - 0.2) < 0.03 and abs(high - 0.9) < 0.03


def test_loss_with_uniform_logits_is_log_vocab_over_t(diffusion):
    v, b, n = 50, 3, 10
    x = torch.randint(2, v, (b, n))
    hidden = torch.ones(b, n, dtype=torch.bool)
    hidden[:, 0] = False
    for t in (0.25, 1.0):
        loss = diffusion.diffusion_loss(torch.zeros(b, n, v), x, hidden, torch.full((b,), t))
        assert loss.item() == pytest.approx(math.log(v) / t, rel=1e-5)


def test_loss_ignores_positions_that_are_not_hidden(diffusion):
    v = 20
    x = torch.randint(2, v, (2, 8))
    hidden = torch.zeros(2, 8, dtype=torch.bool)
    hidden[:, 3] = True
    logits = torch.zeros(2, 8, v)
    base = diffusion.diffusion_loss(logits, x, hidden, torch.full((2,), 0.5)).item()
    logits[:, 5] = 100.0 * torch.nn.functional.one_hot(
        (x[:, 5] + 1) % v, v
    )  # wrong, but not hidden
    assert diffusion.diffusion_loss(logits, x, hidden, torch.full((2,), 0.5)).item() == base


def test_loss_weights_by_one_over_t(diffusion):
    x = torch.randint(2, 20, (2, 6))
    hidden = torch.ones(2, 6, dtype=torch.bool)
    hidden[:, 0] = False
    logits = torch.randn(2, 6, 20)
    a = diffusion.diffusion_loss(logits, x, hidden, torch.full((2,), 0.5))
    b = diffusion.diffusion_loss(logits, x, hidden, torch.full((2,), 0.25))
    assert b.item() == pytest.approx(2 * a.item(), rel=1e-5)


def test_mask_logits_blocks_mask_and_reserved_ids(diffusion, data):
    out = diffusion.mask_logits(torch.zeros(2, 3, data.VOCAB))
    assert torch.isinf(out[..., MASK]).all() and torch.isinf(out[..., data.BPE_VOCAB :]).all()
    assert torch.isfinite(out[..., 2 : data.BPE_VOCAB]).all()


def test_unmask_step_reveals_hidden_tokens_only(diffusion):
    xt = torch.tensor([[0, MASK, 7, MASK]])
    proposal = torch.tensor([[9, 5, 9, 6]])
    everything = diffusion.unmask_step(xt, proposal, 1.0, 0.5, torch.zeros(1, 4))
    assert everything.tolist() == [[0, 5, 7, 6]]  # a revealed token keeps its value
    nothing = diffusion.unmask_step(xt, proposal, 1.0, 0.5, torch.full((1, 4), 0.99))
    assert nothing.tolist() == xt.tolist()


def test_the_last_step_reveals_everything(diffusion):
    xt = torch.full((1, 50), MASK)
    out = diffusion.unmask_step(xt, torch.full((1, 50), 9), 0.1, 0.0, torch.rand(1, 50) * 0.999)
    assert (out == 9).all()


def test_reveal_share_is_t_minus_s_over_t(diffusion):
    xt = torch.full((1, 20000), MASK)
    out = diffusion.unmask_step(xt, torch.full((1, 20000), 9), 0.8, 0.2, torch.rand(1, 20000))
    assert abs((out == 9).float().mean().item() - 0.75) < 0.02


def test_sample_times_are_in_range_and_evenly_spread(diffusion):
    t = diffusion.sample_times(64, torch.Generator().manual_seed(0))
    assert (t > 0).all() and (t <= 1).all()
    assert abs(t.mean().item() - 0.5) < 0.02


def test_ar_loss_scores_the_next_token(diffusion):
    v = 10
    x = torch.randint(2, v, (2, 6))
    logits = torch.zeros(2, 6, v)
    for i in range(5):  # position i is sure that token i + 1 comes next
        logits[:, i] = 50.0 * torch.nn.functional.one_hot(x[:, i + 1], v)
    assert diffusion.ar_loss(logits, x).item() < 1e-4
    assert diffusion.ar_loss(torch.zeros(2, 6, v), x).item() == pytest.approx(math.log(v), rel=1e-5)


def test_reserved_ids_can_be_kept_for_step_4(diffusion, data):
    out = diffusion.mask_logits(torch.zeros(1, 2, data.VOCAB), keep_reserved=True)
    assert torch.isinf(out[..., MASK]).all() and torch.isfinite(out[..., data.BPE_VOCAB :]).all()
