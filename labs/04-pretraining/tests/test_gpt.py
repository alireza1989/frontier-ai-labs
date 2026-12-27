"""The model: causal, the right size, and starting at the loss of a random guess (needs MLX)."""

import pytest

pytestmark = pytest.mark.cpu


def small(gpt):
    return gpt.GPT(gpt.GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32))


def test_changing_a_later_token_does_not_change_earlier_logits(gpt):
    import mlx.core as mx

    m = small(gpt)
    gpt.init_weights(m, 0)
    a = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
    b = mx.array([[1, 2, 3, 4, 5, 6, 9, 9]])
    la, lb = m(a), m(b)
    assert mx.allclose(la[:, :6].astype(mx.float32), lb[:, :6].astype(mx.float32), atol=1e-3).item()
    assert not mx.allclose(
        la[:, 6:].astype(mx.float32), lb[:, 6:].astype(mx.float32), atol=1e-3
    ).item()


def test_untrained_loss_is_about_log_of_the_vocabulary(gpt):
    import math

    import mlx.core as mx

    m = small(gpt)
    gpt.init_weights(m, 0)
    x = mx.random.randint(0, 64, (4, 16))
    y = mx.random.randint(0, 64, (4, 16))
    assert abs(gpt.loss_fn(m, x, y).item() - math.log(64)) < 0.3


def test_same_seed_same_weights(gpt):
    import mlx.core as mx

    a, b = small(gpt), small(gpt)
    gpt.init_weights(a, 5)
    gpt.init_weights(b, 5)
    assert mx.array_equal(a.wte.weight, b.wte.weight).item()


def test_the_twins_model_is_17_million_parameters(gpt):
    m = gpt.GPT(gpt.GPTConfig())
    assert 17.0e6 < m.n_params() < 17.2e6


def test_one_step_lowers_the_loss_on_a_fixed_batch(gpt):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    m = small(gpt)
    gpt.init_weights(m, 0)
    opt = optim.AdamW(1e-2)
    x = mx.random.randint(0, 64, (4, 16))
    y = mx.random.randint(0, 64, (4, 16))
    before = gpt.loss_fn(m, x, y).item()
    for _ in range(5):
        _, g = nn.value_and_grad(m, gpt.loss_fn)(m, x, y)
        opt.update(m, g)
        mx.eval(m.parameters())
    assert gpt.loss_fn(m, x, y).item() < before
