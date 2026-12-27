import pytest
import torch

pytestmark = pytest.mark.cpu


def test_causal_logits_do_not_depend_on_later_tokens(tiny_model, tiny_config):
    x = torch.randint(2, 100, (2, 16))
    y = x.clone()
    y[:, 10] = (y[:, 10] + 1) % 100
    a, b = tiny_model(x, causal=True), tiny_model(y, causal=True)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_bidirectional_logits_do_depend_on_later_tokens(tiny_model):
    x = torch.randint(2, 100, (2, 16))
    y = x.clone()
    y[:, 10] = (y[:, 10] + 1) % 100
    a, b = tiny_model(x, causal=False), tiny_model(y, causal=False)
    assert not torch.allclose(a[:, :10], b[:, :10], atol=1e-5)


def test_cached_decoding_matches_a_full_forward_pass(tiny_model):
    x = torch.randint(2, 100, (3, 12))
    full = tiny_model(x, causal=True)
    caches = [{} for _ in tiny_model.blocks]
    steps = [tiny_model(x[:, :5], causal=True, caches=caches, start=0)]
    for i in range(5, 12):
        steps.append(tiny_model(x[:, i : i + 1], causal=True, caches=caches, start=i))
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-4)


def test_one_step_lowers_the_loss_for_both_kinds(train, tiny_config, model_module):
    x = torch.randint(2, 200, (8, 32))
    for kind in ("ar", "mdlm"):
        torch.manual_seed(0)
        model = model_module.Transformer(tiny_config)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        gen = torch.Generator().manual_seed(0)
        before = train.loss_for(kind, model, x, torch.Generator().manual_seed(5)).item()
        for _ in range(10):
            loss = train.loss_for(kind, model, x, gen)
            opt.zero_grad()
            loss.backward()
            opt.step()
        after = train.loss_for(kind, model, x, torch.Generator().manual_seed(5)).item()
        assert after < before


def test_untrained_loss_is_about_log_of_the_vocabulary(train, tiny_model, tiny_config):
    import math

    x = torch.randint(2, 200, (16, 32))
    assert abs(train.loss_for("ar", tiny_model, x).item() - math.log(tiny_config.vocab)) < 0.3


def test_ar_sample_keeps_the_prompt_and_has_the_right_length(sampling, tiny_model):
    prompt = torch.randint(2, 100, (4, 6))
    out = sampling.ar_sample(tiny_model, prompt, 20, torch.Generator().manual_seed(0))
    assert out.shape == (4, 20) and (out[:, :6] == prompt).all()
    assert (out < 8192).all()


def test_ar_sample_is_the_same_with_the_same_seed(sampling, tiny_model):
    prompt = torch.randint(2, 100, (2, 3))
    a = sampling.ar_sample(tiny_model, prompt, 12, torch.Generator().manual_seed(4))
    b = sampling.ar_sample(tiny_model, prompt, 12, torch.Generator().manual_seed(4))
    assert (a == b).all()


def test_diffusion_sample_fills_every_mask_and_keeps_the_rest(sampling, tiny_model, data):
    x = torch.randint(2, 100, (3, 24))
    x[:, 0] = data.BOS
    start = x.clone()
    start[:, 8:16] = data.MASK
    for steps in (1, 4, 16):
        out = sampling.diffusion_sample(tiny_model, start, steps, torch.Generator().manual_seed(0))
        assert not (out == data.MASK).any()
        assert (out[:, :8] == x[:, :8]).all() and (out[:, 16:] == x[:, 16:]).all()


def test_the_same_weights_serve_both_twins(model_module, tiny_config):
    a, b = model_module.Transformer(tiny_config), model_module.Transformer(tiny_config)
    assert a.parameter_count() == b.parameter_count()


def test_default_twin_is_about_23_million_parameters(model_module):
    n = model_module.Transformer(model_module.Config()).parameter_count()
    assert 22.5e6 < n < 24e6
