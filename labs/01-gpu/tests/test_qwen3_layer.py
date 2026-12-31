"""The layer step 6 measures, on a CPU at a tiny size: its KV cache and attention are right."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def layer_mod():
    from tests.conftest import load

    return load("qwen3_layer")


@pytest.fixture(scope="module")
def tiny(roofline):
    # Qwen3-8B's structure (4 query heads per K/V head, QK norm, SwiGLU) at a tiny size.
    return dataclasses.replace(
        roofline.load_shape(), hidden=64, heads=4, kv_heads=1, head_dim=16, intermediate=96
    )


def test_decoding_the_last_token_equals_prefilling_all_of_them(layer_mod, roofline, tiny):
    """Prefill 9 tokens, then decode the 10th from the cache: the output for that token must
    equal what a prefill of all 10 gives for it. This checks the cache writes, RoPE positions
    and the causal mask together."""
    layer = layer_mod.Qwen3Layer(tiny, "cpu", dtype=torch.float32, seed=0)
    full = roofline.Case("p", 2, 10, 0)
    inputs = layer_mod.case_inputs(layer, full)
    want = layer.forward(**inputs)

    x = inputs["x"]
    k_cache, v_cache = layer.empty_cache(2, 10)
    cos, sin = layer_mod.rope_tables(tiny, torch.arange(10), torch.float32)
    first = layer.forward(x[:, :9], k_cache, v_cache, 0, cos[:9], sin[:9])
    last = layer.forward(x[:, 9:], k_cache, v_cache, 9, cos[9:], sin[9:])
    torch.testing.assert_close(first, want[:, :9])
    torch.testing.assert_close(last, want[:, 9:], rtol=1e-5, atol=1e-5)


def test_attention_matches_a_per_head_loop(layer_mod):
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, 5, 8, generator=g)
    k = torch.randn(1, 2, 5, 8, generator=g)
    v = torch.randn(1, 2, 5, 8, generator=g)
    got = layer_mod.attention(q, k, v, causal=True)
    for h in range(4):
        s = q[0, h] @ k[0, h // 2].T / 8**0.5
        s = s.masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), float("-inf"))
        torch.testing.assert_close(got[0, h], torch.softmax(s, -1) @ v[0, h // 2])


def test_rms_norm_and_rope(layer_mod, tiny):
    x = torch.tensor([[3.0, 4.0]])
    w = torch.tensor([1.0, 2.0])
    rms = (12.5) ** 0.5
    torch.testing.assert_close(layer_mod.rms_norm(x, w, 0.0), torch.tensor([[3 / rms, 8 / rms]]))
    # Position 0 is no rotation at all.
    cos, sin = layer_mod.rope_tables(tiny, torch.tensor([0]), torch.float32)
    q = torch.randn(1, 1, 2, tiny.head_dim)
    torch.testing.assert_close(layer_mod.apply_rope(q, cos, sin), q)


def test_regions_cover_every_op_in_the_roofline(layer_mod, roofline, tiny):
    seen = []

    class Spy:
        def __init__(self, name):
            seen.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    layer = layer_mod.Qwen3Layer(tiny, "cpu", dtype=torch.float32)
    inputs = layer_mod.case_inputs(layer, roofline.Case("d", 2, 1, 3))
    real = torch.profiler.record_function
    layer_mod.TRACE.add("record")
    torch.profiler.record_function = Spy
    try:
        layer.forward(**inputs)
    finally:
        torch.profiler.record_function = real
        layer_mod.TRACE.discard("record")
    assert seen == ["layer", *roofline.OPS]


def test_prefill_from_a_later_position_is_refused(layer_mod, roofline, tiny):
    layer = layer_mod.Qwen3Layer(tiny, "cpu", dtype=torch.float32)
    inputs = layer_mod.case_inputs(layer, roofline.Case("x", 1, 2, 3))
    with pytest.raises(ValueError):
        layer.forward(**inputs)
