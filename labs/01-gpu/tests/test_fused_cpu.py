"""Steps 7 to 9 on a CPU: the eager reference, the byte count, naive attention, and the two
Triton kernels in interpreter mode (TRITON_INTERPRET=1, set by conftest.py). Triton has no
macOS wheels, so its tests are skipped on a Mac and run on Linux (CI)."""

import importlib.util

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.cpu
needs_triton = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None,
    reason="Triton has no macOS wheels; these run on Linux",
)


@pytest.fixture(scope="module")
def addnorm():
    from tests.conftest import load

    return load("addnorm")


@pytest.fixture(scope="module")
def attention():
    from tests.conftest import load

    return load("attention")


def test_eager_reference_rounds_where_qwen3_rounds(addnorm):
    x, r, w = addnorm.make_inputs(3, 64, "cpu")
    out, res = addnorm.add_rmsnorm_eager(x, r, w)
    assert res.dtype == torch.bfloat16 and torch.equal(res, x + r)
    s = (x + r).float()
    want = (s / torch.sqrt(s.pow(2).mean(-1, keepdim=True) + addnorm.EPS)).to(torch.bfloat16) * w
    torch.testing.assert_close(out, want, rtol=0, atol=0)


def test_min_bytes_is_four_arrays_and_the_weight(addnorm):
    # The check from Tier 0, extended: read x and residual, write out and residual.
    assert addnorm.min_bytes(10, 4096) == 2 * (4 * 10 * 4096 + 4096)
    assert addnorm.min_bytes(1, 8) >= 2 * 2 * 8 * 2


def test_naive_attention_matches_sdpa_and_holds_t_squared_numbers(attention):
    q, k, v = attention.make_qkv(2, 37, "cpu", heads=4, kv_heads=2, dim=8, dtype=torch.float32)
    torch.testing.assert_close(attention.naive_attention(q, k, v), attention.sdpa(q, k, v))
    assert attention.naive_score_bytes(1, 32, 32768) == 32 * 32768**2 * 2  # 64 GiB
    assert attention.causal_flops(1, 1, 4, 2) == 4 * 2 * 10


def test_close_enough_allows_twice_the_bf16_error(attention):
    want = torch.zeros(4)
    baseline = torch.tensor([0.0, 0.01, 0.0, 0.0])
    assert attention.close_enough(torch.full((4,), 0.02), want, baseline)["ok"]
    assert not attention.close_enough(torch.full((4,), 0.03), want, baseline)["ok"]


def test_out_of_memory_is_recognised(attention):
    assert attention.is_out_of_memory(torch.OutOfMemoryError("CUDA out of memory."))
    assert not attention.is_out_of_memory(ValueError("bad shape"))


@needs_triton
@pytest.mark.parametrize("rows,hidden", [(3, 64), (2, 100)])
def test_triton_add_rmsnorm_matches_eager_in_interpreter_mode(addnorm, rows, hidden):
    from tests.conftest import load

    triton_mod = load("addnorm_triton")
    x, r, w = addnorm.make_inputs(rows, hidden, "cpu", seed=rows)
    want_out, want_res = addnorm.add_rmsnorm_eager(x, r, w)
    got_out, got_res = triton_mod.add_rmsnorm_triton(x, r, w)
    # Not bit for bit: Triton 3.9.0's interpreter rounds float32 to bf16 toward zero (its
    # cast_impl passes no rounding mode to _convert_float, which then truncates), while the
    # compiled kernel rounds to nearest even, as PyTorch does
    # (https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/runtime/interpreter.py).
    # Each of the three roundings can be one bf16 step off, so allow three here;
    # tests/test_tier1_gpu.py checks the compiled kernel with PyTorch's bf16 tolerance.
    gpu = load("gpu")
    assert gpu.max_ulp_error(got_res, want_res) <= 1
    assert gpu.max_ulp_error(got_out, want_out) <= 3


@needs_triton
@pytest.mark.parametrize("causal", [True, False])
def test_triton_flash_attention_matches_sdpa_in_interpreter_mode(attention, causal):
    from tests.conftest import load

    flash = load("flash_triton")
    # 40 tokens: not a multiple of the 16-row tiles; 4 query heads share 2 K/V heads.
    q, k, v = attention.make_qkv(1, 40, "cpu", heads=4, kv_heads=2, dim=16, dtype=torch.float32)
    out, lse = flash.flash_forward(q, k, v, causal, block_q=16, block_k=16)
    want = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=causal, enable_gqa=True
    )
    torch.testing.assert_close(out, want, rtol=1e-4, atol=1e-4)
    s = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 4.0
    if causal:
        s = s.masked_fill(torch.ones(40, 40, dtype=torch.bool).triu(1), float("-inf"))
    torch.testing.assert_close(lse, torch.logsumexp(s, -1), rtol=1e-4, atol=1e-4)


def test_flash_backward_matches_autograd(attention):
    """The PyTorch backward pass alone (it needs no Triton), from a float32 forward."""
    from tests.conftest import load

    if importlib.util.find_spec("triton") is None:
        pytest.skip("flash_triton imports Triton, which has no macOS wheels")
    flash = load("flash_triton")
    q, k, v = attention.make_qkv(1, 12, "cpu", heads=4, kv_heads=2, dim=8, dtype=torch.float32)
    for causal in (True, False):
        leaves = [t.clone().requires_grad_() for t in (q, k, v)]
        out = torch.nn.functional.scaled_dot_product_attention(
            *leaves, is_causal=causal, enable_gqa=True
        )
        grad = torch.randn_like(out)
        out.backward(grad)
        s = q @ k.repeat_interleave(2, 1).transpose(-1, -2) / 8**0.5
        if causal:
            s = s.masked_fill(torch.ones(12, 12, dtype=torch.bool).triu(1), float("-inf"))
        lse = torch.logsumexp(s, -1)
        dq, dk, dv = flash.flash_backward(q, k, v, out.detach(), lse, grad, causal)
        for got, leaf in zip((dq, dk, dv), leaves, strict=True):
            torch.testing.assert_close(got, leaf.grad, rtol=1e-4, atol=1e-5)
