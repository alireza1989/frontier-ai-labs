"""Step 2 checks: memory per session and sessions per 80 GB GPU."""

import pytest
from test_kv_calc import KIMI_LINEAR, QWEN3_8B

# Qwen3-8B's parameter count from the Hub's safetensors metadata at the pinned commit.
QWEN3_8B_PARAMS = 8_190_735_360
TOKENS_128K = 128 * 1024

pytestmark = pytest.mark.cpu


def test_qwen3_8b_needs_18_gib_per_128k_session(kv_calc, capacity):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    assert capacity.kv_bytes(spec, TOKENS_128K, cache_bytes=2) == 18 * 2**30
    assert capacity.kv_bytes(spec, TOKENS_128K, cache_bytes=1) == 9 * 2**30


def test_qwen3_8b_fits_three_sessions_and_twice_that_with_fp8(kv_calc, capacity):
    # The course: weights about 16 GB, so roughly three 128k sessions on 80 GB with a
    # BF16 cache, and about twice that with FP8.
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    bf16 = capacity.sessions_per_gpu(spec, QWEN3_8B_PARAMS, TOKENS_128K, cache_bytes=2)
    fp8 = capacity.sessions_per_gpu(spec, QWEN3_8B_PARAMS, TOKENS_128K, cache_bytes=1)
    assert bf16 == 3
    assert fp8 == 6


def test_no_sessions_when_the_weights_alone_do_not_fit(kv_calc, capacity):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    assert capacity.sessions_per_gpu(spec, 50 * 10**9, TOKENS_128K, weight_bytes=2) == 0


def test_hybrid_state_is_paid_once_per_session(kv_calc, capacity):
    spec = kv_calc.kv_spec(KIMI_LINEAR, "moonshotai/Kimi-Linear-48B-A3B-Instruct")
    assert capacity.kv_bytes(spec, 0) == spec.state_bytes()
    grow = capacity.kv_bytes(spec, 2000) - capacity.kv_bytes(spec, 1000)
    assert grow == 1000 * spec.bytes_per_token(2)
    # An FP8 cache shrinks the per-token part only.
    assert capacity.kv_bytes(spec, 1000, cache_bytes=1) == (
        1000 * spec.bytes_per_token(1) + spec.state_bytes()
    )
