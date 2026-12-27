"""The roofline: sizes of the two models, and which side of it each kind of step is on."""

import pytest

pytestmark = pytest.mark.cpu


def decode(roofline, batch, ctx=1000):
    return roofline.StepWork(decode=[ctx] * batch)


def test_qwen3_8b_kv_bytes_per_token(roofline):
    # 36 layers x 2 (K and V) x 8 KV heads x 128 dims x 2 bytes, from the model's config.json.
    assert roofline.QWEN3_8B.kv_bytes_per_token == 147_456


def test_qwen3_8b_parameter_count(roofline):
    assert roofline.QWEN3_8B.total_params == pytest.approx(8.19e9, rel=0.005)


def test_4bit_model_matches_the_size_of_its_file(roofline):
    # model.safetensors of mlx-community/Qwen3-1.7B-4bit is 968,080,210 bytes.
    assert roofline.QWEN3_1_7B_4BIT.weight_bytes_total == pytest.approx(968_080_210, rel=0.01)


def test_kv_pool_fits_next_to_the_weights(roofline):
    tokens = roofline.kv_capacity_tokens(roofline.QWEN3_8B, roofline.H100)
    assert 300_000 < tokens < 400_000
    bytes_used = tokens * roofline.QWEN3_8B.kv_bytes_per_token
    assert bytes_used + roofline.QWEN3_8B.weight_bytes_total < roofline.H100.memory_bytes


def test_decode_at_batch_one_is_memory_bound_and_reads_the_weights(roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    t = roofline.step_time(m, hw, decode(roofline, 1))
    weights = (m.body_params + m.head_params) * m.weight_bytes
    assert t == pytest.approx(weights / (hw.bandwidth * hw.mbu) + hw.overhead_s, rel=0.05)


def test_a_big_prefill_is_compute_bound(roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    work = roofline.StepWork(prefill=[(4096, 0, True)])
    compute = roofline.step_flops(m, work) / (hw.peak_flops * hw.mfu)
    memory = roofline.step_bytes(m, work) / (hw.bandwidth * hw.mbu)
    assert compute > 3 * memory


def test_weights_are_read_once_however_big_the_batch(roofline):
    m = roofline.QWEN3_8B
    one = roofline.step_bytes(m, decode(roofline, 1, ctx=0))
    many = roofline.step_bytes(m, decode(roofline, 64, ctx=0))
    # The extra bytes are embedding rows, not another copy of the weights.
    assert many - one < 0.001 * one


def test_kv_reads_grow_with_context(roofline):
    m = roofline.QWEN3_8B
    short = roofline.step_bytes(m, decode(roofline, 8, ctx=100))
    long = roofline.step_bytes(m, decode(roofline, 8, ctx=10_000))
    assert long - short == pytest.approx(8 * 9_900 * m.kv_bytes_per_token)


def test_flops_of_a_prefill_chunk_count_the_context_before_it(roofline):
    m = roofline.QWEN3_8B
    cold = roofline.step_flops(m, roofline.StepWork(prefill=[(512, 0, False)]))
    warm = roofline.step_flops(m, roofline.StepWork(prefill=[(512, 8000, False)]))
    assert warm > cold
    assert warm - cold == pytest.approx(4 * m.layers * m.heads * m.head_dim * 512 * 8000)


def test_an_empty_step_takes_no_time(roofline):
    assert roofline.step_time(roofline.QWEN3_8B, roofline.H100, roofline.StepWork()) == 0.0
