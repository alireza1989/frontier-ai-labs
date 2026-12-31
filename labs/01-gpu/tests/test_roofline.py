"""Step 5's checks as asserts: the roofline sheet for one Qwen3-8B layer on an H100."""

import hashlib

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def shape(roofline):
    return roofline.load_shape()


@pytest.fixture(scope="module")
def sheets(roofline, shape):
    return {c.name: roofline.sheet(shape, c, roofline.H100_SXM) for c in roofline.standard_cases()}


def test_config_is_qwen3_8b_at_the_pinned_commit(roofline, shape):
    # SHA-256 of config.json downloaded from the Hub at the pinned commit, 31 December 2026.
    digest = hashlib.sha256(roofline.CONFIG_PATH.read_bytes()).hexdigest()
    assert digest == "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"
    assert (shape.hidden, shape.heads, shape.kv_heads, shape.head_dim) == (4096, 32, 8, 128)
    assert (shape.intermediate, shape.layers, shape.eps) == (12288, 36, 1e-6)


def test_layer_weights(shape):
    # q, k, v, o: 4096 x (4096 + 1024 + 1024) + 4096 x 4096; MLP: 3 x 4096 x 12288
    assert shape.layer_params == 4096 * 6144 + 4096 * 4096 + 3 * 4096 * 12288 == 192_937_984


def test_h100_ridge_is_near_300(roofline):
    assert roofline.H100_SXM.ridge == pytest.approx(989 / 3.35, rel=1e-9)
    assert 290 < roofline.H100_SXM.ridge < 300


@pytest.mark.parametrize("batch", [1, 8, 64, 256])
def test_decode_matmul_intensity_is_roughly_the_batch_size(sheets, batch):
    """Each bf16 weight costs 2 bytes and gives 2 FLOPs per token, so FLOP/byte ~ batch.
    It is a little under, because the activations are read and written too."""
    intensity = sheets[f"decode batch {batch}"]["matmul_intensity"]
    assert 0.9 * batch <= intensity <= batch


def test_decode_is_memory_bound_and_256_sits_just_under_the_ridge(roofline, sheets):
    ridge = roofline.H100_SXM.ridge
    for batch in (1, 8, 64, 256):
        s = sheets[f"decode batch {batch}"]
        assert s["matmul_bound"] == "memory" and s["bound"] == "memory"
    assert 0.75 * ridge < sheets["decode batch 256"]["matmul_intensity"] < ridge


def test_prefill_2048_is_compute_bound(sheets):
    s = sheets["prefill 2048"]
    assert s["matmul_bound"] == "compute" and s["bound"] == "compute"
    assert s["matmul_intensity"] > 1000


def test_attention_at_decode_reads_the_whole_cache_at_about_4_flop_per_byte(
    roofline, shape, sheets
):
    """32 query heads share 8 K/V heads: 4 x 128 x 32 FLOPs per cached token against
    2 x 8 x 128 x 2 bytes of K and V, a ratio of 4, whatever the batch."""
    for batch in (1, 256):
        s = sheets[f"decode batch {batch}"]
        assert s["attention_intensity"] == pytest.approx(4.0, rel=0.01)
        assert s["kv_bytes_read"] == batch * 2048 * 2 * 1024 * 2


def test_causal_pairs(roofline):
    assert roofline.Case("p", 1, 4, 0).pairs == 4 + 3 + 2 + 1
    assert roofline.Case("d", 3, 1, 9).pairs == 3 * 10
    assert roofline.Case("d", 2, 1, 2047).context == 2048


def test_ops_are_in_layer_order_and_cover_everything(roofline, shape):
    costs = roofline.op_costs(shape, roofline.Case("d", 8, 1, 2047))
    assert tuple(c.name for c in costs) == roofline.OPS
    matmul_flops = sum(c.flops for c in costs if c.name in roofline.MATMULS)
    assert matmul_flops == 2 * 8 * shape.layer_params


def test_matmul_bytes_are_weights_plus_activations(roofline, shape):
    costs = {c.name: c for c in roofline.op_costs(shape, roofline.Case("d", 1, 1, 0))}
    qkv = costs["qkv_proj"]
    assert qkv.bytes == 2 * (4096 * 6144 + 4096 + 6144)
    assert qkv.flops == 2 * 4096 * 6144


def test_prediction_is_the_slower_limit(roofline):
    hw = roofline.H100_SXM
    memory_op = roofline.OpCost("m", flops=1e9, bytes=1e9)
    compute_op = roofline.OpCost("c", flops=1e15, bytes=1e9)
    assert roofline.predict_seconds(memory_op, hw) == pytest.approx(1e9 / 3.35e12)
    assert roofline.predict_seconds(compute_op, hw) == pytest.approx(1e15 / 989e12)


def test_layer_prediction_adds_up_its_ops(sheets):
    for s in sheets.values():
        assert s["predicted_us"] == pytest.approx(sum(r["predicted_us"] for r in s["ops"]))
        assert s["predicted_us"] >= s["single_roofline_us"]


def test_every_case_gets_a_sentence(roofline, sheets):
    for s in sheets.values():
        text = roofline.explain(s, roofline.H100_SXM)
        assert s["case"]["name"] in text and s["matmul_bound"] + "-bound" in text


def test_known_gpu_names(roofline):
    assert roofline.hardware_for("NVIDIA H100 80GB HBM3") is roofline.H100_SXM
    assert roofline.hardware_for("NVIDIA L4") is roofline.L4
    assert roofline.hardware_for("NVIDIA H100 PCIe") is None
    assert roofline.hardware_for("NVIDIA A100-SXM4-40GB") is None
