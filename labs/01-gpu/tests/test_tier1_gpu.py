"""Tier 1's checks on a real NVIDIA GPU, run with ./run.sh tier1-test (or as the first part of
./run.sh tier1) in the tier1 environment, before any timing.

- Step 7: torch.compile, Triton and Helion agree with eager PyTorch within bf16 tolerance.
- Steps 8 and 9: SDPA, flash-attn-4 and my Triton FlashAttention-2 agree with float32 math.
- Step 6: the layer runs on the GPU, and an Nsight Systems trace of it can be read back.
"""

import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
]


def load(name):
    from tests.conftest import load

    return load(name)


@pytest.mark.parametrize("rows,hidden", [(1, 4096), (333, 4096), (64, 3584), (5, 1000)])
@pytest.mark.parametrize("version", ["torch.compile", "Triton", "Helion"])
def test_fused_add_rmsnorm_agrees_with_eager(version, rows, hidden):
    addnorm = load("addnorm")
    if version == "Triton":
        fn = load("addnorm_triton").add_rmsnorm_triton
    elif version == "Helion":
        fn = load("addnorm_helion").add_rmsnorm_helion
    else:
        torch._dynamo.reset()
        fn = addnorm.compiled()
    x, r, w = addnorm.make_inputs(rows, hidden, "cuda", seed=rows)
    want_out, want_res = addnorm.add_rmsnorm_eager(x, r, w)
    got_out, got_res = fn(x, r, w)
    torch.testing.assert_close(got_res, want_res)
    torch.testing.assert_close(got_out, want_out)


@pytest.mark.parametrize("version", ["sdpa", "sdpa_flash", "flash_attn4", "triton"])
def test_attention_versions_agree_with_float32(version):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    attention = load("attention")
    fn = (
        load("flash_triton").flash_attention if version == "triton" else getattr(attention, version)
    )
    q, k, v = attention.make_qkv(1, 777, "cuda", seed=3)
    with sdpa_kernel(SDPBackend.MATH):
        want = attention.sdpa(q.float(), k.float(), v.float())
    verdict = attention.close_enough(fn(q, k, v), want, attention.naive_attention(q, k, v))
    assert verdict["ok"], verdict


def test_layer_runs_on_the_gpu_and_decoding_matches_prefill():
    roofline, layer_mod = load("roofline"), load("qwen3_layer")
    shape = roofline.load_shape()
    layer = layer_mod.Qwen3Layer(shape, "cuda")
    inputs = layer_mod.case_inputs(layer, roofline.Case("p", 1, 64, 0))
    with torch.inference_mode():
        want = layer.forward(**inputs)
        k_cache, v_cache = layer.empty_cache(1, 64)
        cos, sin = inputs["cos"], inputs["sin"]
        layer.forward(inputs["x"][:, :63], k_cache, v_cache, 0, cos[:63], sin[:63])
        last = layer.forward(inputs["x"][:, 63:], k_cache, v_cache, 63, cos[63:], sin[63:])
    # bf16: the two paths run different kernels, so allow a few bf16 steps
    torch.testing.assert_close(last, want[:, 63:], rtol=3e-2, atol=3e-2)


def test_nsys_trace_of_the_layer_can_be_read(tmp_path):
    profiling, roofline = load("profiling"), load("roofline")
    nsys = profiling.find_nsys()
    if nsys is None:
        pytest.skip("nsys is not installed (./run.sh install-nsys)")
    code = os.environ.get("FLAB_CODE") or "solution"
    command = [
        sys.executable,
        "-m",
        f"{code}.nsys_target",
        "--cases",
        "tiny:2:1:127",
        "--calls",
        "2",
        "--warmup",
        "1",
    ]
    try:
        sqlite = profiling.nsys_profile(nsys, tmp_path / "t", command)
    except subprocess.CalledProcessError as e:
        pytest.fail(f"nsys failed: {e}")
    ranges, kernels = profiling.read_nsys(sqlite)
    got = profiling.attribute(ranges, kernels, roofline.OPS)["tiny"]
    assert got["layer_calls"] == 2
    assert {"qkv_proj", "attention", "down_proj"} <= set(got["ops"])
    assert got["unlabelled_us_per_call"] < 0.5 * got["kernel_us_per_call"]
