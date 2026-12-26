"""Step 3's checks as asserts: the fused kernels match their references, and the timer is honest.

These need MLX on a Mac with Apple silicon, so they carry the `mac` marker, not `cpu`.
"""

import pytest

mx = pytest.importorskip("mlx.core", reason="MLX runs on Apple silicon Macs")

pytestmark = pytest.mark.mac

EPS = 1e-5


@pytest.fixture(scope="module")
def mk(request):
    import importlib

    from tests.conftest import CODE

    return importlib.import_module(f"{CODE}.metal_kernels")


@pytest.fixture(scope="module")
def bw():
    import importlib

    from tests.conftest import CODE

    return importlib.import_module(f"{CODE}.bandwidth")


def rmsnorm_inputs(rows, d, seed=0):
    mx.random.seed(seed)
    x = (mx.random.normal((rows, d)) * 3).astype(mx.bfloat16)
    w = mx.random.normal((d,)).astype(mx.bfloat16)
    return x, w


def rmsnorm_truth(x, w):
    x32 = x.astype(mx.float32)
    return x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + EPS) * w.astype(mx.float32)


def test_one_ulp_is_one_bfloat16_step(mk):
    one = mx.array([1.0], dtype=mx.float32)
    next_up = mx.array([1.0078125], dtype=mx.float32)  # 1 + 2^-7, the next bfloat16 after 1
    assert mk.max_ulp_error(next_up, one) == pytest.approx(1.0)
    assert mk.max_ulp_error(one, one) == 0.0


def test_ulp_edge_cases(mk):
    ref = mx.array([2.0, 0.75, 0.0, 1e-20, -4.0], dtype=mx.float32)
    steps = mx.array([2.0**-6, 2.0**-8, 2.0**-107, 2.0**-74, 2.0**-5], dtype=mx.float32)
    for i in range(5):
        one_step = ref[i : i + 1] + steps[i : i + 1] * (1.0 if i != 4 else -1.0)
        err = mk.max_ulp_error(one_step, ref[i : i + 1])
        assert 0.9 <= err <= 1.1, (i, err)
    assert mk.max_ulp_error(ref, ref) == 0.0


@pytest.mark.parametrize("rows,d", [(1, 1024), (7, 2048), (64, 4096), (33, 3584), (16, 8192)])
@pytest.mark.parametrize("vec", [1, 2, 4])
def test_fused_rmsnorm_matches_mlx_and_float32(mk, rows, d, vec):
    """The brief's check, before timing: within bf16 rounding of mx.fast.rms_norm."""
    x, w = rmsnorm_inputs(rows, d)
    mine = mk.rmsnorm(x, w, EPS, vec=vec)
    reference = mx.fast.rms_norm(x, w, EPS)
    truth = rmsnorm_truth(x, w)
    mx.eval(mine, reference, truth)
    assert mine.dtype == mx.bfloat16 and mine.shape == x.shape
    assert mk.max_ulp_error(mine, reference) <= 1.0
    assert mk.max_ulp_error(mine, truth) <= 2.0


def test_fused_rmsnorm_handles_large_values_and_zeros(mk):
    x, w = rmsnorm_inputs(4, 1024)
    x = mx.concatenate([x[:2] * 1000.0, mx.zeros((2, 1024), dtype=mx.bfloat16)])
    mine, reference = mk.rmsnorm(x, w, EPS), mx.fast.rms_norm(x, w, EPS)
    mx.eval(mine, reference)
    assert mk.max_ulp_error(mine, reference) <= 1.0
    assert not mx.any(mx.isnan(mine)).item()


def test_the_unfused_version_is_also_right(mk):
    """So that the comparison in step 3 is between two correct implementations."""
    x, w = rmsnorm_inputs(16, 4096)
    unfused, truth = mk.rmsnorm_unfused(x, w, EPS), rmsnorm_truth(x, w)
    mx.eval(unfused, truth)
    assert mk.max_ulp_error(unfused, truth) <= 2.0


@pytest.mark.parametrize("n", [4096, 100_000, 11008 * 17])
@pytest.mark.parametrize("vec", [1, 2, 4])
def test_fused_swiglu_matches_float32(mk, n, vec):
    mx.random.seed(1)
    gate = (mx.random.normal((n,)) * 3).astype(mx.bfloat16)
    up = mx.random.normal((n,)).astype(mx.bfloat16)
    g = gate.astype(mx.float32)
    truth = g / (1.0 + mx.exp(-g)) * up.astype(mx.float32)
    mine = mk.swiglu(gate, up, vec=vec)
    mx.eval(mine, truth)
    assert mk.max_ulp_error(mine, truth) <= 1.0


def test_plain_copy_copies(mk):
    x, _ = rmsnorm_inputs(8, 1024)
    out = mk.copy(x)
    mx.eval(out)
    assert mx.array_equal(out, x).item()


def test_forgetting_mx_eval_gives_an_impossible_bandwidth(mk, bw):
    """The brief: MLX is lazy. Stop the timer before mx.eval and you time only the queueing,
    which comes out as far more than the memory can deliver, and step 4's check refuses it."""
    from flab import time_fn

    x, w = rmsnorm_inputs(8192, 4096)
    mx.eval(x, w)
    n = x.size
    lazy = time_fn(lambda: mk.rmsnorm(x, w), warmup=3, repeats=10, device="mlx")
    honest = time_fn(lambda: mx.eval(mk.rmsnorm(x, w)), warmup=3, repeats=10, device="mlx")
    moved = bw.min_bytes_rmsnorm(n)
    assert bw.percent_of_peak(bw.achieved_gbs(moved, honest.median_s)) <= 100.0
    with pytest.raises(ValueError, match="wrong"):
        bw.percent_of_peak(bw.achieved_gbs(moved, lazy.median_s))
