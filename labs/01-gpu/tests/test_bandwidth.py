"""Step 4's checks as asserts: the byte count and the "never above 100%" rule."""

import importlib

import pytest
from tests.conftest import CODE

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def bw():
    return importlib.import_module(f"{CODE}.bandwidth")


@pytest.mark.parametrize("n", [1, 4096, 2**20, 2**28])
def test_rmsnorm_moves_at_least_2n_values_of_2_bytes(bw, n):
    """The brief: an RMSNorm over n bf16 values must read and write at least 2n x 2 bytes."""
    assert bw.min_bytes_rmsnorm(n) >= 2 * n * 2


def test_swiglu_reads_two_inputs_and_writes_one(bw):
    assert bw.min_bytes_swiglu(1000) == 3 * 1000 * 2


def test_copy_reads_and_writes_once(bw):
    assert bw.min_bytes_copy(1000) == 2 * 1000 * 2


def test_achieved_gbs_is_bytes_over_seconds(bw):
    assert bw.achieved_gbs(2_000_000_000, 0.01) == pytest.approx(200.0)


def test_percent_of_peak(bw):
    assert bw.percent_of_peak(100.0, peak_gbs=200.0) == pytest.approx(50.0)
    assert bw.percent_of_peak(200.0, peak_gbs=200.0) == pytest.approx(100.0)


def test_more_than_100_percent_is_an_error(bw):
    """The brief: above 100% of peak, the byte count or the timer is wrong."""
    with pytest.raises(ValueError, match="wrong"):
        bw.percent_of_peak(200.5, peak_gbs=200.0)


def test_the_m1_pro_peak_is_apples_published_number(bw):
    assert bw.M1_PRO_PEAK_GBS == 200.0
