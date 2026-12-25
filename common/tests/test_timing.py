import time

import pytest

from flab.timing import Timing, sync, time_fn


def test_time_fn_runs_warmup_then_timed_calls():
    calls = []
    timing = time_fn(lambda: calls.append(1), warmup=2, repeats=5)
    assert len(calls) == 7
    assert len(timing.times_s) == 5


def test_time_fn_measures_elapsed_time():
    timing = time_fn(lambda: time.sleep(0.01), warmup=0, repeats=3)
    assert timing.min_s >= 0.009
    assert timing.median_s < 0.5


def test_summary_statistics():
    timing = Timing((1.0, 2.0, 3.0, 10.0))
    assert timing.median_s == 2.5
    assert timing.mean_s == 4.0
    assert timing.min_s == 1.0
    assert timing.summary()["repeats"] == 4


def test_one_repeat_has_zero_stdev():
    assert Timing((0.5,)).stdev_s == 0.0


def test_time_fn_needs_at_least_one_repeat():
    with pytest.raises(ValueError):
        time_fn(lambda: None, repeats=0)


def test_sync_on_cpu_does_nothing():
    sync("cpu")


def test_sync_rejects_unknown_device():
    with pytest.raises(ValueError):
        sync("tpu")
