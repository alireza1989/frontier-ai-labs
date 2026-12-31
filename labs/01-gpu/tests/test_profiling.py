"""Step 6's bookkeeping, without a GPU: reading kernel times per op from torch.profiler events
and from an Nsight Systems sqlite export, and flagging misses of more than 2x."""

import sqlite3
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu


def test_profiler_times_are_per_call(profiling):
    cpu, cuda = SimpleNamespace(name="CPU"), SimpleNamespace(name="CUDA")
    events = [
        SimpleNamespace(name="qkv_proj", device_time_total=10.0, device_type=cpu),
        SimpleNamespace(name="qkv_proj", device_time_total=12.0, device_type=cpu),
        # the GPU-side copy of the same range (its span on the GPU) must not count
        SimpleNamespace(name="qkv_proj", device_time_total=15.0, device_type=cuda),
        SimpleNamespace(name="aten::mm", device_time_total=11.0, device_type=cpu),
        SimpleNamespace(name="layer", device_time_total=40.0, device_type=cpu),
        SimpleNamespace(name="layer", device_time_total=44.0, device_type=cpu),
    ]
    got = profiling.profiler_op_times(events, ["qkv_proj", "layer", "rope"], calls=2)
    assert got == {"qkv_proj": 11.0, "layer": 42.0}


def make_report(path):
    """A tiny nsys export: two calls of a layer with two ops, in one case range.

    Times are nanoseconds. Thread 7 is the Python thread; thread 9 launches a kernel that
    belongs to no range and must be ignored.
    """
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT, eventType INT,
                                  globalTid INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INT, end INT, globalTid INT,
                                                  correlationId INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, correlationId INT,
                                                 shortName INT);
        INSERT INTO StringIds VALUES (1, 'gemm_kernel'), (2, 'elementwise_kernel'),
                                     (3, 'case:decode batch 1'), (4, 'other_kernel');
    """)
    nvtx = [
        (0, 1000, None, 3, 59, 7),  # the case range, its name in StringIds
        (10, 400, "layer", None, 59, 7),
        (20, 200, "qkv_proj", None, 59, 7),
        (210, 390, "rope", None, 59, 7),
        (500, 900, "layer", None, 59, 7),
        (510, 700, "qkv_proj", None, 59, 7),
        (710, 890, "rope", None, 59, 7),
        (0, 0, "a mark", None, 34, 7),  # not a push/pop range
    ]
    con.executemany("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?, ?)", nvtx)
    # launches (CPU) and the kernels they started (GPU, later, by correlation id)
    launches = [
        (30, 35, 7, 1),
        (220, 225, 7, 2),
        (230, 235, 7, 3),
        (520, 525, 7, 4),
        (720, 725, 7, 5),
        (450, 455, 7, 6),
        (30, 35, 9, 7),
    ]
    kernels = [
        (2000, 2100, 1, 1),
        (2100, 2110, 2, 2),
        (2110, 2116, 3, 2),
        (3000, 3104, 4, 1),
        (3104, 3112, 5, 2),
        (3200, 3203, 6, 4),
        (2000, 2050, 7, 4),
    ]
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", launches)
    con.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", kernels)
    con.commit()
    con.close()


def test_nsys_kernels_go_to_the_innermost_range_of_their_launch(profiling, tmp_path):
    db = tmp_path / "report.sqlite"
    make_report(db)
    ranges, kernels = profiling.read_nsys(db)
    assert len(kernels) == 7
    got = profiling.attribute(ranges, kernels, ["qkv_proj", "rope"])
    case = got["decode batch 1"]
    assert case["layer_calls"] == 2
    # per call: gemm 100 and 104 ns; rope 10+6 and 8 ns; one unlabelled 3 ns kernel
    assert case["ops"]["qkv_proj"]["us_per_call"] == pytest.approx(0.102)
    assert case["ops"]["rope"]["us_per_call"] == pytest.approx(0.012)
    assert case["ops"]["rope"]["kernels_per_call"] == 1.5
    assert case["ops"]["qkv_proj"]["top_kernels"] == ["gemm_kernel"]
    assert case["unlabelled_us_per_call"] == pytest.approx(0.0015)
    assert case["kernel_us_per_call"] == pytest.approx((100 + 10 + 6 + 104 + 8 + 3) / 2 / 1e3)
    assert case["kernels_per_call"] == 3


def test_a_report_without_kernels_reads_as_empty(profiling, tmp_path):
    db = tmp_path / "empty.sqlite"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE NVTX_EVENTS (start INT, end INT, text TEXT, textId INT, eventType INT,
                                  globalTid INT);
    """)
    con.close()
    assert profiling.read_nsys(db) == ([], [])


def test_misses_of_more_than_2x_either_way(profiling):
    assert profiling.compare(10.0, 25.0) == {"ratio": 2.5, "miss_over_2x": True}
    assert profiling.compare(10.0, 4.0) == {"ratio": 0.4, "miss_over_2x": True}
    assert profiling.compare(10.0, 19.0)["miss_over_2x"] is False
    assert profiling.compare(10.0, None) == {"ratio": None, "miss_over_2x": None}


def test_find_nsys_honours_the_environment(profiling, monkeypatch):
    monkeypatch.setenv("FLAB_NSYS", "/somewhere/nsys")
    assert profiling.find_nsys() == "/somewhere/nsys"
