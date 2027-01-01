"""Tier 1's arithmetic and bookkeeping: model size, data order, FLOPs, traces and checks."""

import gzip
import json
import math

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu


# Model


def test_1b_model_has_llama_3_2_1b_parameter_count(llama, memory):
    with torch.device("meta"):
        m = llama.Llama(memory.LLAMA_1B, max_seq=16)
    n = sum(p.numel() for p in m.parameters())
    assert n == memory.param_count(memory.LLAMA_1B) == 1_235_814_400


def test_rope_keeps_vector_lengths(llama):
    cos, sin = llama.rope_tables(64, 16)
    x = torch.randn(2, 16, 4, 64)
    y = llama.apply_rope(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), rtol=1e-5)
    assert torch.allclose(x[:, 0], y[:, 0])  # position 0 is not rotated


def test_attention_is_causal(llama):
    torch.manual_seed(0)
    m = llama.Llama(llama.TINY, max_seq=16).eval()
    x = torch.randint(0, 1000, (1, 16))
    changed = x.clone()
    changed[0, 10] = (x[0, 10] + 1) % 1000
    a, b = m(x), m(changed)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5)


# Data


def test_batches_do_not_depend_on_rank_or_gpu_count(tokens):
    a = tokens.batch_starts(5, 10_000, 64, 8, seed=0)
    b = tokens.batch_starts(5, 10_000, 64, 8, seed=0)
    assert (a == b).all()
    assert not (a == tokens.batch_starts(6, 10_000, 64, 8, seed=0)).all()
    assert a.max() <= 10_000 - 64 - 1
    data = np.arange(10_000, dtype=np.uint16)
    x, y = tokens.windows(data, a[:2], 64)
    assert x.shape == y.shape == (2, 64)
    assert (y[:, :-1] == x[:, 1:]).all()


def test_tokenize_stories_adds_end_of_text_and_stops_at_max(tokens):
    def encode_batch(texts):
        return [[len(t)] * len(t) for t in texts]

    ids = tokens.tokenize_stories(["ab", "cde", "f"] * 10, encode_batch, 9, batch=2)
    assert ids.dtype == np.uint16 and len(ids) == 9
    assert ids.tolist() == [2, 2, tokens.END_OF_TEXT, 3, 3, 3, tokens.END_OF_TEXT, 1, 50_256]


def test_learning_rate_schedule(trainer):
    assert trainer.lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert trainer.lr_at(9, 100, 1.0, 10) == pytest.approx(1.0)
    assert trainer.lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert trainer.lr_at(100, 100, 1.0, 10) == pytest.approx(0.1)


# Skipping finished runs


def test_a_finished_run_with_the_same_settings_is_skipped(runs, trainer, tmp_path):
    args = runs.run_args(
        "x", tmp_path, model="tiny", steps=5, measure_from=2, no_compile=True, device="cpu"
    )
    assert "--no-compile" in args and "--steps" in args
    config = trainer.config_of(trainer.parse_args(args))
    assert runs.finished_record(tmp_path, config) is None
    (tmp_path / "record.json").write_text(json.dumps({"config": config, "name": "x"}))
    assert runs.finished_record(tmp_path, config)["name"] == "x"
    other = trainer.config_of(trainer.parse_args([*args, "--seed", "1"]))
    assert runs.finished_record(tmp_path, other) is None


# FLOPs and MFU (step 7)


def test_flops_per_token_for_llama_3_2_1b(flops, memory):
    m = memory.LLAMA_1B
    block = 2048 * 2048 * 2 + 2048 * 512 * 2 + 3 * 2048 * 8192
    expected = 6 * (16 * block + 128_256 * 2048) + 12 * 16 * 2048 * 2048
    assert flops.flops_per_token(m, 2048) == expected
    # The course's rule: about 6 x parameters, plus attention.
    six_n = 6 * memory.param_count(m)
    assert flops.flops_per_token(m, 2048) == pytest.approx(six_n + 12 * 16 * 2048 * 2048, rel=1e-4)


def test_checkpointing_adds_one_forward_of_the_blocks(flops, memory):
    m, seq = memory.LLAMA_1B, 2048
    extra = flops.hardware_flops_per_token(m, seq, True) - flops.flops_per_token(m, seq)
    assert extra == 2 * 16 * flops.block_matmul_params(m) + 4 * 16 * 2048 * seq
    assert flops.hardware_flops_per_token(m, seq, False) == flops.flops_per_token(m, seq)


def test_mfu_and_peaks(flops):
    assert flops.mfu(1000.0, 1e12, 1e15) == pytest.approx(1.0)
    assert flops.peak_for("NVIDIA H100 80GB HBM3").bf16 == 989e12
    assert flops.peak_for("NVIDIA H100 PCIe") is None
    assert flops.peak_for("NVIDIA L4").fp8 == 242.5e12
    assert flops.peak_for("NVIDIA A100-SXM4-40GB").fp8 is None
    assert flops.peak_for("Tesla T4") is None


def test_bytes_on_the_wire(flops, memory):
    m = memory.LLAMA_1B
    n_params = memory.param_count(m)
    ddp = flops.bytes_on_the_wire(m, "ddp", 2)
    assert ddp == {"all_reduce": 4 * n_params}  # 2 x (1/2) x 4 bytes
    fsdp = flops.bytes_on_the_wire(m, "fsdp", 2)
    assert fsdp["reduce_scatter"] == 0.5 * 4 * n_params
    root = 128_256 * 2048 + 2048
    blocks = n_params - root
    assert fsdp["all_gather"] == pytest.approx(0.5 * 2 * (2 * blocks + root))
    f8 = flops.bytes_on_the_wire(m, "fsdp", 2, float8=True)
    assert f8["all_gather"] < fsdp["all_gather"] and f8["reduce_scatter"] == fsdp["reduce_scatter"]
    assert flops.bytes_on_the_wire(m, "ddp", 1) == {"all_reduce": 0}


# Traces (step 6)


def kernel(name, stream, start, dur):
    return {
        "ph": "X",
        "cat": "kernel",
        "name": name,
        "ts": start,
        "dur": dur,
        "args": {"stream": stream},
    }


def test_overlap_summary_on_a_made_up_trace(traces, tmp_path):
    trace = {
        "traceEvents": [
            kernel("ampere_bf16_gemm", 7, 0, 100),
            kernel("ncclDevKernel_AllGather_RING_LL", 20, 50, 100),  # 50 hidden, 50 alone
            kernel("triton_red_fused", 7, 200, 100),
            kernel("ncclDevKernel_ReduceScatter_Sum_f32_RING_LL", 21, 220, 40),  # all hidden
            {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 999},
        ]
    }
    path = tmp_path / "rank0.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(trace, f)
    s = traces.overlap_summary(traces.load_trace(path))
    assert s["span_ms"] == pytest.approx(0.3)
    assert s["compute_busy_ms"] == pytest.approx(0.2)
    assert s["idle_ms"] == pytest.approx(0.05)  # 150 to 200: nothing runs
    assert s["communication_exposed_ms"] == pytest.approx(0.05)
    ag, rs = s["collectives"]["AllGather"], s["collectives"]["ReduceScatter"]
    assert (ag["hidden_ms"], ag["exposed_ms"]) == pytest.approx((0.05, 0.05))
    assert ag["streams"] == [20]
    assert rs["hidden_share"] == pytest.approx(1.0)
    assert s["compute_streams"] == [7]


def test_covered_and_collective_names(traces):
    union = traces.merge([(0, 10), (5, 20), (30, 40)])
    assert union == [(0, 20), (30, 40)]
    assert traces.covered(15, 35, union) == 10
    assert traces.covered(20, 30, union) == 0
    assert traces.covered(-5, 50, union) == 30
    assert traces.collective_of("ncclDevKernel_AllReduce_Sum_f32_RING_LL") == "AllReduce"
    assert traces.collective_of("void at::native::vectorized_elementwise_kernel") is None


def test_step6_check_wants_collectives_on_their_own_stream(step6):
    summary = {
        "compute_streams": [7],
        "collectives": {
            "AllGather": {"kernels": 3, "streams": [20], "hidden_ms": 1.0, "total_ms": 2.0},
            "ReduceScatter": {"kernels": 3, "streams": [7], "hidden_ms": 0.0, "total_ms": 2.0},
        },
    }
    checks = step6.checks_for("fsdp", {"rank0": summary})
    assert [c["passed"] for c in checks] == [True, False]


# The memory prediction (step 4)


def test_predicted_peak(step4, memory):
    m = memory.LLAMA_1B
    ddp = step4.predicted_peak_bytes(m, "ddp", "none", 2, 4, 2048)
    rep = step4.predicted_peak_bytes(m, "replicate", "none", 2, 4, 2048)
    fsdp = step4.predicted_peak_bytes(m, "fsdp", "none", 2, 4, 2048)
    fsdp_ac = step4.predicted_peak_bytes(m, "fsdp", "full", 2, 4, 2048)
    n = memory.param_count(m)
    assert ddp == rep
    assert ddp["static"] == 16 * n and fsdp["static"] == 8 * n
    assert ddp["activations"] == memory.activation_bytes(m, 2048, 4, recompute="selective")
    assert fsdp_ac["activations"] == pytest.approx(
        memory.activation_bytes(m, 2048, 4, recompute="full") + ddp["activations"] / 16
    )
    assert fsdp["logits"] == 4 * 2048 * 128_256 * step4.LOGIT_BYTES_PER_VALUE
    for p in (ddp, fsdp, fsdp_ac):
        assert p["total"] == p["static"] + p["activations"] + p["logits"]
        assert p["calculator"] == p["static"] + p["activations"]


def test_step4_checks(step4):
    def row(layout, ac, gb, tps):
        pred = {"total": gb * 1e9}
        return {
            "name": f"{layout}-{ac}",
            "layout": layout,
            "ac": ac,
            "peak_allocated_gb": gb,
            "tokens_per_s_per_gpu": tps,
            "predicted": pred,
        }

    rows = [
        row("ddp", "none", 40, 100),
        row("ddp", "full", 30, 80),
        row("replicate", "none", 38, 105),
        row("replicate", "full", 28, 85),
        row("fsdp", "none", 30, 100),
        row("fsdp", "full", 20, 80),
    ]
    assert all(c["passed"] for c in step4.check_rows(rows))
    rows[4]["peak_allocated_gb"] = 45
    failed = [c["check"] for c in step4.check_rows(rows) if not c["passed"]]
    assert "fsdp needs less memory per GPU than ddp (ac none)" in failed


# The Float8 curve check (step 5)


def test_smooth_is_a_trailing_mean(step5):
    assert step5.smooth([1, 2, 3, 4], window=2).tolist() == [1, 1.5, 2.5, 3.5]


def test_curves_track_or_drift(step5):
    steps = np.arange(300)
    ref = list(3 + 2 * np.exp(-steps / 50))
    seed = list(np.array(ref) + 0.01)
    close = list(np.array(ref) - 0.012)
    drift = list(np.array(ref) + np.where(steps > 30, 0.2, 0.0))
    assert step5.compare_curves(ref, close, seed, warmup=10)["tracks"]
    result = step5.compare_curves(ref, drift, seed, warmup=10)
    assert not result["tracks"] and result["max_gap"] == pytest.approx(0.2)
    assert math.isclose(result["seed_mean_gap"], 0.01, rel_tol=1e-6)
