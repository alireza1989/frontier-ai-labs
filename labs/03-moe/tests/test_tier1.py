"""Tier 1's parts that need no GPU: the models' shapes and the roofline, the arithmetic and
checks of steps 4 to 6, reading profiler traces, llama-bench's output, and all of step 7's
routing hooks and probes on a tiny random OLMoE."""

import gzip
import json

import numpy as np
import pytest

pytestmark = pytest.mark.cpu


# Step 4: shapes, the roofline and the sweep's arithmetic


def test_shapes_give_the_parameter_counts_on_the_hub(serving):
    # The Hub's safetensors counts for the bfloat16 repos at the commits read on 31 December
    # 2026 (the FP8 repos have the same weights plus their scales).
    assert serving.QWEN3_30B_A3B.total_params() == 30_532_122_624
    assert serving.QWEN3_4B.total_params() == 4_022_468_096
    assert serving.QWEN3_32B.total_params() == 32_762_123_264


def test_each_model_has_the_role_the_brief_gives_it(serving):
    moe = serving.MODELS["moe"].shape
    active = moe.layers * (moe.attn_params + moe.top_k * moe.expert_params)
    active += 2 * moe.embedding_params  # input embedding and output head: 3.34B, the "A3B"
    assert 3.3e9 < active < 3.4e9
    dense_active = serving.MODELS["dense-active"].shape.total_params()
    dense_total = serving.MODELS["dense-total"].shape.total_params()
    assert abs(dense_active - active) / active < 0.25
    assert abs(dense_total - moe.total_params()) / moe.total_params() < 0.1


def test_experts_hit_go_from_top_k_at_batch_1_towards_all(serving):
    assert serving.expected_experts_hit(1, 128, 8) == pytest.approx(8)
    hits = [serving.expected_experts_hit(b, 128, 8) for b in (1, 2, 8, 64, 256)]
    assert hits == sorted(hits) and hits[-1] < 128 and hits[-1] > 127.9


def test_experts_hit_matches_a_simulation(serving):
    rng = np.random.default_rng(0)
    batch, experts, k = 16, 64, 8
    trials = [
        len({e for _ in range(batch) for e in rng.choice(experts, k, replace=False)})
        for _ in range(4000)
    ]
    assert np.mean(trials) == pytest.approx(
        serving.expected_experts_hit(batch, experts, k), rel=0.01
    )


def test_decode_step_cancels_prefill(serving):
    prefill, step = 0.25, 0.01
    t_short, t_long = prefill + 32 * step, prefill + 160 * step
    assert serving.decode_step_seconds(t_short, t_long, 32, 160) == pytest.approx(step)


def test_cost_per_million(serving):
    # 1,000 tokens/s for an hour is 3.6M tokens; at $6.59 an hour that is $1.83 per million.
    assert serving.cost_per_million(1000, 6.59) == pytest.approx(6.59 / 3.6)


def test_moe_reads_about_its_active_weights_at_batch_1_and_nearly_all_at_256(serving):
    moe = serving.QWEN3_30B_A3B
    one = moe.decode_bytes(1, context=0)
    full = moe.decode_bytes(256, context=0)
    # Batch 1: attention 0.91 GB + 8 experts per layer 1.81 GB (FP8) + router and head (bf16).
    assert 3.0e9 < one < 3.5e9
    assert full > 29e9  # almost every one of the 29B expert weights
    dense = serving.QWEN3_32B.decode_bytes(1, context=0)
    assert dense > 9 * one


def test_roofline_says_memory_bound_at_batch_1(serving):
    gpu = serving.gpu_specs("NVIDIA H100 80GB HBM3")
    assert gpu is not None and gpu.fp8_flops == 1979e12
    r = serving.roofline_seconds(serving.QWEN3_32B, gpu, 1, 200)
    assert r["bound"] == "memory" and r["seconds"] == pytest.approx(r["bytes"] / 3.35e12)
    big = serving.roofline_seconds(serving.QWEN3_4B, gpu, 4096, 0)
    assert big["bound"] == "compute"
    assert serving.gpu_specs("Some other GPU") is None


def test_crossovers_find_where_the_cheaper_model_changes(serving):
    batches = [1, 2, 4, 8]
    moe, dense = [1.0, 1.0, 1.0, 1.0], [2.0, 1.5, 0.8, 0.5]
    flips = serving.crossovers(batches, moe, dense, "moe", "dense")
    assert flips == [{"between": [2, 4], "cheaper_from": "dense"}]
    assert serving.crossovers(batches, moe, [3.0] * 4) == []


def rows(speeds):
    return [
        {"model": m, "batch": b, "tokens_per_s": s}
        for m, by_batch in speeds.items()
        for b, s in by_batch.items()
    ]


def test_step4_check_passes_when_the_gap_narrows(serving):
    c = serving.step4_checks(
        rows({"moe": {1: 200, 16: 1200, 256: 6000}, "dense-total": {1: 40, 16: 600, 256: 4000}})
    )
    assert c["moe_faster_than_dense_total_at_batch_1"] and c["gap_narrows"]
    assert c["narrowest_at_batch"] == 256


def test_step4_check_fails_when_the_moe_is_slower(serving):
    c = serving.step4_checks(rows({"moe": {1: 30, 16: 300}, "dense-total": {1: 40, 16: 200}}))
    assert not c["moe_faster_than_dense_total_at_batch_1"] and not c["gap_narrows"]


def test_prompts_are_ordinary_tokens_and_differ_by_seed(serving):
    a, b = serving.random_prompts(4, seed=1), serving.random_prompts(4, seed=2)
    assert a == serving.random_prompts(4, seed=1) and a != b
    lo, hi = serving.TOKEN_RANGE
    assert all(len(p) == serving.PROMPT_LEN and lo <= min(p) and max(p) < hi for p in a)
    assert hi <= 151_643  # Qwen3's special tokens start here


def test_kv_fits(serving):
    per_seq = serving.PROMPT_LEN + serving.OUT_LONG
    assert serving.kv_fits(256 * per_seq, 256) is True
    assert serving.kv_fits(256 * per_seq - 1, 256) is False
    assert serving.kv_fits(None, 256) is None


def fake_nvcc(folder):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "nvcc"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)


def test_find_nvcc_looks_where_flashinfer_looks(serving, tmp_path):
    """FlashInfer's run-time GEMM compiler tries TRTLLM_DG_NVCC_COMPILER, then
    CUDA_HOME/bin/nvcc, then PATH, and never /usr/local/cuda by itself."""
    toolkit = fake_nvcc(tmp_path / "cuda" / "bin")
    on_path = fake_nvcc(tmp_path / "elsewhere")
    empty = str(tmp_path / "empty")
    assert serving.find_nvcc({"PATH": empty}) is None  # the first run's situation
    assert serving.find_nvcc({"CUDA_HOME": str(tmp_path / "cuda"), "PATH": empty}) == toolkit
    assert serving.find_nvcc({"PATH": str(tmp_path / "elsewhere")}) == on_path
    assert serving.find_nvcc({"TRTLLM_DG_NVCC_COMPILER": on_path, "CUDA_HOME": "/x"}) == on_path
    # CUDA_HOME wins over PATH, even when it holds no nvcc
    assert serving.find_nvcc({"CUDA_HOME": empty, "PATH": str(tmp_path / "elsewhere")}) is None


def test_require_nvcc_stops_before_loading_a_model(serving, monkeypatch, tmp_path):
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("TRTLLM_DG_NVCC_COMPILER", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="CUDA_HOME"):
        serving.require_nvcc()


# Step 5: reading traces and splitting a step


VLLM_KERNELS = {
    # names from vLLM 0.36.0's source (see profiling.py)
    "fused_moe_kernel": "experts",
    "void vllm::act_and_mul_kernel<c10::BFloat16, &vllm::silu_kernel>(...)": "experts",
    "void vllm::moe::topkGatingSoftmax<8, 128, 4, 16, 32, int, float>(...)": "routing",
    "void vllm::moe::moe_align_block_size_kernel<int>(...)": "routing",
    "void vllm::moe::count_and_sort_expert_tokens_kernel<int>(...)": "routing",
    "void vllm::moe::moe_sum_vec_kernel<c10::BFloat16, 8>(...)": "routing",
    "void flash::FlashAttnFwdSm90<...>": "attention",
    "BatchDecodeWithPagedKVCacheKernel": "attention",
    "kernel_unified_attention_2d": "attention",
    "void vllm::reshape_and_cache_flash_kernel<...>": "attention",
    "void vllm::rotary_embedding_kernel<c10::BFloat16, true>(...)": "attention",
    "nvjet_tst_128x64_64x8_2x1_v_bz_coopA_TNN": "other",
    "void vllm::fused_add_rms_norm_kernel<...>": "other",
    "_per_token_group_quant_fp8": "other",
    "Memcpy HtoD (Pinned -> Device)": "other",
    # torch.compile's fused kernels, named after the ops they hold (seen on the H100 run)
    "triton_red_fused_dynamic_flashinfer_deepgemm_blockscale_gemm_fused_add_rms_norm_1": "other",
    "triton_red_fused_fused_add_rms_norm_moe_forward_0": "other",
    "triton_red_fused__to_copy_dynamic_flashinfer_deepgemm_blockscale_gemm_embedding_rms_norm_0": (
        "other"
    ),
    "triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_2": "attention",
    "void flash::prepare_varlen_num_blocks_kernel<1, false>(int, int)": "attention",
    "void cutlass::device_kernel<flash::FlashAttnFwdCombine<...>>": "attention",
}


@pytest.mark.parametrize("name,category", VLLM_KERNELS.items())
def test_classify_vllm_kernels(profiling, name, category):
    assert profiling.classify(name) == category


def write_trace(path, kernels):
    """A Chrome trace like torch.profiler's, with (name, ts, dur) kernels and some CPU noise."""
    events = [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 999}]
    events += [{"ph": "X", "cat": "kernel", "name": n, "ts": t, "dur": d} for n, t, d in kernels]
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": events}, f)


def test_trace_summary_counts_kernels_busy_and_span(profiling, tmp_path):
    path = tmp_path / "b1-short_rank0.1.pt.trace.json.gz"
    # two overlapping kernels (10-30 and 20-40), a gap, then one more (50-60)
    write_trace(
        path, [("fused_moe_kernel", 10, 20), ("flash_fwd", 20, 20), ("fused_moe_kernel", 50, 10)]
    )
    s = profiling.summarize_trace(path)
    assert s["kernels"]["fused_moe_kernel"] == {"us": 30, "calls": 2}
    assert s["busy_us"] == 40 and s["span_us"] == 50
    assert profiling.find_trace(tmp_path, "b1-short") == path
    assert profiling.find_trace(tmp_path, "b2-short") is None


def step_traces(steps):
    """A trace summary of `steps` identical decode steps of 100 us (60 experts, 25 attention,
    5 routing, 5 other) with 5 us idle each, plus 1,000 us of one-off work at the start."""
    return {
        "kernels": {
            "fused_moe_kernel": {"us": 60.0 * steps, "calls": 2 * steps},
            "flash_fwd": {"us": 25.0 * steps, "calls": steps},
            "topkGatingSoftmax": {"us": 5.0 * steps, "calls": steps},
            "nvjet_gemm": {"us": 5.0 * steps + 1000, "calls": steps + 1},
        },
        "busy_us": 95.0 * steps + 1000,
        "span_us": 100.0 * steps + 1000,
    }


def test_per_step_cancels_one_off_work(profiling):
    step = profiling.per_step(step_traces(8), step_traces(40), 32)
    assert step["kernels"]["nvjet_gemm"]["us"] == pytest.approx(5.0)
    assert step["kernels"]["fused_moe_kernel"]["calls"] == pytest.approx(2.0)
    assert step["busy_us"] == pytest.approx(95.0) and step["span_us"] == pytest.approx(100.0)


def test_breakdown_check_passes_when_parts_add_up_and_names_idle_time(profiling):
    step = profiling.per_step(step_traces(8), step_traces(40), 32)
    b = profiling.breakdown(step, measured_us=100.0)
    assert b["parts_us"] == pytest.approx(
        {"attention": 25, "experts": 60, "routing": 5, "other": 5}
    )
    assert b["kernels_us"] == pytest.approx(95.0) and b["idle_us"] == pytest.approx(5.0)
    assert b["kernels_match_step"] and b["kernels_plus_idle_match_step"]
    # A step measured at 150 us leaves a third unexplained: a missing category.
    worse = profiling.breakdown(step, measured_us=150.0)
    assert not worse["kernels_match_step"] and not worse["kernels_plus_idle_match_step"]


def test_top_kernels_are_sorted_and_labelled(profiling):
    top = profiling.top_kernels(step_traces(1)["kernels"], n=2)
    assert [t["name"] for t in top] == ["nvjet_gemm", "fused_moe_kernel"]
    assert top[1]["category"] == "experts"


# Step 6: llama.cpp


def bench_output(gen_speeds, prompt_speed=900.0):
    tests = []
    for n, ts in gen_speeds.items():
        common = {"n_cpu_moe": n, "model_filename": "/somewhere/model.gguf", "build_commit": "x"}
        tests.append(common | {"n_prompt": 512, "n_gen": 0, "avg_ts": prompt_speed})
        tests.append(common | {"n_prompt": 0, "n_gen": 128, "avg_ts": ts, "stddev_ts": 0.5})
    return json.dumps(tests)


def test_parse_bench_drops_paths_and_splits_the_tests(offload):
    rows = offload.parse_bench(bench_output({0: 150.0, 48: 20.0}))
    assert all("model_filename" not in r for r in rows)
    assert offload.speeds(rows, "generate") == {0: 150.0, 48: 20.0}
    assert offload.speeds(rows, "prompt") == {0: 900.0, 48: 900.0}


def test_offload_check(offload):
    assert offload.falls_as_n_rises({0: 150, 8: 120, 16: 100, 48: 20})
    assert offload.falls_as_n_rises({0: 150, 8: 153, 16: 100, 48: 20})  # within 5%
    assert not offload.falls_as_n_rises({0: 150, 8: 170, 16: 100, 48: 20})
    assert not offload.falls_as_n_rises({0: 150, 48: 150})


def test_bench_command_keeps_all_layers_on_the_gpu_but_the_first_n_experts(offload):
    cmd = offload.bench_command("llama-bench", "model.gguf", (0, 24, 48))
    assert cmd[cmd.index("-ngl") + 1] == "99"
    assert cmd[cmd.index("-ncmoe") + 1] == "0,24,48"
    assert cmd[cmd.index("-o") + 1] == "json"
    assert max(offload.N_CPU_MOE) == offload.LAYERS  # the largest N is every layer (--cpu-moe)


def test_build_is_pinned_and_uses_cuda(offload):
    cfg = offload.configure_command("90")
    assert "-DGGML_CUDA=ON" in cfg and "-DCMAKE_CUDA_ARCHITECTURES=90" in cfg
    assert offload.LLAMA_TAG in str(offload.LLAMA_DIR) and len(offload.LLAMA_COMMIT) == 40


# Step 7: routing hooks and probes


@pytest.fixture(scope="module")
def tiny(probe):
    return probe.tiny_olmoe(seed=0)


def test_hooks_record_the_experts_each_layer_runs_and_its_router_input(probe, tiny):
    import torch

    cfg = tiny.config
    windows = np.random.default_rng(0).integers(0, cfg.vocab_size, size=(3, 16))
    # What the experts really receive, from a hook on each layer's experts module, and
    # what each router really sees, recomputed from the post-attention norm's output.
    used, normed = [], []
    handles = [
        layer.mlp.experts.register_forward_hook(lambda m, a, o: used.append(a[1].clone()))
        for layer in tiny.model.layers
    ] + [
        layer.post_attention_layernorm.register_forward_hook(
            lambda m, a, o: normed.append(o.reshape(-1, o.shape[-1]).clone())
        )
        for layer in tiny.model.layers
    ]
    try:
        rec = probe.record(tiny, windows, batch=2)
    finally:
        for h in handles:
            h.remove()
    layers, k = cfg.num_hidden_layers, cfg.num_experts_per_tok
    assert rec["experts"].shape == (windows.size, layers, k)
    assert rec["hidden"].shape == (windows.size, layers, cfg.hidden_size)
    # Two forward passes (batches of 2 and 1 windows), layers in order within each.
    first = torch.cat([used[0], used[layers]])
    assert np.array_equal(rec["experts"][:, 0], first.numpy())
    assert np.allclose(rec["hidden"][:, 1], torch.cat([normed[1], normed[layers + 1]]).numpy())
    assert probe.ids_check(rec["experts"], cfg.num_experts)
    # The hooks are gone afterwards, and they didn't change the model's output.
    assert all(not layer.mlp.gate._forward_hooks for layer in tiny.model.layers)


def test_hooks_leave_the_output_unchanged(probe, tiny):
    import torch

    ids = torch.as_tensor(np.random.default_rng(1).integers(0, 512, size=(2, 12)))
    with torch.inference_mode():
        before = tiny.model(input_ids=ids).last_hidden_state
    tap = probe.RouterTap(tiny)
    with torch.inference_mode():
        during = tiny.model(input_ids=ids).last_hidden_state
    tap.remove()
    assert torch.equal(before, during)


def test_recall_at_k(probe):
    true = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    assert probe.recall_at_k(np.array([[3, 2, 1, 0], [4, 5, 0, 1]]), true) == pytest.approx(0.75)
    assert probe.recall_at_k(np.array([0, 1, 4, 5]), true) == pytest.approx(0.5)  # one row for all


def test_baselines(probe):
    train_this = np.array([[0, 1], [0, 1], [2, 3]])
    train_next = np.array([[5, 6], [5, 7], [5, 6]])
    assert set(probe.popular_baseline(train_next, 8)) == {5, 6}
    assert np.array_equal(probe.copy_baseline(train_this), train_this)
    # After experts 0 and 1, layer N+1 chose 5 twice, 6 once and 7 once; after 2 and 3, 5 and 6.
    guess = probe.cooccurrence_baseline(train_this, train_next, np.array([[0, 1], [2, 3]]), 8)
    assert guess[0, 0] == 5 and set(guess[1]) == {5, 6}


def test_probe_recovers_a_linear_router(probe):
    """The check behind step 7's same-layer probe: when the experts are the top k of a
    linear map of the input, as in a router, the probe finds most of them."""
    rng = np.random.default_rng(0)
    hidden, n_experts, k, n = 64, 16, 4, 6000
    w = rng.normal(size=(n_experts, hidden))
    x = rng.normal(size=(n, hidden)).astype(np.float32)
    experts = np.argsort(-(x @ w.T), axis=1)[:, :k]
    p = probe.train_probe(x[:5000], experts[:5000], n_experts, steps=500)
    recall = probe.recall_at_k(probe.predict(p, x[5000:], k), experts[5000:])
    assert recall > 0.8
    assert recall > probe.recall_at_k(
        probe.popular_baseline(experts[:5000], n_experts), experts[5000:]
    )


def test_compare_runs_on_the_tiny_model(probe, tiny):
    windows = np.random.default_rng(2).integers(0, 512, size=(10, 32))
    rec = probe.record(tiny, windows, batch=4)
    train = np.zeros(windows.size, dtype=bool)
    train[: 8 * 32] = True
    out = probe.compare(rec["hidden"], rec["experts"], train, 16, steps=50)
    assert len(out["pairs"]) == 3 and len(out["same_layer_probe"]) == 4
    assert out["chance"] == pytest.approx(4 / 16)
    for p in out["pairs"]:
        assert 0 <= p["probe"] <= 1 and 0 <= p["copy"] <= 1
        assert p["beats_popular_and_copy"] == (p["probe"] > max(p["popular"], p["copy"]))
