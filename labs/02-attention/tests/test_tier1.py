"""Tier 1's parts that need no GPU: the server command lines and log parsing, the load test's
arithmetic, the RULER and NoLiMa items, fitting a prompt to a length, scoring, the effective
context, the calculator check of step 5, the summaries of steps 4, 6 and 7, and step 6 end to
end against a fake server on localhost."""

import http.server
import json
import re
import threading

import pytest
from test_capacity import QWEN3_8B_PARAMS
from test_kv_calc import KIMI_LINEAR, QWEN3_8B

pytestmark = pytest.mark.cpu

KIMI_PARAMS = 49_122_681_728  # the Hub's safetensors count at the pinned commit (step 2)


# The server


def test_both_servers_get_the_same_settings_but_the_model(serve, tier1):
    q = serve.command(serve.ServerConfig(tier1.QWEN, 131072, "fp8"))
    k = serve.command(serve.ServerConfig(tier1.KIMI, 131072, "fp8"))
    for cmd in (q, k):
        joined = " ".join(cmd)
        assert "--max-model-len 131072" in joined
        assert f"--gpu-memory-utilization {tier1.GPU_UTIL}" in joined
        assert "--kv-cache-dtype fp8" in joined
        assert "--no-enable-prefix-caching" in cmd
        assert cmd.count("--tokenizer-revision") == 1
    # Qwen: YaRN on, with rope_theta kept; no remote code.
    overrides = json.loads(q[q.index("--hf-overrides") + 1])
    assert overrides["max_position_embeddings"] == 131072  # else vLLM refuses 131,072
    over = overrides["rope_parameters"]
    assert over["rope_type"] == "yarn" and over["factor"] == 4.0
    assert over["original_max_position_embeddings"] * over["factor"] == 131072
    assert over["rope_theta"] == 1000000
    assert "--trust-remote-code" not in q
    # Kimi-Linear: FP8 weights, Moonshot's tokenizer at the commit steps 1 and 2 read.
    assert k[k.index("serve") + 1] == tier1.KIMI.repo
    assert k[k.index("--tokenizer") + 1] == tier1.KIMI_REPO
    assert k[k.index("--tokenizer-revision") + 1] == tier1.KIMI_REVISION
    assert "--trust-remote-code" in k


def test_server_labels_name_model_length_and_cache(serve, tier1):
    assert serve.ServerConfig(tier1.QWEN, 32768, "fp8").label() == "qwen3-8b-32k-fp8-kv"
    assert serve.ServerConfig(tier1.KIMI, 131072, "auto").label() == "kimi-linear-128k-bf16-kv"


# Lines as vLLM 0.36.0 printed them in the smoke run of 31 December 2026 (Kimi-Linear, BF16
# cache, 8k), with two capacity lines as the extensible KV cache can print, and the prefix of
# each line shortened.
P = "(EngineCore pid=1) INFO 12-31 21:26:55 "
STARTUP_LOG = "\n".join(
    [
        P + "[selector.py:131] Using FLASH_ATTN MLA prefill backend.",
        P + "[utils.py:486] Backends selected for KimiLinearForCausalLM (nm-testing/x):",
        P + "[utils.py:486]   layer     | count | backend        | modules",
        P + "[utils.py:486]   attention |    20 | GDN_ATTN       | model.layers.[0-25 (20)]",
        P + "[utils.py:486]   attention |     7 | FLASH_ATTN_MLA | model.layers.[3-26 (7)]",
        P
        + "[utils.py:486]   moe       |    26 | TritonOrCutlassExperts [w=float8_e4m3fn] | experts",
        P + "[model_runner.py:472] Model loading took 46.66 GiB memory and 12.18 seconds",
        P + "[interface.py:1231] Setting attention block size to 1920 tokens to ensure that "
        "attention page size is >= mamba page size.",
        P + "[interface.py:1258] Padding mamba page size by 1.89% to ensure that mamba page size "
        "and attention page size are exactly equal.",
        P + "[gpu_worker.py:905] Available KV cache memory: 21.14 GiB",
        P + "[kv_cache_utils.py:907] kv cache group sizes (8192, 8192, 8192, 1920)",
        P + "[kv_cache_utils.py:1200] GPU KV cache size: 1,400,000 tokens, "
        "Maximum concurrency for 8,192 tokens per request: 170.90x",
        P + "[model_runner.py:1296] Graph capturing finished in 12 secs, took 1.79 GiB",
        P + "[extensible_kv_cache.py:734] Memory after warmup: 28.51 GiB free, 0.03 GiB committed "
        "to the KV cache, 3.11 GiB kept for transient activations (2.97 GiB allocated at peak, "
        "3.11 GiB of torch reservation growth); 1267 KV cache blocks (18.27 GiB) fit within the "
        "requested 71.26 GiB. Torch may reserve up to 59.0 GiB.",
        P + "[kv_cache_utils.py:1200] GPU KV cache size: 1,297,408 tokens, "
        "Maximum concurrency for 8,192 tokens per request: 158.38x",
        P + "[extensible_kv_cache.py:578] Extended KV cache to 1267 blocks (18.28 GiB).",
    ]
)


def test_startup_log_parsing_takes_the_final_numbers(serve):
    s = serve.parse_startup(STARTUP_LOG)
    assert s["model_load_gib"] == 46.66
    assert s["available_kv_gib"] == 21.14  # planned before warmup
    assert s["final_kv_blocks"] == 1267 and s["final_kv_gib"] == 18.28  # after warmup
    assert s["transient_gib"] == 3.11 and s["cuda_graphs_gib"] == 1.79
    assert s["kv_cache_tokens"] == 1_297_408  # the last capacity line
    assert s["concurrency_tokens"] == 8192
    assert s["max_concurrency"] == 158.38
    assert s["attention_block_tokens"] == 1920 and s["mamba_page_padding_pct"] == 1.89
    assert s["kv_cache_group_block_sizes"] == [8192, 8192, 8192, 1920]
    assert s["attention_backends"] == ["FLASH_ATTN_MLA", "GDN_ATTN"]
    assert {b["layer"] for b in s["backends"]} == {"attention", "moe"}
    assert s["mla_prefill_backends"] == ["FLASH_ATTN"]
    empty = serve.parse_startup("nothing useful here")
    assert empty["max_concurrency"] is None and empty["attention_backends"] == []


def test_metrics_are_summed_over_labels_and_found_with_or_without_total(client):
    text = (
        "# HELP vllm:num_requests_running Number of requests\n"
        'vllm:num_requests_running{engine="0",model_name="m"} 3.0\n'
        'vllm:num_preemptions_total{engine="0"} 2.0\n'
        'vllm:num_preemptions_total{engine="1"} 1.0\n'
    )
    values = client.parse_metrics(text)
    assert client.metric(values, "vllm:num_requests_running") == 3.0
    assert client.metric(values, "vllm:num_preemptions") == 3.0
    assert client.metric(values, "vllm:nothing") is None


def test_random_prompts_are_ordinary_tokens_and_salted(client):
    a, b = client.random_prompt(100, "a"), client.random_prompt(100, "b")
    assert a == client.random_prompt(100, "a") and a != b and len(b) == 100
    lo, hi = client.TOKEN_RANGE
    assert all(lo <= t < hi for t in a + b)
    assert hi <= 151_643  # Qwen3's special tokens start there; Kimi-Linear's at 163,584


# The load test


def _request(t_send, t_first, n, tpot):
    times = [t_first + i * tpot for i in range(n)]
    return {"t_send": t_send, "times": times, "usage": {"completion_tokens": n}, "error": None}


def _samples(running, preemptions):
    return [
        {
            "t": float(i),
            "running": r,
            "waiting": 0,
            "kv_usage": 0.5,
            "preemptions": p,
            "generation_tokens": None,
        }
        for i, (r, p) in enumerate(zip(running, preemptions, strict=True))
    ]


def test_decode_rate_is_measured_where_every_request_decodes(loadtest):
    # Three requests, 100 tokens each, one token every 0.1 s. First tokens at 1, 2 and 3 s,
    # so all three decode from 3.0 s until the first finishes at 1 + 99 x 0.1 = 10.9 s.
    reqs = [_request(0.0, 1.0 + i, 100, 0.1) for i in range(3)]
    load = {"t0": 0.0, "requests": reqs, "samples": _samples([1, 2, 3, 3, 2], [0] * 5)}
    out = loadtest.analyze_load(load, n=3, out=100)
    assert out["window_s"] == pytest.approx(7.9)
    # About 10 tokens per second per request, three requests at once.
    assert out["decode_tok_s_full"] == pytest.approx(30, rel=0.06)
    assert out["tpot_median_s"] == pytest.approx(0.1)
    assert out["peak_running"] == 3 and out["preemptions"] == 0 and out["errors"] == 0
    assert out["all_ran_at_once"]
    assert out["output_tok_s_overall"] == pytest.approx(300 / 12.9)


def test_no_decode_window_when_prefill_outlasts_decode_and_preemption_counts(loadtest):
    # The first request finishes (at 2.9 s) before the last one starts (at 5 s).
    reqs = [_request(0.0, 1.0, 20, 0.1), _request(0.0, 5.0, 20, 0.1)]
    load = {"t0": 0.0, "requests": reqs, "samples": _samples([1, 1, 1], [0, 1, 1])}
    out = loadtest.analyze_load(load, n=2, out=20)
    assert out["window_s"] is None and out["decode_tok_s_full"] is None
    assert out["peak_running"] == 1 and out["preemptions"] == 1
    assert not out["all_ran_at_once"]


def test_failed_requests_are_counted_and_left_out(loadtest):
    bad = {"t_send": 0.0, "times": [], "usage": None, "error": "HTTP 400"}
    load = {
        "t0": 0.0,
        "requests": [_request(0.0, 1.0, 50, 0.1), bad],
        "samples": _samples([1], [0]),
    }
    out = loadtest.analyze_load(load, n=2, out=50)
    assert out["errors"] == 1 and not out["all_ran_at_once"]


# RULER and NoLiMa items


def test_ruler_items_are_the_same_every_time(longctx):
    for task in longctx.RULER_TASKS:
        a, b = longctx.ruler_items(task, 3), longctx.ruler_items(task, 3)
        assert [x.__dict__ for x in a] == [x.__dict__ for x in b]
        assert len({x.id for x in a}) == 3
        for it in a:
            assert it.depths == sorted(it.depths) and all(0 <= d <= 1 for d in it.depths)
            assert len(it.needles) == len(it.depths)
    vt = longctx.ruler_items("vt", 1)[0]
    assert len(set(vt.answers)) == 5 and all(re.fullmatch("[A-Z]{5}", v) for v in vt.answers)
    mv = longctx.ruler_items("niah_multivalue", 1)[0]
    assert len(mv.answers) == 4 and all(re.fullmatch(r"\d{7}", v) for v in mv.answers)


def test_ruler_prompts_hold_every_needle_and_grow_with_the_haystack(longctx):
    for task in longctx.RULER_TASKS:
        it = longctx.ruler_items(task, 1)[0]
        msgs = longctx.ruler_messages(it, 500)
        # RULER's answer prefix opens the assistant's turn, for the model to continue.
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert it.question in msgs[1]["content"]
        short = longctx.ruler_messages(it, 50)[0]["content"]
        long = msgs[0]["content"]
        assert len(long) > 5 * len(short)
        for needle in it.needles:
            assert needle.strip() in long
        # Needles appear in the order of their depths.
        positions = [long.index(n.strip()) for n in it.needles]
        order = sorted(range(len(it.needles)), key=lambda i: it.depths[i])
        assert [positions[i] for i in order] == sorted(positions)
    single = longctx.ruler_items("niah_single_1", 1)[0]
    user, answer = (m["content"] for m in longctx.ruler_messages(single, 10))
    assert user.startswith("A special magic number is hidden")
    assert "What is the special magic number for " + single.question in user
    assert answer == (
        f"The special magic number for {single.question} mentioned in the provided text is"
    )
    vt = longctx.ruler_items("vt", 1)[0]
    assert longctx.ruler_messages(vt, 10)[1]["content"].endswith(
        f"5 variables are assigned the value {vt.question}, they are: "
    )


def test_multikey_haystack_never_repeats_the_real_key(longctx):
    it = longctx.ruler_items("niah_multikey_2", 1)[0]
    text = longctx.ruler_messages(it, 3000)[0]["content"]
    assert text.count(f"for {it.question} is:") == 1


FAKE_NEEDLE_SET = [
    {
        "id": "0401",
        "needle": "Actually, {CHAR} lives next to {1}.",
        "questions": {"onehop": "Which character has been to {2}?"},
        "character_set": ["Yuki", "Stuart", "Katie"],
        "task_template": "Snippet:\n\n{haystack}\n\nQuestion: {question}\n\n Answer briefly.",
        "tests": {
            "T1": {"input_args": ["the Kiasma museum", "Helsinki"]},
            "T2": {"input_args": ["the Semper Opera House", "Dresden"]},
        },
    }
]
FAKE_BOOKS = {
    b: [f"Line {i} of book {b} says something plain." for i in range(400)] for b in range(1, 6)
}


def test_nolima_tests_fill_in_needles_and_questions(longctx):
    tests = longctx.nolima_tests(FAKE_NEEDLE_SET)
    assert [t["name"] for t in tests] == ["0401_T1_onehop", "0401_T2_onehop"]
    assert tests[1]["needle"] == "Actually, {CHAR} lives next to the Semper Opera House."
    assert tests[1]["question"] == "Which character has been to Dresden?"
    items = longctx.nolima_items(tests)
    again = longctx.nolima_items(tests)
    assert [i.__dict__ for i in items] == [i.__dict__ for i in again]
    for it in items:
        assert it.answers[0] in FAKE_NEEDLE_SET[0]["character_set"]
        assert it.needles[0].startswith(f"Actually, {it.answers[0]} lives")
        assert it.depths[0] in [d / 25 for d in range(26)]
        msgs = longctx.nolima_messages(it, 200, FAKE_BOOKS)
        assert msgs[0] == {"role": "system", "content": longctx.NOLIMA_SYSTEM}
        user = msgs[1]["content"]
        assert it.needles[0] in user and it.question in user
        lines = user.split("\n")
        at = next(i for i, line in enumerate(lines) if it.needles[0] in line)
        assert 0.05 > abs(at / len(lines) - it.depths[0]) or len(lines) < 20


def test_scores_follow_ruler_and_nolima(longctx):
    assert longctx.ruler_score("the numbers are 1234567 and 7654321", ["1234567", "7654321"]) == 1.0
    assert longctx.ruler_score("only 1234567", ["1234567", "7654321"]) == 0.5
    assert longctx.ruler_score("VAR abcde", ["ABCDE"]) == 1.0  # ignores case
    assert longctx.nolima_score("It was Yuki.", ["Yuki"]) == 1.0
    assert longctx.nolima_score("it was yuki.", ["Yuki"]) == 0.0  # case-sensitive, as NoLiMa


def test_effective_context(longctx):
    f = longctx.effective_context
    e = f(90.0, {8192: 85.0, 32768: 70.0, 131072: 80.0})
    assert e["threshold"] == pytest.approx(76.5)
    assert e["effective"] == 8192 and not e["holds_at_all"]  # 32k falls below; 128k doesn't count
    assert f(90.0, {8192: 80.0, 32768: 79.0})["holds_at_all"]
    assert f(90.0, {8192: 50.0})["effective"] is None
    zero = f(0.0, {8192: 0.0})
    assert zero["effective"] is None and "note" in zero


def test_fit_finds_the_longest_prompt_under_the_target(longctx):
    calls = []

    def count(n):  # 57 tokens of template, about 7.3 per unit
        calls.append(n)
        return 57 + int(7.3 * n)

    for target in (500, 8064, 130944):
        calls.clear()
        n, t = longctx.fit(count, target, n0=10)
        assert t == count(n) and t <= target
        assert count(n + 1) > target or target - t <= max(8, target // 200)
        assert len(calls) <= 16
    with pytest.raises(ValueError):
        longctx.fit(count, 30, n0=5)


# Step 5: the calculator against vLLM


def test_step5_reproduces_step2_on_80_gb(steps, kv_calc):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    p = steps[5].predict(spec, 80e9, 2 * QWEN3_8B_PARAMS, 131072, cache_bytes=1)
    assert int(p["concurrency"]) == 6  # step 2: six 128k sessions with an FP8 cache
    assert p["session_bytes"] == 9 * 2**30
    assert p["kv_tokens"] == pytest.approx((80e9 - 2 * QWEN3_8B_PARAMS) / 73_728)
    kimi = kv_calc.kv_spec(KIMI_LINEAR, "moonshotai/Kimi-Linear-48B-A3B-Instruct")
    pk = steps[5].predict(kimi, 80e9, KIMI_PARAMS, 131072, cache_bytes=1)
    assert int(pk["concurrency"]) == 53  # step 2: 53 with FP8 weights and an FP8 cache
    assert steps[5].predict(spec, 10e9, 2 * QWEN3_8B_PARAMS, 131072, 1)["concurrency"] == 0


def test_vllm_layout_of_a_kimi_linear_session(steps, kv_calc):
    # The smoke run: attention blocks of 1,920 tokens, 3 KDA groups of 7 layers and 1 MLA group,
    # one page per layer = 1,920 x 576 numbers x 2 bytes. vLLM's final 18.28 GiB over its
    # 158.38 sessions is 123.9 MB per session, which this layout reproduces.
    kimi = kv_calc.kv_spec(KIMI_LINEAR, "moonshotai/Kimi-Linear-48B-A3B-Instruct")
    page = 1920 * 576 * 2
    assert steps[5].vllm_layout_session_bytes(kimi, 8192, 2, 1920) == (5 + 3) * 7 * page
    assert steps[5].vllm_layout_session_bytes(kimi, 8192, 2, 1920) == pytest.approx(
        18.28 * 2**30 / 158.38, rel=0.002
    )
    assert steps[5].vllm_layout_session_bytes(kimi, 131072, 2, 1920) == (69 + 3) * 7 * page
    dense = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    assert steps[5].vllm_layout_session_bytes(dense, 8192, 2, None) is None


def _server_record(serve_mod, model_key, max_len, kv, concurrency, available_gib=50.0):
    return {
        "from": "step4",
        "label": f"{model_key}-{max_len // 1024}k",
        "model": model_key,
        "max_model_len": max_len,
        "kv_cache_dtype": kv,
        "gpu_memory_utilization": 0.9,
        "gpu_total_mib": 81559,
        "gpu_total_bytes_cuda": 85_000_000_000,
        "startup": {
            "model_load_gib": 15.3,
            "available_kv_gib": available_gib,
            "kv_cache_tokens": int(concurrency * max_len),
            "concurrency_tokens": max_len,
            "max_concurrency": concurrency,
            "attention_backends": [],
            "mla_prefill_backends": [],
        },
    }


def test_step5_compares_at_the_same_share_and_dtype(steps, kv_calc, serve):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    budget = 85e9 * 0.9
    exact = (budget - 2 * QWEN3_8B_PARAMS) / (131072 * 73_728)
    row = steps[5].compare(
        _server_record(serve, "qwen3-8b", 131072, "fp8", exact), spec, QWEN3_8B_PARAMS, 2
    )
    assert row["error_calculator"] == pytest.approx(0, abs=1e-9) and row["within_10pct"]
    assert row["budget_bytes"] == pytest.approx(budget)
    off = steps[5].compare(
        _server_record(serve, "qwen3-8b", 131072, "fp8", exact / 1.2), spec, QWEN3_8B_PARAMS, 2
    )
    assert off["error_calculator"] == pytest.approx(0.2) and not off["within_10pct"]
    # A BF16 cache doubles what one session keeps.
    bf16 = steps[5].compare(
        _server_record(serve, "qwen3-8b", 131072, "auto", exact / 2), spec, QWEN3_8B_PARAMS, 2
    )
    assert bf16["calculator"]["session_bytes"] == 18 * 2**30
    assert bf16["error_calculator"] == pytest.approx(0, abs=1e-9)
    # The formula-only number uses vLLM's own KV memory.
    assert row["concurrency_formula_only"] == pytest.approx(50 * 2**30 / (9 * 2**30))


# Summaries and charts


def _step4_record(steps, key, L, conc, single, full):
    return {
        "step": "step4",
        "server": {"startup": {"kv_cache_tokens": int(conc * L), "max_concurrency": conc}},
        "single": {"decode_tok_s": single, "ttft_s": 1.0},
        "load": {
            "requests": int(conc),
            "peak_running": int(conc),
            "preemptions": 0,
            "all_ran_at_once": True,
            "decode_tok_s_full": full,
            "output_tok_s_overall": full,
        },
    }


def _step4_rows(steps):
    return steps[4].summarize(_step4_records(steps))["rows"]


def _step4_records(steps):
    """What step 4 measures: both models with a BF16 cache, and Qwen3-8B with FP8 too."""
    recs = {}
    for L, qc, kc in ((8192, 80.0, 300.0), (32768, 20.0, 110.0), (131072, 5.0, 30.0)):
        recs[("qwen3-8b", L, "auto")] = _step4_record(steps, "qwen3-8b", L, qc, 90.0, 2000.0)
        recs[("kimi-linear", L, "auto")] = _step4_record(steps, "kimi-linear", L, kc, 120.0, 5000.0)
        # Qwen3-8B's FP8 rows: step 7 must not compare them with Kimi-Linear's BF16 rows.
        recs[("qwen3-8b", L, "fp8")] = _step4_record(steps, "qwen3-8b", L, 2 * qc, 1.0, 1.0)
    return recs


def _step6_table(steps, tier1):
    cells = {}
    accs = {"qwen3-8b": [95, 94, 90, 85], "kimi-linear": [96, 93, 70, 40]}
    for key, values in accs.items():
        for bench in steps[6].BENCHES:
            for i, L in enumerate(steps[6].lengths(bench)):
                cells[(key, bench, L)] = {
                    "baseline": i == 0,
                    "started_at": f"2027-01-01T00:0{i}:00+00:00",
                    "items": [{"id": "a#0"}, {"id": "b#1"}],
                    "n_items": 2,
                    "n_errors": 0,
                    "accuracy": float(values[i]),
                    "accuracy_by_task": {},
                }
    return steps[6].summarize(cells)


def test_step4_summary_and_chart(steps, tmp_path):
    rows = _step4_rows(steps)
    assert len(rows) == 9 and {r["model"] for r in rows} == {"qwen3-8b", "kimi-linear"}
    assert steps[4].path_for("kimi-linear", 8192, "auto").name == "kimi-linear-8192-bf16.json"
    if steps[4].SMALL:
        pytest.skip("lengths differ with FLAB_SMALL=1")
    recs = _step4_records(steps)
    assert steps[4].same_lengths(recs)  # both have every length with a BF16 cache
    del recs[("kimi-linear", 32768, "auto")]
    assert not steps[4].same_lengths(recs)
    only_fp8 = {k: v for k, v in _step4_records(steps).items() if k[2] == "fp8"}
    assert not steps[4].same_lengths(only_fp8)  # Kimi-Linear has no FP8 rows
    steps[4].draw(rows, tmp_path / "s4.png")
    assert (tmp_path / "s4.png").stat().st_size > 1000


def test_step6_summary_checks_baseline_and_items(steps, tier1, tmp_path):
    table = _step6_table(steps, tier1)
    assert all(all(v.values()) for v in table["checks"].values())
    eff = {(e["model"], e["benchmark"]): e for e in table["effective"]}
    if steps[6].SMALL:
        pytest.skip("lengths differ with FLAB_SMALL=1")
    assert eff[("qwen3-8b", "ruler")]["holds_at_all"]  # 85 >= 0.85 x 95
    assert eff[("kimi-linear", "ruler")]["effective"] == 8192  # 70 < 0.85 x 96
    steps[6].draw(table["rows"], table["effective"], tmp_path / "s6.png")
    assert (tmp_path / "s6.png").stat().st_size > 1000


def test_step7_finds_where_the_hybrid_wins_and_loses(steps, tier1, tmp_path):
    step4 = {"rows": _step4_rows(steps)}
    step6 = _step6_table(steps, tier1)
    s = steps[7].compare(step4, step6)
    assert s["hybrid_ahead_on_throughput_at"]["max_concurrency"] == [8192, 32768, 131072]
    assert s["throughput"][0]["max_concurrency"]["ratio"] == pytest.approx(300 / 80)
    assert {r["kv_cache_dtype"] for r in s["throughput"]} == {"auto"}
    behind = s["hybrid_behind_on_recall_at"]["ruler"]
    assert 32768 in behind and 131072 in behind
    steps[7].draw(s, tmp_path / "s7.png")
    assert (tmp_path / "s7.png").stat().st_size > 1000


def test_step5_chart(steps, kv_calc, serve, tmp_path):
    spec = kv_calc.kv_spec(QWEN3_8B, "Qwen/Qwen3-8B")
    rows = [
        steps[5].compare(_server_record(serve, "qwen3-8b", L, kv, c), spec, QWEN3_8B_PARAMS, 2)
        for L, kv, c in ((8192, "fp8", 90.0), (131072, "fp8", 5.5), (131072, "auto", 2.7))
    ]
    steps[5].draw(rows, tmp_path / "s5.png")
    assert (tmp_path / "s5.png").stat().st_size > 1000


# Step 6 end to end, against a fake server on localhost


class FakeVLLM(http.server.BaseHTTPRequestHandler):
    """Counts tokens as words and answers by reading the needles back, so every item scores 1
    if the client builds and sends prompts the way it should."""

    seen: list[int] = []

    def log_message(self, *args):
        pass

    def do_GET(self):  # /metrics
        data = b'vllm:num_requests_running{engine="0"} 2.0\nvllm:num_preemptions_total 0.0\n'
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/completions":  # a stream of max_tokens events, then usage
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i in range(body["max_tokens"]):
                event = {"choices": [{"index": 0, "text": "" if i == 1 else "x"}]}
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()
            usage = {"choices": [], "usage": {"completion_tokens": body["max_tokens"]}}
            self.wfile.write(b"data: " + json.dumps(usage).encode() + b"\n\ndata: [DONE]\n\n")
            return
        messages = body.get("messages", [])
        if messages:  # an open assistant turn is continued, never followed by a new one
            prefill = messages[-1]["role"] == "assistant"
            assert body.get("continue_final_message", False) == prefill
            assert body.get("add_generation_prompt", True) == (not prefill)
        text = "\n".join(m["content"] for m in messages)
        words = len(text.split()) + 4  # a few tokens of chat template
        if self.path == "/tokenize":
            out = {"count": words, "max_model_len": 100000, "tokens": []}
        else:
            FakeVLLM.seen.append(words + body["max_tokens"])
            answer = self.answer(text)
            out = {
                "choices": [{"message": {"content": answer}}],
                "usage": {"prompt_tokens": words, "completion_tokens": 5},
            }
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def answer(text):
        key = re.search(r"magic numbers? for (\S+) mentioned", text)
        if key:
            return " ".join(re.findall(rf"for {re.escape(key.group(1))} is: (\d+)", text))
        if "VAR " in text:
            return " ".join(re.findall(r"VAR ([A-Z]{5}) =", text))
        found = re.search(r"Actually, (\w+) lives", text)
        return found.group(1) if found else "no idea"


@pytest.fixture
def fake_server():
    FakeVLLM.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_step6_cells_end_to_end(steps, tier1, longctx, fake_server, monkeypatch):
    step6 = steps[6]
    monkeypatch.setattr(step6, "RULER_ITEMS", 2)
    monkeypatch.setattr(longctx, "nolima_data", lambda: (FAKE_NEEDLE_SET, FAKE_BOOKS))
    for bench, length in (("ruler", 1500), ("nolima", 1200)):
        cell = step6.run_cell(fake_server, tier1.QWEN, bench, length)
        assert cell["n_errors"] == 0, cell["items"]
        assert cell["prompt_length_mismatches"] == 0
        assert cell["accuracy"] == 100.0, [(r["expected"], r["answer"]) for r in cell["items"]]
        for row in cell["items"]:
            # Prompt plus answer fits in the length, and fills most of it.
            assert row["prompt_tokens"] + (128 if bench == "ruler" else 192) <= length
            assert row["prompt_tokens"] > 0.9 * (length - 192)
    assert max(FakeVLLM.seen) <= 1500


def test_step4_client_reads_streams_and_metrics(loadtest, fake_server):
    single = loadtest.run_single(fake_server, "m", 64, out=8)
    assert single["error"] is None and single["output_tokens"] == 8
    assert single["prompt_tokens"] == 64 - 1 - 8 and single["ttft_s"] >= 0
    raw = loadtest.run_load(fake_server, "m", n=2, prompt_len=10, out=6)
    assert len(raw["requests"]) == 2
    for r in raw["requests"]:
        assert r["error"] is None and len(r["times"]) == 6  # an empty event counts as a token
        assert r["usage"]["completion_tokens"] == 6
    out = loadtest.analyze_load(raw, n=2, out=6)
    assert out["errors"] == 0 and out["output_tok_s_overall"] > 0
    if raw["samples"]:  # the poller may not get a sample in so short a run
        assert out["peak_running"] == 2 and out["preemptions"] in (0, None)
