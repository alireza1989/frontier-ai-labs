"""Tier 1's parts that need no GPU: the traces as token ids, the client's timing, the server
command lines, and the arithmetic of steps 6 to 8 (ranking knobs, finding where speculative
decoding stops paying, comparing with step 4's predictions)."""

import http.server
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

RESULTS = Path(__file__).resolve().parents[1] / "results"


# Traces as token ids


def test_a_segment_always_gets_the_same_ids_and_a_salt_changes_ids_not_lengths(loadgen):
    a, b = loadgen.TokenBook("one"), loadgen.TokenBook("two")
    assert a.segment("sys", 50) == loadgen.TokenBook("one").segment("sys", 50)
    assert a.segment("sys", 50) != b.segment("sys", 50)
    assert len(b.segment("sys", 50)) == 50
    lo, hi = loadgen.TOKEN_RANGE
    assert 0 < lo and hi <= 151_643  # Qwen3's special tokens start at 151,643


def test_each_agent_turn_starts_with_the_previous_prompt(loadgen, workloads):
    trace = workloads.agent_trace(8, session_rate=0.5, seed=1)
    sessions, dropped = loadgen.sessions_from_trace(trace, "s", max_len=10**6)
    assert dropped == 0 and sum(len(s) for s in sessions) == len(trace)
    lengths = {r.id: r.prompt_len for r in trace}
    system = sessions[0][0].prompt[:3000]
    for turns in sessions:
        assert turns[0].prompt[:3000] == system  # every session shares the system prompt
        for t in turns:
            assert len(t.prompt) == lengths[t.id]
        for prev, nxt in zip(turns, turns[1:], strict=False):
            assert nxt.prompt[: len(prev.prompt)] == prev.prompt
            assert nxt.at > prev.at
    assert min(s[0].at for s in sessions) == 0.0


def test_turns_that_do_not_fit_end_their_session(loadgen, workloads):
    trace = workloads.agent_trace(8, session_rate=0.5, seed=1)
    sessions, dropped = loadgen.sessions_from_trace(trace, "s", max_len=5000)
    assert dropped > 0
    assert sum(len(s) for s in sessions) + dropped == len(trace)
    out = {r.id: r.out_len for r in trace}
    assert all(len(t.prompt) + out[t.id] <= 5000 for s in sessions for t in s)


def test_unique_prompts_share_no_prefix(loadgen, workloads):
    trace = workloads.synthetic_trace(30, rate=2.0, seed=1)
    sessions, _ = loadgen.sessions_from_trace(trace, "u", max_len=10**6)
    assert all(len(s) == 1 for s in sessions)
    firsts = {tuple(s[0].prompt[:16]) for s in sessions}
    assert len(firsts) == len(sessions)


# The client


def test_parse_events_counts_tokens_and_reads_usage(loadgen):
    completion = [
        (1.0, b'data: {"choices": [{"index": 0, "text": "a"}]}'),
        (1.1, b'data: {"choices": [{"index": 0, "text": ""}]}'),  # half a character
        (1.2, b'data: {"choices": [{"index": 0, "text": "b", "finish_reason": "length"}]}'),
        (
            1.3,
            b'data: {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3, '
            + b'"prompt_tokens_details": {"cached_tokens": 4}}}',
        ),
        (1.4, b"data: [DONE]"),
    ]
    times, usage, text = loadgen.parse_events(completion)
    assert times == [1.0, 1.1, 1.2] and text == "ab"
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4
    chat = [
        (1.0, b'data: {"choices": [{"delta": {"role": "assistant", "content": ""}}]}'),
        (1.5, b'data: {"choices": [{"delta": {"content": "Hi"}}]}'),
        (1.6, b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'),
    ]
    times, _, text = loadgen.parse_events(chat)
    assert times == [1.5] and text == "Hi"


FIRST_TOKEN_S, TOKEN_S = 0.1, 0.02
SEEN: list[tuple[float, dict]] = []


class FakeEngine(http.server.BaseHTTPRequestHandler):
    """Streams `max_tokens` tokens, the first after `first` seconds and then one every `step`,
    as completion events or, for a chat request, as chat events after a role event."""

    first, step = FIRST_TOKEN_S, TOKEN_S
    disable_nagle_algorithm = True  # send each small event at once

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((time.perf_counter(), body))
        chat = "messages" in body
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if chat:
            self.event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        time.sleep(self.first)
        for i in range(body["max_tokens"]):
            if i:
                time.sleep(self.step)
            choice = {"delta": {"content": "x"}} if chat else {"index": 0, "text": "x"}
            self.event({"choices": [choice]})
        usage = {
            "prompt_tokens": 10 if chat else len(body["prompt"]),
            "completion_tokens": body["max_tokens"],
            "prompt_tokens_details": {"cached_tokens": 16},
        }
        self.event({"choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")

    def event(self, payload: dict) -> None:
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        self.wfile.flush()


class FastEngine(FakeEngine):
    first, step = 0.005, 0.001


def serve(handler):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


@pytest.fixture
def fake_engine():
    SEEN.clear()
    httpd = serve(FakeEngine)
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


class StubServer:
    """Stands in for engines.Server: a fake engine with no metrics."""

    def __init__(self, engine="vllm"):
        self.httpd = serve(FastEngine)
        self.engine = engine
        self.base_url = f"http://127.0.0.1:{self.httpd.server_port}"

    def metrics(self):
        return {}


@pytest.fixture
def stub_server():
    SEEN.clear()
    s = StubServer()
    yield s
    s.httpd.shutdown()


def test_send_times_a_stream_and_asks_both_engines_the_same_way(loadgen, tier1, fake_engine):
    turn = loadgen.Turn("t", prompt=list(range(100, 140)), max_tokens=6)
    rec = loadgen.send(fake_engine, turn, time.perf_counter())
    assert rec.ok and len(rec.times) == 6
    # The sleeps set lower bounds; the upper bounds leave room for a busy test machine.
    assert FIRST_TOKEN_S <= rec.ttft < FIRST_TOKEN_S + 0.3
    assert 0.95 * TOKEN_S <= rec.tpot < TOKEN_S + 0.03
    assert (rec.prompt_tokens, rec.cached_tokens, rec.completion_tokens) == (40, 16, 6)
    body = SEEN[0][1]
    assert body["ignore_eos"] is True and body["temperature"] == 0 and body["stream"] is True
    assert body["model"] == tier1.SERVED_NAME and body["prompt"] == turn.prompt


def test_replay_waits_for_the_previous_turn_of_a_session(loadgen, fake_engine):
    def turn(rid, at, n):
        return loadgen.Turn(rid, at, prompt=[7] * 8, max_tokens=n)

    sessions = [
        [turn("s0t0", 0.0, 5), turn("s0t1", 0.01, 5)],
        [turn("s1t0", 0.3, 2)],
    ]
    records, span = loadgen.replay(fake_engine, sessions)
    by_id = {r.id: r for r in records}
    # s0t1 was due at 0.01 s but waits for s0t0's last token
    assert by_id["s0t1"].sent >= by_id["s0t0"].times[-1]
    # s1t0 goes out at its own time, not after session 0
    assert by_id["s1t0"].sent == pytest.approx(by_id["s0t0"].sent + 0.3, abs=0.1)
    assert span == pytest.approx(max(r.times[-1] for r in records) - by_id["s0t0"].sent)


def test_measured_runs_are_summarised_by_the_simulators_code(
    loadgen, simulator, workloads, roofline
):
    """Step 5's percentiles and goodput are step 2's: the same records give the same numbers."""
    trace = workloads.synthetic_trace(60, rate=4.0, seed=3)
    cfg = simulator.SimConfig("chunked")
    sim = simulator.simulate(roofline.QWEN3_8B, roofline.H100, cfg, trace)
    records = [
        loadgen.Record(
            r["id"],
            r["arrival"],
            r["times"],
            prompt_tokens=r["prompt_len"],
            cached_tokens=r["cached_tokens"],
            completion_tokens=r["out_len"],
        )
        for r in sim.requests
    ]
    measured = loadgen.summarize(records, sim.makespan)
    expected = sim.summary()
    expected.pop("preemptions")
    for key, value in expected.items():
        assert measured[key] == pytest.approx(value, rel=1e-9), key
    assert measured["errors"] == 0


def test_a_failed_request_counts_against_the_share_that_met_the_targets(loadgen):
    ok = loadgen.Record("a", 0.0, [0.1, 0.12, 0.14], prompt_tokens=10, completion_tokens=3)
    bad = loadgen.Record("b", 0.0, error="HTTP 500")
    s = loadgen.summarize([ok, bad], 0.14)
    assert s["slo_met_share"] == 0.5 and s["errors"] == 1 and s["requests"] == 2


def test_steady_step_time_reads_the_window_where_every_request_decodes(loadgen):
    # Request i gets its first token at 0.1 * i, then one every 10 ms for 100 tokens. Before
    # the last one starts, the others decode faster (5 ms); that must not count.
    records = []
    for i in range(4):
        start = 0.1 * i
        warm = [start + 0.005 * k for k in range(int((0.3 - start) / 0.005))]
        steady_from = warm[-1] + 0.01 if warm else start
        times = warm + [steady_from + 0.01 * k for k in range(100)]
        records.append(loadgen.Record(f"r{i}", 0.0, times, completion_tokens=len(times)))
    out = loadgen.steady_step_time(records)
    assert out["step_s"] == pytest.approx(0.01, rel=0.05)
    assert out["requests_in_window"] == 4


def test_steady_step_time_needs_requests_that_overlap(loadgen):
    a = loadgen.Record("a", 0.0, [0.0, 0.01, 0.02], completion_tokens=3)
    b = loadgen.Record("b", 0.0, [1.0, 1.01, 1.02], completion_tokens=3)
    with pytest.raises(ValueError):
        loadgen.steady_step_time([a, b])


# The servers


def flags(cmd: list[str]) -> set[str]:
    """A command line as a set of "flag value" strings (or bare flags)."""
    out, i = set(), 0
    while i < len(cmd):
        if cmd[i].startswith("--") and i + 1 < len(cmd) and not cmd[i + 1].startswith("--"):
            out.add(f"{cmd[i]} {cmd[i + 1]}")
            i += 2
        else:
            out.add(cmd[i])
            i += 1
    return out


EXPECTED_KNOB_FLAGS = {
    "vllm": {
        "prefix cache off": ({"--no-enable-prefix-caching"}, set()),
        "chunk 2048": ({"--max-num-batched-tokens 2048"}, {"--max-num-batched-tokens 8192"}),
        "fp8 weights": ({"--quantization fp8_per_tensor"}, set()),
        "fp8 kv cache": ({"--kv-cache-dtype fp8"}, set()),
    },
    "sglang": {
        "prefix cache off": ({"--disable-radix-cache"}, set()),
        "chunk 2048": ({"--chunked-prefill-size 2048"}, {"--chunked-prefill-size 8192"}),
        "fp8 weights": ({"--quantization fp8"}, set()),
        "fp8 kv cache": ({"--kv-cache-dtype fp8_e4m3"}, set()),
    },
}


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_each_ablation_changes_exactly_one_flag(engines, step6, engine):
    base = flags(engines.command(engine, step6.KNOBS["baseline"]))
    for knob, (added, removed) in EXPECTED_KNOB_FLAGS[engine].items():
        cmd = flags(engines.command(engine, step6.KNOBS[knob]))
        assert (cmd - base, base - cmd) == (added, removed), knob


def test_both_engines_serve_the_same_model_limits_and_budget(engines, tier1):
    v, s = (flags(engines.command(e)) for e in ("vllm", "sglang"))
    assert f"--revision {tier1.MODEL_REVISION}" in v and f"--revision {tier1.MODEL_REVISION}" in s
    assert f"--max-model-len {tier1.MAX_MODEL_LEN}" in v
    assert f"--context-length {tier1.MAX_MODEL_LEN}" in s
    assert f"--max-num-batched-tokens {tier1.CHUNK}" in v
    assert f"--chunked-prefill-size {tier1.CHUNK}" in s
    assert "--enable-prompt-tokens-details" in v and "--enable-cache-report" in s


def test_speculative_configs_are_the_briefs(engines, step7):
    eagle = step7.CONFIGS["eagle3"]
    assert eagle["method"] == "eagle3" and eagle["num_speculative_tokens"] == 3
    assert eagle["model"] == "RedHatAI/Qwen3-8B-speculator.eagle3"
    assert step7.CONFIGS["ngram"]["method"] == "ngram"
    cmd = engines.command("vllm", engines.with_knob("speculative", eagle))
    assert json.loads(cmd[cmd.index("--speculative-config") + 1]) == eagle
    with pytest.raises(ValueError):
        engines.command("sglang", engines.with_knob("speculative", eagle))
    assert step7.CONCURRENCY[0] == 1 and {8, 64} <= set(step7.CONCURRENCY)


def test_edit_prompts_hold_whole_source_files(step7):
    prompts = step7.edit_prompts()
    assert len(prompts) == len(step7.EDIT_FILES)
    assert all("```python\n" in p and "# Reviewed." in p for p in prompts)


def test_kv_cache_size_is_read_from_either_engines_log(engines):
    vllm_log = "INFO ... GPU KV cache size: 362,880 tokens, Maximum concurrency for 32,768 ..."
    sglang_log = "[2026] max_total_num_tokens=401234, chunked_prefill_size=8192, max_prefill"
    assert engines.kv_tokens_from_log("vllm", vllm_log) == 362_880
    assert engines.kv_tokens_from_log("sglang", sglang_log) == 401_234
    assert engines.kv_tokens_from_log("vllm", "nothing here") is None


def test_metrics_are_summed_over_labels_and_only_counters_are_diffed(engines, loadgen):
    text = (
        "# HELP vllm:prefix_cache_hits_total hits\n"
        'vllm:prefix_cache_hits_total{engine="0"} 10\n'
        'vllm:prefix_cache_hits_total{engine="1"} 5\n'
        "vllm:num_requests_running 3\n"
    )
    before = engines.parse_metrics(text)
    assert before == {"vllm:prefix_cache_hits_total": 15.0, "vllm:num_requests_running": 3.0}
    after = dict(before, **{"vllm:prefix_cache_hits_total": 40.0, "vllm:num_requests_running": 9})
    assert loadgen.metric_deltas(before, after) == {"vllm:prefix_cache_hits_total": 25.0}


# Step 6: ranking the knobs


def summary(**kw):
    base = dict.fromkeys(("goodput_req_per_s", "output_tokens_per_s"), 10.0)
    base |= dict.fromkeys(("ttft_p50_s", "ttft_p99_s", "tpot_p50_s", "tpot_p99_s"), 1.0)
    base["prefix_hit_share"] = 0.5
    return base | kw


def test_a_knob_that_moves_less_than_the_spread_did_not_matter(analysis):
    runs = {
        "baseline": [summary(ttft_p50_s=1.0), summary(ttft_p50_s=1.4)],
        "small": [summary(ttft_p50_s=1.1), summary(ttft_p50_s=1.3)],  # inside the spread
        "big": [summary(ttft_p50_s=5.0), summary(ttft_p50_s=5.2)],
        "medium": [summary(tpot_p99_s=0.5), summary(tpot_p99_s=0.5)],
    }
    r = analysis.rank_knobs(runs)
    assert r["ranking"] == ["big", "medium", "small"]
    assert r["knobs"]["small"]["score"] == 0 and r["knobs"]["small"]["top_metric"] is None
    assert r["knobs"]["big"]["top_metric"] == "ttft_p50_s"
    assert r["knobs"]["big"]["metrics"]["ttft_p50_s"]["better"] is False
    assert r["knobs"]["medium"]["metrics"]["tpot_p99_s"]["better"] is True


# Step 7: where speculative decoding stops paying


def test_spec_crossover_is_the_first_concurrency_where_the_drafter_loses(analysis):
    base = {1: (10, 10.2), 8: (12, 12.1), 64: (20, 20.5)}
    spec = {1: (5, 5.1), 8: (12.0, 12.3), 64: (25, 25.1)}  # at 8 the repeats overlap
    rows = []
    for cfg, table in (("none", base), ("eagle3", spec)):
        for c, reps in table.items():
            for k, t in enumerate(reps):
                row = {"config": cfg, "prompts": "chat", "concurrency": c, "repeat": k}
                rows.append(row | {"tpot_median_s": t / 1000})
    out = analysis.spec_crossover(rows)["eagle3, chat"]
    assert out["stops_paying_at"] == 8
    assert out["points"][0]["pays"] and out["points"][0]["speedup"] == pytest.approx(2, rel=0.02)


# Step 8: the cost model against the measurements


def test_step4_predictions_are_what_the_cost_model_computes(analysis, costmodel, roofline, step8):
    """Step 8 compares against the numbers written down in step 4; they must be exactly what
    costmodel.tpot gives for the same model, batch and context, so both sides of the
    comparison come from one formula."""
    step4 = json.loads((RESULTS / "step4_cost_model.json").read_text())["result"]
    for weights, (model, _) in step8.WEIGHTS.items():
        for c in step8.CONTEXTS:
            pred = analysis.step4_prediction(step4, weights, c)
            for b, t in pred.items():
                assert t == pytest.approx(costmodel.tpot(model, roofline.H100, b, c), rel=1e-12)


def test_step8_measures_every_batch_step4_predicted(roofline, step8):
    step4 = json.loads((RESULTS / "step4_cost_model.json").read_text())["result"]
    for weights, (model, _) in step8.WEIGHTS.items():
        for c in step8.CONTEXTS:
            rows = step4["h100_prediction"][weights][str(c)]["rows"]
            assert step8.batches_for(model, roofline.H100, c) == [r["batch"] for r in rows]


def test_step8_prompts_put_the_mean_decode_context_at_step4s_context(step8):
    for c in step8.CONTEXTS:
        prompt = c - step8.OUT_TOKENS // 2
        contexts = [prompt + k for k in range(1, step8.OUT_TOKENS + 1)]
        assert sum(contexts) / len(contexts) == pytest.approx(c, abs=1)


def test_the_fit_recovers_bandwidth_share_and_overhead(analysis, costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    truth = replace(hw, mbu=0.62, overhead_s=0.0011)
    points = [(b, 1000, costmodel.tpot(m, truth, b, 1000)) for b in (1, 4, 16, 64, 256)]
    fitted = analysis.fit_bandwidth_and_overhead(m, hw, points)
    assert fitted.mbu == pytest.approx(0.62, rel=1e-6)
    assert fitted.overhead_s == pytest.approx(0.0011, rel=1e-6)
    assert fitted.peak_flops == hw.peak_flops and fitted.mfu == hw.mfu
    assert max(abs(e) for e in analysis.errors(m, fitted, points)) < 1e-9
    with pytest.raises(ValueError):
        analysis.fit_bandwidth_and_overhead(m, hw, points[:1])


def test_measured_cost_uses_the_cost_models_formula(step8, costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    step = costmodel.tpot(m, hw, 32, 1000)
    expected = costmodel.output_cost_per_million(m, hw, 3.0, 32, 1000)
    assert step8.usd_per_million(3.0, 32, step) == pytest.approx(expected, rel=1e-12)


def test_hardware_follows_the_gpu(step8, roofline):
    assert step8.hardware_for("NVIDIA H100 80GB HBM3") == (roofline.H100, True)
    assert step8.hardware_for("NVIDIA L4") == (roofline.L4, False)
    with pytest.raises(ValueError):
        step8.hardware_for("Tesla T4")


def test_step6_picks_the_busiest_rate_that_still_met_the_targets(
    step5, step6, monkeypatch, tmp_path
):
    from flab import write_result

    monkeypatch.setattr(step5, "OUT", tmp_path)
    shares = dict(zip(sorted(step5.RATES["unique"]), (1.0, 0.95, 0.5, 0.1), strict=False))
    for rate, share in shares.items():
        write_result(
            step5.run_path("vllm", "unique", rate, 0), {"summary": {"slo_met_share": share}}
        )
    assert step6.pick_rate("vllm", "unique") == sorted(step5.RATES["unique"])[1]


# Whole measurements against a fake engine


def test_step5_measures_a_trace_end_to_end(step5, stub_server, monkeypatch):
    monkeypatch.setattr(step5, "UNIQUE", {"n": 12, "kwargs": {"max_out": 20, "long_share": 0.0}})
    r = step5.measure(stub_server, "unique", 50.0, 0)
    assert r["summary"]["requests"] == 12 and r["summary"]["errors"] == 0
    assert r["summary"]["slo_met_share"] == 1.0
    assert len(r["requests"]) == 12 and r["salt"] == "unique-50.0-rep0"
    sent = [b for _, b in SEEN if b["prompt"] and len(b["prompt"]) != 256]  # not the warm-up
    assert len(sent) == 12
    assert all(b["ignore_eos"] and 8 <= b["max_tokens"] <= 20 for b in sent)


def test_step7_measures_one_point_with_chat_requests(step7, stub_server):
    row = step7.measure_point(stub_server, "chat", ["What is 2 + 2?", "Name a colour."], 4, 0)
    assert row["requests"] == step7.requests_at(4) and row["errors"] == 0
    assert row["mean_acceptance_length"] is None  # the fake engine reports no drafts
    bodies = [b for _, b in SEEN]
    assert all(b["chat_template_kwargs"] == {"enable_thinking": False} for b in bodies)
    assert all("ignore_eos" not in b for b in bodies)


def test_step8_measures_one_point_with_a_cache_fill_first(step8, stub_server):
    row = step8.measure_point(stub_server, 1000, 4, 0)
    prompts = [b["prompt"] for _, b in SEEN]
    assert len(prompts) == 8  # 4 fills with one token, then the same 4 prompts again
    assert [b["max_tokens"] for _, b in SEEN[:4]] == [1] * 4
    assert sorted(map(tuple, prompts[:4])) == sorted(map(tuple, prompts[4:]))
    assert all(len(p) == 1000 - step8.OUT_TOKENS // 2 for p in prompts)
    assert 0.95 * FastEngine.step <= row["step_s"] < FastEngine.step + 0.01
    assert row["requests_in_window"] == 4


def test_engine_python_stays_inside_its_environment(engines):
    p = engines.venv_bin("sglang", "python")
    assert p.is_absolute() and p.parts[-5:] == ("tier1", "sglang", ".venv", "bin", "python")


def test_result_files_are_read_plain_or_gzipped(tier1, tmp_path):
    import gzip

    path = tmp_path / "run.json"
    with gzip.open(tier1.gzipped(path), "wt") as f:
        json.dump({"result": {"x": 1}, "environment": {}}, f)
    assert tier1.stored(path) and tier1.load(path) == {"x": 1}
    path.write_text(json.dumps({"result": {"x": 2}}))
    assert tier1.load(path) == {"x": 2}  # the plain file wins when both exist
    assert not tier1.stored(tmp_path / "missing.json")
