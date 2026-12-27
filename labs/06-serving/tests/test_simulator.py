"""The scheduler: the brief's check, conservation, and each policy's own behaviour."""

import pytest

pytestmark = pytest.mark.cpu

HUGE = 10**9


@pytest.fixture()
def run(simulator, roofline):
    def _run(policy, trace, **kw):
        cfg = simulator.SimConfig(policy, **kw)
        return simulator.simulate(roofline.QWEN3_8B, roofline.H100, cfg, trace)

    return _run


@pytest.mark.parametrize(
    "prompt,out,batch,n", [(1000, 200, 32, 128), (300, 60, 8, 40), (2000, 20, 16, 50)]
)
def test_equal_lengths_make_continuous_batching_match_static(run, workloads, prompt, out, batch, n):
    """The brief's check: with every request the same length, continuous batching has nothing
    to gain, so the scheduler must not invent speed."""
    trace = workloads.equal_trace(n, prompt, out)
    s = run("static", trace, max_seqs=batch, token_budget=HUGE)
    c = run("continuous", trace, max_seqs=batch, token_budget=HUGE)
    assert c.makespan == pytest.approx(s.makespan, rel=1e-9)
    assert c.summary()["ttft_p50_s"] == pytest.approx(s.summary()["ttft_p50_s"], rel=1e-9)


def test_mixed_lengths_make_continuous_batching_faster_than_static(run, workloads):
    trace = workloads.synthetic_trace(120, rate=1e6, seed=1, long_share=0.0)
    s = run("static", trace, max_seqs=32, token_budget=HUGE)
    c = run("continuous", trace, max_seqs=32, token_budget=HUGE)
    assert c.makespan < 0.8 * s.makespan


@pytest.mark.parametrize("policy", ["static", "continuous", "chunked"])
def test_every_request_finishes_with_its_tokens_in_time_order(run, workloads, policy):
    trace = workloads.synthetic_trace(80, rate=6.0, seed=3)
    result = run(policy, trace, max_seqs=16)
    assert len(result.requests) == len(trace)
    by_id = {r.id: r for r in trace}
    for r in result.requests:
        assert len(r["times"]) == by_id[r["id"]].out_len
        assert r["times"] == sorted(r["times"])
        assert r["ttft"] > 0
        assert r["times"][0] > by_id[r["id"]].arrival


def test_chunked_prefill_never_exceeds_its_token_budget(
    simulator, roofline, workloads, monkeypatch
):
    seen = []
    real = simulator.step_time

    def spy(model, hw, work):
        seen.append(work)
        return real(model, hw, work)

    monkeypatch.setattr(simulator, "step_time", spy)
    cfg = simulator.SimConfig("chunked", token_budget=512, max_seqs=32)
    simulator.simulate(
        roofline.QWEN3_8B, roofline.H100, cfg, workloads.synthetic_trace(60, 5.0, seed=2)
    )
    assert max(w.tokens for w in seen) <= 512
    assert any(w.prefill and w.decode for w in seen), "chunked steps should mix prefill and decode"


def test_continuous_stops_decoding_while_a_prompt_is_processed(
    simulator, roofline, workloads, monkeypatch
):
    seen = []
    real = simulator.step_time

    def spy(model, hw, work):
        seen.append(work)
        return real(model, hw, work)

    monkeypatch.setattr(simulator, "step_time", spy)
    cfg = simulator.SimConfig("continuous", max_seqs=32)
    simulator.simulate(
        roofline.QWEN3_8B, roofline.H100, cfg, workloads.synthetic_trace(60, 5.0, seed=2)
    )
    assert not any(w.prefill and w.decode for w in seen)


def test_a_long_prompt_stalls_continuous_decoding_but_much_less_when_chunked(run, workloads):
    trace = workloads.synthetic_trace(300, rate=5.0, seed=4)
    cont = run("continuous", trace)
    chunk = run("chunked", trace, token_budget=512)
    assert chunk.summary()["itl_max_s"] < 0.2 * cont.summary()["itl_max_s"]


def test_preemption_recomputes_and_every_request_still_finishes(run, workloads):
    trace = workloads.synthetic_trace(60, rate=5.0, seed=1, max_prompt=2000, long_share=0.0)
    result = run("continuous", trace, num_blocks=300)  # 4,800 tokens of KV for the whole pool
    assert result.preemptions > 0
    assert len(result.requests) == len(trace)
    for r, req in zip(
        sorted(result.requests, key=lambda r: r["id"]),
        sorted(trace, key=lambda r: r.id),
        strict=True,
    ):
        assert len(r["times"]) == req.out_len


def test_a_request_that_cannot_fit_is_an_error(simulator, roofline, workloads):
    cfg = simulator.SimConfig("continuous", num_blocks=10)
    with pytest.raises(RuntimeError):
        simulator.simulate(
            roofline.QWEN3_8B, roofline.H100, cfg, workloads.equal_trace(1, 1000, 10)
        )


def test_prefix_caching_on_agent_traffic_hits_and_cuts_ttft(run, workloads):
    trace = workloads.agent_trace(30, session_rate=0.5, seed=1)
    off = run("chunked", trace).summary()
    on = run("chunked", trace, prefix_caching=True).summary()
    assert off["prefix_hit_share"] == 0
    assert on["prefix_hit_share"] > 0.5
    assert on["ttft_p50_s"] < off["ttft_p50_s"]


def test_prefix_caching_keeps_the_books_straight(simulator, roofline, workloads):
    cfg = simulator.SimConfig("chunked", prefix_caching=True, num_blocks=2000)
    sim = simulator.Simulator(
        roofline.QWEN3_8B, roofline.H100, cfg, workloads.agent_trace(15, 0.5, seed=2)
    )
    sim.run()
    sim.mgr.check()
    assert all(r == 0 for r in sim.mgr.refs), "every block must be released at the end"


def test_a_prefix_hit_never_covers_the_last_prompt_token(run, workloads, roofline):
    # Two identical prompts: the second may reuse blocks, but must still compute its last token.
    from_ = workloads.Request("a", 0.0, (("same", 64),), 4)
    again = workloads.Request("b", 10.0, (("same", 64),), 4)
    r = run("continuous", [from_, again], prefix_caching=True)
    by_id = {x["id"]: x for x in r.requests}
    assert by_id["b"]["cached_tokens"] == 48  # 3 of the 4 full blocks; the 4th holds token 63


def test_static_batching_has_no_prefix_cache(simulator, roofline, workloads):
    with pytest.raises(ValueError):
        simulator.Simulator(
            roofline.QWEN3_8B, roofline.H100, simulator.SimConfig("static", prefix_caching=True), []
        )


def test_unknown_policy_is_an_error(simulator, roofline):
    with pytest.raises(ValueError):
        simulator.Simulator(roofline.QWEN3_8B, roofline.H100, simulator.SimConfig("fifo"), [])
