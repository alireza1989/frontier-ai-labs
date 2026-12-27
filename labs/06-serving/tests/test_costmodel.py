"""The cost model: shapes of the curves, and agreement with the simulator."""

import pytest

pytestmark = pytest.mark.cpu


def test_tpot_never_falls_as_the_batch_grows(costmodel, roofline):
    t = [
        costmodel.tpot(roofline.QWEN3_8B, roofline.H100, b, 2000)
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 256)
    ]
    assert t == sorted(t)


def test_small_batches_are_memory_bound_and_big_ones_compute_bound(costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    assert costmodel.bound(m, hw, 1, 1000) == "memory"
    assert costmodel.bound(m, hw, 1024, 100) == "compute"


def test_cost_per_token_falls_with_batch_until_memory_runs_out(costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    cost = [costmodel.output_cost_per_million(m, hw, 3.0, b, 1000) for b in (1, 8, 64)]
    assert cost[0] > 4 * cost[1]
    assert cost[1] > 4 * cost[2]
    fit = costmodel.max_batch(m, hw, 1000)
    assert costmodel.output_cost_per_million(m, hw, 3.0, 10 * fit, 1000) == pytest.approx(
        costmodel.output_cost_per_million(m, hw, 3.0, fit, 1000)
    )


def test_cost_scales_with_the_gpu_price(costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    assert costmodel.output_cost_per_million(m, hw, 6.0, 32, 1000) == pytest.approx(
        2 * costmodel.output_cost_per_million(m, hw, 3.0, 32, 1000)
    )


def test_a_prefix_cache_hit_costs_nothing(costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    full = costmodel.input_cost_per_million(m, hw, 3.0, 4000, 0.0)
    assert costmodel.input_cost_per_million(m, hw, 3.0, 4000, 0.9) == pytest.approx(0.1 * full)
    assert costmodel.input_cost_per_million(m, hw, 3.0, 4000, 1.0) == 0.0


def test_prompt_tokens_are_cheaper_than_output_tokens(costmodel, roofline):
    m, hw = roofline.QWEN3_8B, roofline.H100
    assert costmodel.input_cost_per_million(m, hw, 3.0) < costmodel.output_cost_per_million(
        m, hw, 3.0, 32, 2000
    )


def test_simulated_decode_matches_the_closed_form(costmodel, simulator, roofline, workloads):
    """A batch of B equal requests in the simulator decodes at the cost model's TPOT (taken
    at the middle of the context range the batch grows through)."""
    m, hw = roofline.QWEN3_8B, roofline.H100
    for batch in (4, 32):
        trace = workloads.equal_trace(batch, 1000, 400)
        cfg = simulator.SimConfig("continuous", max_seqs=batch, token_budget=10**9)
        r = simulator.simulate(m, hw, cfg, trace)
        sim_tpot = r.summary()["tpot_p50_s"]
        assert sim_tpot == pytest.approx(costmodel.tpot(m, hw, batch, 1200), rel=0.02)
