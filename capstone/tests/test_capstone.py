import math

import dashboard
import pipeline
import pytest

pytestmark = pytest.mark.cpu


def runs(model, suite, per_attempt):
    """Fixture data for the tests: `per_attempt` is the list of pass counts out of 10 tasks."""
    out = []
    for a, k in enumerate(per_attempt):
        for t in range(10):
            out.append(
                {
                    "model": model,
                    "suite": suite,
                    "task": f"t{t}",
                    "attempt": a,
                    "reward": 1.0 if t < k else 0.0,
                    "cost_usd": 0.1,
                    "seconds": 10.0,
                }
            )
    return out


def test_band_is_zero_for_identical_attempts_and_unknown_for_one():
    assert dashboard.band([0.5, 0.5, 0.5]) == 0.0
    assert math.isnan(dashboard.band([0.5]))


def test_band_matches_a_hand_computation():
    # attempts 0.4, 0.5, 0.6: mean 0.5, sd 0.1, t(2) = 4.303, so 4.303 * 0.1 / sqrt(3)
    assert dashboard.band([0.4, 0.5, 0.6]) == pytest.approx(4.303 * 0.1 / math.sqrt(3))


def test_beats_needs_a_gap_larger_than_the_wider_band():
    data = runs("base", "sql", [4, 5, 6]) + runs("trained", "sql", [9, 9, 9])
    assert dashboard.beats(dashboard.summarise(data), "sql") is True
    data = runs("base", "sql", [4, 5, 6]) + runs("trained", "sql", [5, 6, 7])
    assert dashboard.beats(dashboard.summarise(data), "sql") is False
    one = runs("base", "sql", [4]) + runs("trained", "sql", [9])
    assert dashboard.beats(dashboard.summarise(one), "sql") is None


def test_cost_per_resolved_task():
    s = dashboard.summarise(runs("base", "sql", [5, 5]))
    assert s[("base", "sql")]["cost_per_resolved_usd"] == pytest.approx(2.0 / 10)


def test_the_table_has_one_row_per_model_and_suite():
    s = dashboard.summarise(runs("base", "sql", [5, 6]) + runs("base", "private", [3, 3]))
    assert dashboard.table(s).count("\n") == 3


def test_every_config_parses_and_every_stage_has_one():
    assert set(pipeline.check().values()) == {"ok"}
    for _, (_, cfg, _, _, _) in pipeline.STAGES.items():
        assert (pipeline.ROOT / "configs" / cfg).exists()


def test_every_lab_a_stage_reuses_exists():
    for _, (_, _, labs, _, _) in pipeline.STAGES.items():
        for lab in labs:
            assert (pipeline.LABS / lab).is_dir(), lab
