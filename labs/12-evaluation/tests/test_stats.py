import math

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def stats():
    import importlib
    import os

    return importlib.import_module(f"{os.environ.get('FLAB_CODE') or 'solution'}.stats")


def test_noise_band_uses_the_t_value_for_four_degrees_of_freedom(stats):
    scores = [0.40, 0.45, 0.50, 0.42, 0.48]
    band = stats.noise_band(scores)
    mean = sum(scores) / 5
    sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / 4)
    assert band["mean"] == pytest.approx(mean)
    assert band["sd"] == pytest.approx(sd)
    assert band["half_width"] == pytest.approx(2.776 * sd / math.sqrt(5))  # the brief's check
    assert band["lo"] < mean < band["hi"]


def test_identical_runs_have_zero_width(stats):
    assert stats.noise_band([0.5, 0.5, 0.5])["half_width"] == 0.0


def test_outside_band(stats):
    band = stats.noise_band([0.40, 0.45, 0.50, 0.42, 0.48])
    assert not stats.outside_band([0.46, 0.44, 0.45], band)
    assert stats.outside_band([0.10, 0.12, 0.11], band)


def test_pass_hat_k_falls_as_k_grows(stats):
    runs = [
        [True, True, False],
        [True, False, False],
        [True, True, False],
        [True, False, True],
        [True, True, False],
    ]
    values = [stats.pass_hat_k(runs, k) for k in (1, 2, 3, 4, 5)]
    assert values == sorted(values, reverse=True)  # the brief's check
    assert values[0] == pytest.approx(sum(map(sum, runs)) / 15)  # pass^1 is the mean pass rate
    assert values[4] == pytest.approx(1 / 3)  # only the first task passes all five runs


def test_pass_hat_k_known_value(stats):
    # one task passes 2 of 4 runs: C(2,2)/C(4,2) = 1/6 for k = 2
    assert stats.pass_hat_k([[True], [True], [False], [False]], 2) == pytest.approx(1 / 6)


def test_pass_hat_k_rejects_bad_k(stats):
    with pytest.raises(ValueError):
        stats.pass_hat_k([[True], [False]], 3)


def test_flipping_tasks(stats):
    runs = [[True, True, False], [True, False, False]]
    assert stats.flipping_tasks(runs) == [1]


def test_read_job_and_matrix(stats, tmp_path):
    import json

    def write(job, name, task, reward):
        d = tmp_path / job / name
        d.mkdir(parents=True)
        body = {
            "task_name": task,
            "trial_name": name,
            "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "agent_result": {"cost_usd": 0.1, "n_input_tokens": 10, "n_output_tokens": 5},
        }
        (d / "result.json").write_text(json.dumps(body))

    write("a", "t1__x", "t1", 1.0)
    write("a", "t2__x", "t2", 0.0)
    write("b", "t1__y", "t1", 1.0)
    write("b", "t2__y", "t2", None)  # crashed
    jobs = [stats.read_job(tmp_path / "a"), stats.read_job(tmp_path / "b")]
    assert jobs[1]["t2__y"]["errored"] is True
    tasks, passes = stats.pass_matrix(jobs)
    assert tasks == ["t1", "t2"]
    assert passes == [[True, False], [True, False]]
