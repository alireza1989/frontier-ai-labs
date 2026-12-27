"""Intervals, smoothness, the sync and async schedules, and the training command."""

import numpy as np
import pytest
from conftest import FakeEnv, TerminatingEnv, timed_policy

pytestmark = pytest.mark.cpu


def run(rollout, mode, delay, chunk=10, n=None, steps=60):
    env = FakeEnv()
    ep = rollout.execute(
        env, timed_policy(chunk), 0, delay=delay, mode=mode, n_action_steps=n, max_steps=steps
    )
    return env.sent, ep


# --- stats ---


def test_wilson_interval_known_values(stats):
    lo, hi = stats.wilson_interval(25, 50)
    assert (round(lo, 3), round(hi, 3)) == (0.366, 0.634)
    assert stats.wilson_interval(0, 50)[0] == 0.0
    assert 0.06 < stats.wilson_interval(0, 50)[1] < 0.08  # not a zero-width interval
    assert stats.wilson_interval(50, 50)[1] == 1.0


def test_the_briefs_rough_interval_is_14_points_at_half(stats):
    lo, hi = stats.normal_interval(25, 50)
    assert abs((hi - lo) / 2 - 0.138) < 0.002
    assert stats.normal_interval(0, 50) == (0.0, 0.0)  # which is why Wilson is used near 0


def test_smoothness_is_zero_on_a_straight_line_and_grows_with_zigzag(stats):
    line = np.stack([np.arange(20.0) * 3, np.arange(20.0)], axis=1)
    zigzag = np.stack([np.arange(20.0) * 3, (np.arange(20) % 2) * 10.0], axis=1)
    assert stats.smoothness(line) == pytest.approx(0.0, abs=1e-9)
    assert stats.smoothness(zigzag) == pytest.approx(20.0)  # the y second difference is +-20
    assert stats.smoothness(line[:2]) == 0.0


# --- schedules ---


def test_with_no_delay_sync_and_async_run_exactly_the_same_actions(rollout):
    sync, _ = run(rollout, "sync", 0)
    asynch, _ = run(rollout, "async", 0)
    assert sync == asynch == [float(t) for t in range(60)]


def test_sync_delay_holds_the_arm_and_runs_late_actions(rollout):
    sent, ep = run(rollout, "sync", 2, chunk=10)
    # Looks at step 0, holds 2 steps, then runs actions 0 to 9 two steps late.
    assert sent[:2] == [0.0, 0.0]
    assert sent[2:12] == [float(j) for j in range(10)]
    assert ep.inferences == 5 and ep.hold_steps == 10  # 60 steps = 5 cycles of 2 held + 10 run


def test_async_delay_never_waits_after_the_start_and_never_runs_a_stale_action(rollout):
    sent, ep = run(rollout, "async", 3, chunk=10)
    assert sent[:3] == [0.0, 0.0, 0.0]  # nothing has come back yet, so the arm holds
    # From then on every action is the one planned for exactly this step.
    assert sent[3:] == [float(t) for t in range(3, 60)]
    assert ep.hold_steps == 3


def test_async_uses_the_rest_of_the_chunk_when_n_is_not_given(rollout):
    _, ep = run(rollout, "async", 4, chunk=10, steps=60)
    assert ep.inferences == 10  # 10 - 4 = 6 usable actions per chunk, every 6 steps, over 60 steps


def test_async_needs_a_chunk_longer_than_the_delay(rollout):
    with pytest.raises(ValueError):
        run(rollout, "async", 1, chunk=1)
    with pytest.raises(ValueError):
        run(rollout, "async", 5, chunk=5)


def test_n_action_steps_limits_how_much_of_a_chunk_runs(rollout):
    sent, ep = run(rollout, "sync", 0, chunk=10, n=4, steps=12)
    assert sent == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert ep.inferences == 3


def test_unknown_mode_is_an_error(rollout):
    with pytest.raises(ValueError):
        run(rollout, "sideways", 0)


# --- training command ---


def test_act_command_sets_chunk_and_runs_all_of_it(train, tmp_path):
    cmd = train.train_command("act", tmp_path / "a", steps=10, chunk=10)
    assert "--policy.chunk_size=10" in cmd and "--policy.n_action_steps=10" in cmd
    assert "--policy.type=act" in cmd and "--dataset.video_backend=pyav" in cmd


def test_diffusion_command_uses_the_small_fast_settings(train, tmp_path):
    cmd = train.train_command("diffusion", tmp_path / "d", steps=10)
    assert "--policy.num_inference_steps=10" in cmd and "--policy.noise_scheduler_type=DDIM" in cmd
    assert not any("chunk_size" in c for c in cmd)


# --- more schedule cases ---


def test_sync_second_cycle_looks_again_and_runs_late(rollout):
    sent, _ = run(rollout, "sync", 2, chunk=10)
    # The second look is at step 12 (after 2 held + 10 run), then 2 held, then values 12 to 21.
    assert sent[12:14] == [9.0, 9.0]  # holding the last target it ran
    assert sent[14:24] == [float(j) for j in range(12, 22)]


def test_sync_with_delay_and_n_action_steps(rollout):
    sent, ep = run(rollout, "sync", 1, chunk=10, n=3, steps=12)
    # Each cycle: look, hold 1, run 3 (values from the look). Looks at 0, 4, 8.
    # A hold repeats the last target.
    assert sent == [0, 0, 1, 2, 2, 4, 5, 6, 6, 8, 9, 10]
    assert ep.inferences == 3


def test_async_with_n_action_steps_requests_every_n_steps_and_runs_no_stale_action(rollout):
    sent, ep = run(rollout, "async", 2, chunk=10, n=3, steps=20)
    assert sent[:2] == [0.0, 0.0]
    assert sent[2:] == [float(t) for t in range(2, 20)]
    assert ep.inferences == 7  # requests at 0, 3, 6, 9, 12, 15, 18


def test_async_n_is_clipped_to_what_is_left_of_the_chunk(rollout):
    _, ep = run(rollout, "async", 4, chunk=10, n=50, steps=60)
    assert ep.inferences == 10  # 10 - 4 = 6 actions per chunk


def test_episode_ends_on_termination_with_success_and_best_reward(rollout):
    for mode in ("sync", "async"):
        ep = rollout.execute(
            TerminatingEnv(7), timed_policy(10), 0, delay=0, mode=mode, max_steps=60
        )
        assert ep.success and ep.steps == 7 and ep.max_reward == 0.5


def test_episode_can_end_during_a_hold(rollout):
    ep = rollout.execute(TerminatingEnv(1), timed_policy(10), 0, delay=3, mode="sync", max_steps=60)
    assert ep.steps == 1 and ep.success


def test_episode_stops_at_max_steps_without_success(rollout):
    ep = rollout.execute(FakeEnv(), timed_policy(10), 0, max_steps=15)
    assert ep.steps == 15 and not ep.success


def test_obs_history_repeats_the_first_observation_until_full(rollout):
    window = rollout.ObsHistory(3)
    assert window.take(["a"]) == ["a", "a", "a"]
    assert window.take(["a", "b", "c", "d"]) == ["b", "c", "d"]


def test_mean_interval(stats):
    lo, hi = stats.mean_interval([1.0, 2.0, 3.0, 4.0])
    assert lo < 2.5 < hi and hi - 2.5 == pytest.approx(2.5 - lo)
