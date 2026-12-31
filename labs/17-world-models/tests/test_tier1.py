"""Tier 1's parts that need no GPU: actions and camera paths, flow summaries, the memory
score, the DreamerV3 report parsing, and the timing summary."""

import importlib
import json
import math
import os

import numpy as np
import pytest

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"


# ---------------------------------------------------------------- actions and camera paths


def test_a_frame_of_w_moves_forward_and_the_mouse_turns_by_15_degrees_per_unit(camera):
    pose = camera.next_pose(np.zeros(5), [1, 0, 0, 0, 0, 0], [0, 0])
    assert pose[:3] == pytest.approx([camera.WSAD_OFFSET, 0, 0])
    pose = camera.next_pose(np.zeros(5), [0] * 6, [0, camera.CAM])
    assert pose[4] == pytest.approx(1.5) and pose[3] == 0
    pose = camera.next_pose(np.zeros(5), [0] * 6, [camera.CAM, 0])
    assert pose[3] == pytest.approx(1.5) and pose[4] == 0


def test_small_mouse_values_are_ignored_and_diagonals_are_shorter(camera):
    assert camera.next_pose(np.zeros(5), [0] * 6, [0.01, -0.01])[3:] == pytest.approx([0, 0])
    pose = camera.next_pose(np.zeros(5), [1, 0, 0, 1, 0, 0], [0, 0])
    assert pose[:2] == pytest.approx([camera.DIAGONAL_OFFSET, camera.DIAGONAL_OFFSET])


def test_a_yaw_that_lands_on_180_stays_180_as_in_matrix_game(camera):
    # 120 frames at 1.5 degrees, added in float32, land on exactly 180, which their code
    # keeps; float64 arithmetic would overshoot and wrap to -180.
    keyboard, mouse = camera.script([("turn_right", 121)])
    poses = camera.integrate(keyboard, mouse)
    assert poses[120, 4] == 180.0


def test_frame_counts_follow_the_chunk_rule(camera):
    assert [camera.num_frames(n) for n in (1, 2, 9, 12)] == [57, 97, 377, 497]
    assert camera.chunks_for(57) == 1 and camera.chunks_for(58) == 2
    assert camera.chunks_for(344) == 9 and camera.chunks_for(377) == 9


def test_script_holds_each_command_and_pads_with_still_frames(camera):
    keyboard, mouse = camera.script([("forward", 3), ("turn_left", 2)], total=7)
    assert keyboard.shape == (7, 6) and mouse.shape == (7, 2)
    assert keyboard[:3, 0].tolist() == [1, 1, 1] and keyboard[3:].sum() == 0
    assert mouse[3:5, 1].tolist() == pytest.approx([-camera.CAM, -camera.CAM])
    assert mouse[5:].sum() == 0
    with pytest.raises(ValueError):
        camera.script([("forward", 10)], total=5)


def test_the_memory_path_comes_back_to_where_it_started(camera):
    keyboard, mouse = camera.script(camera.MEMORY_PATH, camera.num_frames(9))
    poses = camera.integrate(keyboard, mouse)
    back = camera.segment_starts(camera.MEMORY_PATH)[-1]
    assert back == 344
    assert np.abs(poses[back:, :3]).max() < 1e-3
    assert all(abs(camera.wrap_degrees(float(y))) < 1e-3 for y in poses[back:, 4])


def test_the_object_leaves_the_view_during_the_memory_path(camera):
    # Matrix-Game's camera sees 90 degrees across, so a thing straight ahead at the start
    # is out of view once the camera has turned more than 45 degrees plus its own width.
    keyboard, mouse = camera.script(camera.MEMORY_PATH)
    yaw = np.array(
        [abs(camera.wrap_degrees(float(y))) for y in camera.integrate(keyboard, mouse)[:, 4]]
    )
    starts = camera.segment_starts(camera.MEMORY_PATH)
    away = yaw[starts[1] + 60 : starts[4] - 60]  # from 90 degrees on the first turn back to 90
    assert away.min() >= 90 - 1e-3 and len(away) == 168


def test_every_walk_trial_gets_the_same_actions(camera):
    # The brief's check for step 6: same object, path and number of steps each time.
    step6 = importlib.import_module(f"{CODE}.step6")
    a, b = step6.actions("walk"), step6.actions("walk")
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert len(a[0]) == camera.num_frames(step6.CHUNKS) == 377
    assert step6.actions("control")[0].sum() == 0 and step6.actions("control")[1].sum() == 0
    assert (step6.BEFORE, step6.AWAY, step6.BACK) == (8, 152, 344)


def test_expected_motion_by_matrix_games_geometry(camera):
    dx, dy = camera.expected_image_motion("turn_right")
    assert dx < 0 and abs(dy) < abs(dx)
    assert camera.expected_image_motion("turn_left")[0] > 0
    assert camera.expected_image_motion("strafe_right")[0] < 0
    assert camera.expected_image_motion("strafe_left")[0] > 0
    assert np.allclose(camera.expected_image_motion("idle"), 0)
    # The point sits right of and above the centre; moving forward pushes it further out.
    fwd, back = camera.expected_image_motion("forward"), camera.expected_image_motion("back")
    assert fwd[0] > 0 and fwd[1] < 0 and back[0] < 0 and back[1] > 0
    # The key named "up" (I) raises the pitch, and get_extrinsics tilts the camera down
    # for a positive pitch, so the picture moves up. Step 7 checks which way the model goes.
    assert camera.expected_image_motion("look_up")[1] < 0
    assert camera.expected_image_motion("look_down")[1] > 0


def test_step7_judges_the_look_commands_both_ways():
    step7 = importlib.import_module(f"{CODE}.step7")
    assert step7.expected_by_geometry("turn_right") == ("u", -1)
    assert step7.expected_by_geometry("forward") == ("radial", 1)
    assert step7.expected_by_geometry("look_up") == ("v", -1)
    assert step7.expected_by_geometry("look_down") == ("v", 1)
    assert step7.expected_by_geometry("idle") is None
    assert len(step7.SCENES) * len(step7.SEEDS) * len(step7.COMMANDS) == 54


def test_step7_summary_counts_passes_and_the_still_rule():
    step7 = importlib.import_module(f"{CODE}.step7")
    judged = {"key": "u", "expected_sign": -1, "agree_fraction": 1.0, "mean": -5.0}
    moving = [
        {"command": "turn_right", "magnitude": 8.0, "turn_degrees_per_frame": 1.4}
        | {"by_name": judged | {"passed": True}, "by_geometry": judged | {"passed": p}}
        for p in (True, False)
    ]
    still = [{"command": "idle", "magnitude": m} for m in (1.0, 3.0)]
    summary = step7.summarise(moving + still)
    assert summary["turn_right"]["by_name"]["passed"] == 2
    assert summary["turn_right"]["by_geometry"]["passed"] == 1
    assert summary["turn_right"]["turn_degrees_per_frame"]["commanded"] == 1.5
    assert summary["idle"]["passed"] == 1  # under a quarter of 8 px


# ---------------------------------------------------------------- optical flow summaries


def field(h=40, w=60, fn=None):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.stack(fn(xs - (w - 1) / 2, ys - (h - 1) / 2), axis=-1)


def test_a_uniform_slide_gives_its_mean_and_no_radial_motion(flow):
    s = flow.flow_stats(field(fn=lambda x, y: (np.full_like(x, -3.0), np.full_like(y, 2.0))))
    assert s["u"] == pytest.approx(-3) and s["v"] == pytest.approx(2)
    assert s["u_centre"] == pytest.approx(-3) and s["v_centre"] == pytest.approx(2)
    assert s["magnitude"] == pytest.approx(math.hypot(3, 2))
    assert abs(s["radial"]) < 0.05


def test_spreading_out_is_positive_radial_and_closing_in_negative(flow):
    out = flow.flow_stats(field(fn=lambda x, y: (0.1 * x, 0.1 * y)))
    inward = flow.flow_stats(field(fn=lambda x, y: (-0.1 * x, -0.1 * y)))
    assert out["radial"] > 0 > inward["radial"]
    assert abs(out["u"]) < 1e-9 and abs(out["v"]) < 1e-9


def test_turn_degrees_inverts_the_pinhole_shift(flow):
    shift = -640 * math.tan(math.radians(1.5))  # a right turn moves the centre left
    assert flow.turn_degrees(shift, 640) == pytest.approx(1.5)
    assert flow.turn_degrees(-shift, 640) == pytest.approx(-1.5)


def test_a_clip_passes_when_more_than_half_of_its_pairs_agree(flow):
    stats = [{"u": v} for v in (-2.0, -1.0, 0.5, -0.3)]
    verdict = flow.judge_clip(stats, "u", -1)
    assert verdict["agree_fraction"] == 0.75 and verdict["passed"]
    assert verdict["mean"] == pytest.approx(-0.7)
    assert not flow.judge_clip(stats, "u", +1)["passed"]
    assert not flow.judge_clip(stats[:2] + [{"u": 1.0}, {"u": 1.0}], "u", -1)["passed"]


def test_frame_pairs_skip_the_input_picture(flow):
    pairs = flow.frame_pairs(97)
    assert pairs[0] == (4, 5) and pairs[-1] == (92, 93) and len(pairs) == 23


# ---------------------------------------------------------------- the memory score


def test_crop_and_cosine(memory):
    frame = np.arange(704 * 1280 * 3, dtype=np.int64).reshape(704, 1280, 3)
    assert memory.crop(frame).shape == (400, 336, 3)
    assert memory.cosine([[1, 0], [1, 1]], [2, 0]) == pytest.approx([1, 1 / math.sqrt(2)])


def test_return_similarity_is_the_median_of_the_frames_after_coming_back(memory):
    sims = np.array([1.0, 0.2, 0.2, 0.9, 0.1, 0.8])
    assert memory.return_similarity(sims, 3) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        memory.return_similarity(sims, 6)


def test_a_walk_fails_only_below_every_control(memory):
    v = memory.failures([0.9, 0.5, 0.7, 0.69], [0.8, 0.7, 0.95])
    assert v["threshold"] == 0.7
    assert v["failed"] == [False, True, False, True]
    assert v["failure_rate"] == 0.5
    with pytest.raises(ValueError):
        memory.failures([0.5], [])


def test_hand_labels_must_cover_every_trial(memory):
    trials = ["walk_000", "walk_001", "walk_002", "walk_003"]
    labels = dict(zip(trials, ["same", "gone", "changed", "same"], strict=True))
    s = memory.summarise_labels(labels, trials)
    assert s["counts"] == {"same": 2, "changed": 1, "gone": 1} and s["failure_rate"] == 0.5
    with pytest.raises(ValueError):
        memory.summarise_labels({"walk_000": "same"}, trials)
    with pytest.raises(ValueError):
        memory.summarise_labels(dict(labels, walk_000="moved"), trials)


# ---------------------------------------------------------------- DreamerV3's report videos


@pytest.mark.parametrize("frames", [32, 5])
def test_split_openloop_recovers_the_frames_report_packed(dreamer, frames):
    # make_openloop_grid repeats Agent.report's layout; it rebuilt all 21 report videos of
    # a short CPU run of DreamerV3's debug config exactly (see README, step 8).
    rng = np.random.default_rng(0)
    true = rng.integers(0, 256, size=(6, frames, 64, 64, 3), dtype=np.uint8)
    pred = rng.integers(0, 256, size=(6, frames, 64, 64, 3), dtype=np.uint8)
    grid = dreamer.make_openloop_grid(true, pred)
    assert grid.shape == (frames + min(10, frames), 196, 6 * 68, 3)
    t, p = dreamer.split_openloop(grid)
    assert np.array_equal(t, true) and np.array_equal(p, pred)


def test_horizon_errors(dreamer):
    rng = np.random.default_rng(1)
    true = rng.integers(0, 256, size=(2, 8, 4, 4, 3), dtype=np.uint8)
    e = dreamer.horizon_errors(true, true.copy())
    assert len(e["watched"]) == 4 and len(e["imagined"]) == 4 and len(e["copy_last"]) == 4
    assert max(e["watched"] + e["imagined"]) == 0
    still = np.repeat(true[:, :1], 8, axis=1)
    assert max(dreamer.horizon_errors(still, still)["copy_last"]) == 0
    white, black = np.full_like(true, 255), np.zeros_like(true)
    assert dreamer.horizon_errors(white, black)["imagined"] == pytest.approx([1.0] * 4)


def test_npz_output_saves_only_the_openloop_video(dreamer, tmp_path):
    out = dreamer.NpzVideoOutput(tmp_path)
    video = np.zeros((15, 196, 408, 3), np.uint8)
    out([(1200, "report/openloop/image", video), (1200, "train/loss/rec", np.float32(1))])
    reports = dreamer.load_reports(tmp_path)
    assert [s for s, _ in reports] == [1200] and reports[0][1].shape == video.shape


def test_budget_carries_over_between_runs(dreamer, tmp_path):
    b = dreamer.Budget(tmp_path / "t.json")
    b.add(100.0)
    assert dreamer.Budget(tmp_path / "t.json").used == 100.0
    assert b.remaining(150) == 50 and b.remaining(50) == 0


def test_training_uses_the_dreamerv3_readme_command(dreamer, tmp_path):
    # The brief's check: python dreamerv3/main.py --logdir ... --configs crafter
    # --run.train_ratio 32. The logdir is fixed so a rerun resumes.
    assert dreamer.README_FLAGS == ["--configs", "crafter", "--run.train_ratio", "32"]
    cmd = dreamer.train_command(tmp_path / "run", dreamer.README_FLAGS)
    assert cmd[1:3] == ["-m", f"{CODE}.dreamer_train"]
    assert cmd[3:5] == ["--logdir", str(tmp_path / "run")] and cmd[5:] == dreamer.README_FLAGS


# ---------------------------------------------------------------- Matrix-Game timing


def test_steady_state_leaves_out_the_first_two_chunks(mg):
    chunks = [{"frames": 57, "seconds": 30.0, "dit_seconds": 5.0}]
    chunks += [{"frames": 40, "seconds": 20.0, "dit_seconds": 8.0}]
    chunks += [{"frames": 40, "seconds": s, "dit_seconds": 0.8 * s} for s in (4.0, 4.0, 6.0)]
    s = mg.steady_state(chunks)
    assert s["chunks_used"] == 3
    assert s["fps"] == pytest.approx(120 / 14)
    assert s["chunk_seconds"] == 4.0 and s["seconds_per_frame"] == pytest.approx(0.1)
    assert s["dit_share"] == pytest.approx(0.8)
    with pytest.raises(ValueError):
        mg.steady_state(chunks[:2])


def test_matrix_game_settings_follow_its_readme_command(mg, tmp_path):
    args = mg.make_args(tmp_path, "mg_lightvae", True, "2")
    assert args.size == "704*1280" and args.num_inference_steps == 3
    assert args.use_int8 and args.compile_vae and args.vae_type == "mg_lightvae"
    assert not args.use_base_model and not args.interactive and not args.use_async_vae
    assert mg.attention_choice("sdpa") == "0"


def test_step5_compares_with_the_reports_numbers():
    step5 = importlib.import_module(f"{CODE}.step5")
    assert step5.REPORTED["fps_full"] == 40
    assert set(step5.CONFIGS) >= {"readme", "paper_vae", "full_vae", "no_int8"}
    assert step5.CONFIGS["readme"] == (True, "mg_lightvae", 4)  # the README command
    assert step5.CONFIGS["full_vae_segment1"] == (True, "wan", 1)


def test_step5_reads_records_from_before_each_setting_had_its_own_process(tmp_path):
    step5 = importlib.import_module(f"{CODE}.step5")
    old = tmp_path / "readme.json"
    old.write_text(json.dumps({"setting": "readme", "vae": "mg_lightvae"}))
    record = step5.load_record(old)
    assert record["vae_segment_size"] == 4 and record["own_process"] is False


def test_a_failed_decode_says_whether_it_ran_out_of_memory(mg):
    assert mg.DecodeFailed("Error in stream_decode: CUDA out of memory. Tried").out_of_memory
    assert not mg.DecodeFailed("stream_decode returned no frames").out_of_memory


# ---------------------------------------------------------------- pictures


def test_sheet_writes_a_grid(pictures, tmp_path):
    from PIL import Image

    img = np.zeros((64, 128, 3), np.uint8)
    path = pictures.sheet([[img, img], [img]], tmp_path / "s.jpg", width=100, row_labels=["a", "b"])
    w, h = Image.open(path).size
    assert w == 110 + 2 * 104 + 4 and h == 2 * 54 + 4


# ---------------------------------------------------------------- result files, once they exist


def load_result(name):
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / name
    if not path.exists():
        pytest.skip(f"{name} has not been made yet (Tier 1 has not run)")
    return json.loads(path.read_text())["result"]


def test_step5_result_made_full_videos_or_says_why_not():
    r = load_result("step5_benchmark.json")
    for s in r["settings"]:
        if "skipped" in s:
            assert "out of memory" in s["skipped"]
            continue
        assert s["frames"] == 497 and s["steady_state"]["chunks_used"] == 10
    assert r["settings"][0]["setting"] == "readme" and "skipped" not in r["settings"][0]


def test_step6_result_used_the_same_path_and_length_every_time():
    r = load_result("step6_memory.json")
    walks = [t for t in r["trials"] if t["kind"] == "walk"]
    assert len(walks) == 20 and len({t["seed"] for t in walks}) == 20
    assert {t["frames"] for t in r["trials"]} == {377}
    assert {t["actions"] for t in walks} == {"MEMORY_PATH"}
    assert r["failures"] == len(r["failed_trials"])


def test_step7_result_covers_every_command():
    r = load_result("step7_controls.json")
    assert len(r["clips"]) == 54 and set(r["summary"]) == set(r["expected_by_name"]) | {"idle"}


def test_step8_result_used_the_readme_command_for_the_hours_asked():
    r = load_result("step8_dreamer.json")
    assert r["flags"] == ["--configs", "crafter", "--run.train_ratio", "32"]
    assert r["training_seconds_total"] >= r["hours_requested"] * 3600
    assert r["reports"] == len(r["per_report"]) > 0
