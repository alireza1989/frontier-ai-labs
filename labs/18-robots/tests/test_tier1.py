"""Tier 1's parts that need no GPU: the training commands, resuming, the paired test, the task."""

import json

import numpy as np
import pytest
import torch
from conftest import fixture_for

pytestmark = pytest.mark.cpu

vla = fixture_for("vla")
policies = fixture_for("policies")


def flag(cmd, name):
    """The value of `--name=value` in a command, or None."""
    for c in cmd:
        if c.startswith(f"--{name}="):
            return c.split("=", 1)[1]
    return None


# --- the data and the commands ---


def test_fifty_demonstrations_at_a_pinned_revision(vla, tmp_path):
    assert vla.EPISODES == list(range(50))
    for cmd in (
        vla.smolvla_command(tmp_path / "v", device="cuda"),
        vla.small_command("act", tmp_path / "a", device="cuda"),
        vla.small_command("diffusion", tmp_path / "d", device="cuda"),
    ):
        assert json.loads(flag(cmd, "dataset.episodes")) == list(range(50))
        assert flag(cmd, "dataset.revision") == vla.DATASET_REVISION
        assert flag(cmd, "dataset.repo_id") == "lerobot/pusht"
        assert flag(cmd, "steps") == str(vla.STEPS)  # every policy trains for as long
        assert flag(cmd, "save_freq") == str(vla.SAVE_FREQ)  # checkpoints to resume from
        assert sum(c.startswith("--save_freq=") for c in cmd) == 1


def test_smolvla_starts_from_the_pinned_base_model_and_names_the_camera(vla, tmp_path):
    cmd = vla.smolvla_command(tmp_path / "v", device="cuda")
    assert flag(cmd, "policy.path") == "lerobot/smolvla_base"
    assert flag(cmd, "policy.pretrained_revision") == vla.SMOLVLA_REVISION
    assert flag(cmd, "policy.vlm_model_name") == f"{vla.VLM_REPO}@{vla.VLM_REVISION}"
    assert json.loads(flag(cmd, "rename_map")) == {
        "observation.image": "observation.images.camera1"
    }
    assert flag(cmd, "policy.push_to_hub") == "false"
    assert flag(cmd, "accelerator.mixed_precision") == "bf16"
    fp32 = vla.smolvla_command(tmp_path / "v", device="cuda", bf16=False)
    assert flag(fp32, "accelerator.mixed_precision") is None
    cpu = vla.smolvla_command(tmp_path / "v", device="cpu")
    assert flag(cpu, "accelerator.mixed_precision") is None  # bfloat16 autocast only on CUDA


def test_small_policies_keep_tier_0_settings(vla, tmp_path):
    act = vla.small_command("act", tmp_path / "a", device="cuda")
    assert flag(act, "policy.chunk_size") == flag(act, "policy.n_action_steps") == "50"
    assert flag(act, "policy.optimizer_lr") == "1e-4"
    diffusion = vla.small_command("diffusion", tmp_path / "d", device="cuda")
    assert flag(diffusion, "policy.num_inference_steps") == "10"
    assert flag(act, "policy.device") == flag(diffusion, "policy.device") == "cuda"


def test_revisions_are_full_commit_ids(vla):
    for rev in (vla.SMOLVLA_REVISION, vla.VLM_REVISION, vla.DATASET_REVISION):
        assert len(rev) == 40 and int(rev, 16) >= 0


# --- resuming ---


def make_checkpoint(out, step):
    state = out / "checkpoints" / f"{step:06d}" / "training_state"
    state.mkdir(parents=True)
    (state / "training_step.json").write_text(json.dumps({"step": step}))
    last = out / "checkpoints" / "last"
    if last.is_symlink():
        last.unlink()
    last.symlink_to(f"{step:06d}")


def test_training_state(vla, tmp_path):
    out = tmp_path / "run"
    assert vla.training_state(out, 100) == "fresh"
    out.mkdir()
    assert vla.training_state(out, 100) == "restart"  # a folder with no checkpoint yet
    make_checkpoint(out, 40)
    assert vla.training_state(out, 100) == "resume"
    make_checkpoint(out, 100)
    assert vla.training_state(out, 100) == "done"


def test_resume_uses_the_last_checkpoints_config(vla, tmp_path):
    cmd = vla.resume_command(tmp_path / "run")
    assert "--resume=true" in cmd
    assert flag(cmd, "config_path").endswith("checkpoints/last/pretrained_model/train_config.json")


def test_finished_training_is_not_run_again(vla, tmp_path):
    out = tmp_path / "run"
    make_checkpoint(out, 10)
    (tmp_path / "run_train.json").write_text(json.dumps({"seconds": 5.0, "attempts": 1}))
    meta = vla.train_resumable(["false"], out, 10, tmp_path / "log.txt")
    assert meta == {"seconds": 5.0, "attempts": 1}
    assert not (tmp_path / "log.txt").exists()


def test_a_failed_run_is_reported_and_its_time_kept(vla, tmp_path):
    with pytest.raises(RuntimeError):
        vla.train_resumable(["false"], tmp_path / "run", 10, tmp_path / "log.txt")
    meta = json.loads((tmp_path / "run_train.json").read_text())
    assert meta["attempts"] == 1 and meta["seconds"] >= 0


def test_a_run_from_scratch_drops_the_old_runs_time_and_evaluation(vla, tmp_path):
    # An old run's bookkeeping and evaluation, but no checkpoint folder: it was deleted to
    # train again (for example with --fp32).
    (tmp_path / "run_train.json").write_text(json.dumps({"seconds": 3000.0, "attempts": 1}))
    old_eval = vla.eval_cache(tmp_path / "run", 100)
    old_eval.write_text(json.dumps({"successes": 7}))
    other_eval = vla.eval_cache(tmp_path / "other", 100)
    other_eval.write_text("{}")
    with pytest.raises(RuntimeError):  # `false` stands in for lerobot-train and fails
        vla.train_resumable(["false"], tmp_path / "run", 10, tmp_path / "log.txt")
    meta = json.loads((tmp_path / "run_train.json").read_text())
    assert meta["attempts"] == 1 and meta["seconds"] < 3000
    assert not old_eval.exists()
    assert other_eval.exists()  # another policy's evaluation is left alone


def test_precision_is_read_from_the_checkpoint(vla, tmp_path):
    out = tmp_path / "run"
    assert vla.mixed_precision(out) is None
    model = out / "checkpoints" / "last" / "pretrained_model"
    model.mkdir(parents=True)
    (model / "train_config.json").write_text(
        json.dumps({"accelerator": {"mixed_precision": "bf16"}})
    )
    assert vla.mixed_precision(out) == "bf16"


def test_finished_evaluation_is_read_back(vla, tmp_path):
    cache = tmp_path / "eval.json"
    cache.write_text(json.dumps({"successes": 7}))
    assert vla.evaluate_cached(tmp_path / "no-checkpoint", 100, None, cache) == {"successes": 7}


def test_logs_name_no_home_folder(vla, tmp_path):
    from pathlib import Path

    log = tmp_path / "log.txt"
    log.write_text(f"output_dir: {Path.home()}/x\n")
    vla.scrub_home(log)
    assert log.read_text() == "output_dir: ~/x\n"


# --- the comparison ---


def test_same_gpu_check(vla):
    assert vla.same_gpu({"a": {"gpu": "NVIDIA L4"}, "b": {"gpu": "NVIDIA L4"}})
    assert not vla.same_gpu({"a": {"gpu": "NVIDIA L4"}, "b": {"gpu": "NVIDIA A100"}})
    assert not vla.same_gpu({"a": {"gpu": None}})


def test_paired_test_known_values(stats):
    same = [True, False, True]
    assert stats.paired_success_test(same, same) == {"only_a": 0, "only_b": 0, "p_value": 1.0}
    # 10 starting positions where only the first policy succeeds: p = 2 / 2**10
    r = stats.paired_success_test([True] * 10 + [False] * 5, [False] * 15)
    assert (r["only_a"], r["only_b"]) == (10, 0)
    assert r["p_value"] == pytest.approx(2 / 1024)
    # an even split is no evidence either way
    assert stats.paired_success_test([True, False], [False, True])["p_value"] == 1.0
    # the test is symmetric
    a, b = [True, True, True, False, True], [False, False, True, True, False]
    assert stats.paired_success_test(a, b)["p_value"] == stats.paired_success_test(b, a)["p_value"]
    with pytest.raises(ValueError):
        stats.paired_success_test([True], [True, False])


# --- the instruction reaches the policy ---


class FakeConfig:
    type = "smolvla"
    n_obs_steps = 1


class FakePolicy:
    config = FakeConfig()

    def predict_action_chunk(self, batch):
        return torch.zeros(1, 50, 2)


def test_the_task_sentence_reaches_the_preprocessor(vla, policies):
    seen = []

    def pre(obs):
        seen.append(obs)
        return obs

    predict = policies.make_predict(FakePolicy(), pre, lambda chunk: chunk, task=vla.TASK)
    obs = {"pixels": np.zeros((96, 96, 3), dtype=np.uint8), "agent_pos": np.zeros(2, np.float32)}
    chunk = predict([obs])
    assert chunk.shape == (50, 2)
    assert seen[0]["task"] == ["Push the T-shaped block onto the T-shaped target."]
    assert seen[0]["observation.image"].shape == (1, 3, 96, 96)

    seen.clear()
    policies.make_predict(FakePolicy(), pre, lambda chunk: chunk)([obs])
    assert "task" not in seen[0]  # Tier 0's policies get exactly what they got before
