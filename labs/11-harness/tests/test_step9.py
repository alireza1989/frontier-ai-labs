"""Step 9: the ablations, the verdicts and the smoke run against a scripted server."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"
LAB = Path(__file__).resolve().parents[1]


def step9():
    return importlib.import_module(f"{CODE}.step9")


def test_one_ablation_per_feature_and_hook_plus_full_and_bare():
    s9 = step9()
    settings = {"offload_over_chars": 4000, "fixit_hints": True, "compaction_at": 0.3}
    out = s9.ablations(settings, ["may_finish"])
    assert set(out) == {
        "full",
        "no_offload",
        "no_fixit_hints",
        "no_compaction",
        "no_hook_may_finish",
        "bare",
    }
    assert out["full"] == settings
    assert "offload_over_chars" not in out["no_offload"] and out["no_offload"]["fixit_hints"]
    assert out["no_hook_may_finish"] == {**settings, "drop_hooks": ["may_finish"]}
    assert out["bare"] == {"drop_hooks": ["may_finish"]}


def test_a_feature_stays_only_if_removing_it_costs_more_than_the_band():
    s9 = step9()
    assert s9.verdict(20.0, 10.0, None, 17.2)[0] == "keep"
    keep, why = s9.verdict(20.0, 10.0, 3.3, 17.2)  # helps the open model, not the API model
    assert keep == "keep" and "props up the weaker model" in why
    keep, why = s9.verdict(3.0, 10.0, 20.0, 17.2)  # helped only the API model
    assert keep == "delete" and "only the API model" in why
    assert s9.verdict(-15.0, 10.0, None, 17.2)[0] == "delete"
    assert s9.verdict(5.0, 10.0, 0.0, 17.2)[0] == "delete"


def test_the_open_models_band_follows_step_2s_rule():
    s9 = step9()
    # spread 10 points; the 95% half-width of three runs is wider, so it wins
    band = s9.band_points([0.50, 0.55, 0.60])
    assert band == pytest.approx(100 * 4.303 * 0.05 / 3**0.5)
    assert band > 10


def test_the_analysis_compares_each_ablation_with_the_mean_of_the_full_runs():
    s9 = step9()
    row = {"input_tokens_per_task": 1000.0}
    jobs = {
        "full": [{**row, "pass_rate": r} for r in (0.5, 0.5, 0.5)],
        "no_offload": [{**row, "pass_rate": 0.2}],
        "no_fixit_hints": [{**row, "pass_rate": 0.5}],
        "bare": [{**row, "pass_rate": 0.1}],
    }
    a = s9.analyse("b_offload", jobs)
    by = {f["feature"]: f for f in a["features"]}
    assert a["noise_band_open_points"] == 0.0
    assert by["offload"]["effect_open_points"] == pytest.approx(30.0)
    assert by["offload"]["verdict"] == "keep"
    assert by["fixit_hints"]["verdict"] == "delete" and a["delete"] == ["fixit_hints"]


def test_each_job_has_its_own_name_and_the_full_harness_repeats():
    s9 = step9()
    names = s9.job_names("v03", ["full", "no_offload", "bare"], 3)
    assert [j for _, j in names] == [
        "step9-v03-full-1",
        "step9-v03-full-2",
        "step9-v03-full-3",
        "step9-v03-no_offload",
        "step9-v03-bare",
    ]


def test_the_server_command_keeps_lab_10s_settings():
    serve = importlib.import_module(f"{CODE}.serve")
    cmd = serve.command("KEY")
    joined = " ".join(cmd)
    assert "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8" in joined and "--revision" in cmd
    assert cmd[cmd.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert cmd[cmd.index("--max-model-len") + 1] == "131072"
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"


def test_a_dropped_hook_is_left_out_of_the_harness(tmp_path, monkeypatch):
    s9 = step9()
    build = importlib.import_module(f"{CODE}.harbor_agent").build
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    hooks_py = "SYSTEM_EXTRA = ' x'\ndef may_finish(agent, reply):\n    return None\n"
    assert s9.hook_names(hooks_py) == ["SYSTEM_EXTRA", "may_finish"]
    for name, settings in s9.ablations({"fixit_hints": True}, s9.hook_names(hooks_py)).items():
        harness = s9.write_harness(tmp_path / name, settings, hooks_py)
        _, cfg = build(settings, harness.parent, "qwen3-coder")
        kept = sorted(vars(cfg.hooks))
        if name == "bare":
            assert kept == [] and not cfg.fixit_hints
        elif name == "no_hook_may_finish":
            assert kept == ["SYSTEM_EXTRA"]
        elif name == "no_fixit_hints":
            assert kept == ["SYSTEM_EXTRA", "may_finish"] and not cfg.fixit_hints


def test_smoke_runs_every_ablation_against_the_scripted_server():
    """The whole path on a CPU: harness files, the client, hooks, the loop, the job names."""
    env = {**os.environ, "FLAB_CODE": CODE}
    done = subprocess.run(
        [sys.executable, "-m", f"{CODE}.step9", "--smoke", "--harness", "b_offload"],
        cwd=LAB,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "no_offload" in done.stdout and "bare" in done.stdout
    assert "step9-b_offload-full-3" in done.stdout and "-m openai/qwen3-coder" in done.stdout


def test_api_effects_prefer_the_searchs_own_one_feature_removals():
    s9 = step9()
    effects, band, source = s9.api_effects("v06")
    assert band == pytest.approx(17.2385, abs=1e-3)
    assert source["offload"].startswith("step 4")  # no search version took offloading out of v06
    for feature in ("compaction", "fixit_hints", "hook_may_finish", "hook_SYSTEM_EXTRA"):
        assert source[feature].startswith("step 7: v06 and v09 against"), feature
    assert effects["compaction"] == pytest.approx(100 * ((0.7 + 2 / 3) / 2 - 0.6))
