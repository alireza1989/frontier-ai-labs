"""Step 9: the ablations, the verdicts and the smoke run against a scripted server."""

import importlib
import json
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
    keep, why = s9.verdict(20.0, 10.0, None, 17.2)
    assert keep == "keep" and "not measured" in why
    keep, why = s9.verdict(20.0, 10.0, 3.3, 17.2)
    assert keep == "keep" and "inside the 17.2-point band (not measurable)" in why
    keep, why = s9.verdict(3.0, 10.0, 20.0, 17.2)  # the API effect never decides the verdict
    assert keep == "delete" and "outside that band" in why
    assert s9.verdict(-15.0, 10.0, None, 17.2)[0] == "delete"
    assert s9.verdict(5.0, 10.0, 0.0, 17.2)[0] == "delete"


def test_a_job_with_the_same_settings_as_another_is_dropped():
    s9 = step9()
    assert list(s9.ablations({"offload_over_chars": 8000}, [])) == ["full", "no_offload"]


def test_a_setting_step_9_cannot_take_out_is_an_error():
    s9 = step9()
    s9.check_covered({"offload_over_chars": 8000, "fixit_hints": True})
    with pytest.raises(SystemExit, match="done_check"):
        s9.check_covered({"done_check": "pytest"})


def test_the_open_models_band_follows_step_2s_rule():
    s9 = step9()
    # spread 10 points; the 95% half-width of three runs is wider, so it wins
    band = s9.band_points([0.50, 0.55, 0.60])
    assert band == pytest.approx(100 * 4.303 * 0.05 / 3**0.5)
    assert band > 10
    assert s9.band_points([0.5, 0.5, 0.5]) == pytest.approx(100 / 30)  # never below one task
    with pytest.raises(ValueError):
        s9.band_points([0.5])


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
    assert a["noise_band_open_points"] == pytest.approx(100 / 30)
    assert a["whole_harness_points"] == pytest.approx(40.0)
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
    assert "--enable-prompt-tokens-details" in cmd  # so cached tokens are reported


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
        [sys.executable, "-m", f"{CODE}.step9", "--smoke", "--harness", "v06"],
        cwd=LAB,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "no_hook_may_finish" in done.stdout and "bare" in done.stdout
    assert "step9-v06-full-3" in done.stdout and "-m openai/qwen3-coder" in done.stdout


def test_api_effects_prefer_the_searchs_own_one_feature_removals():
    s9 = step9()
    effects, band, source = s9.api_effects("v06")
    assert band == pytest.approx(17.2385, abs=1e-3)
    assert source["offload"].startswith("step 4")  # no search version took offloading out of v06
    for feature in ("compaction", "fixit_hints", "hook_SYSTEM_EXTRA"):
        assert source[feature].startswith("step 7: v06 and v09 against"), feature
    # v14 took out may_finish but also changed shape_output, so it is not a single-part test
    assert "hook_may_finish" not in source
    assert effects["compaction"] == pytest.approx(100 * ((0.7 + 2 / 3) / 2 - 0.6))


class FakeServer:
    def __init__(self, log):
        self.up, self.log, self.url, self.api_key = True, log, "http://x/v1", "k"

    def alive(self):
        return self.up

    def __exit__(self, *exc):
        self.log.append("stop")


def fake_job(folder, exceptions, finished=True):
    """A Harbor job folder: one trial per entry, None for a trial without an exception."""
    import json

    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    if finished:
        (folder / "result.json").write_text(
            json.dumps({"started_at": "2027-01-01T10:00:00", "finished_at": "2027-01-01T10:30:00"})
        )
    for i, exc in enumerate(exceptions):
        trial = folder / f"t{i}__x"
        trial.mkdir()
        result = {"task_name": f"t{i}", "trial_name": trial.name, "verifier_result": None}
        if exc:
            result["exception_info"] = {"exception_type": exc}
        (trial / "result.json").write_text(json.dumps(result))


@pytest.fixture
def jobs_dir(tmp_path, monkeypatch):
    s9 = step9()
    bench = importlib.import_module(f"{CODE}.bench")
    monkeypatch.setattr(bench, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(s9, "STATE", tmp_path / "state.json")
    calls = []
    monkeypatch.setattr(s9.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    return s9, tmp_path / "jobs", calls


def test_run_or_resume_skips_resumes_or_starts(jobs_dir):
    s9, jobs, calls = jobs_dir
    fake_job(jobs / "done", [None])
    fake_job(jobs / "cut", [None], finished=False)
    assert s9.run_or_resume("done", ["t"], Path("h.json"), {}) == "skip" and calls == []
    assert s9.run_or_resume("cut", ["t"], Path("h.json"), {}) == "resume"
    assert calls[-1][:3] == ["harbor", "jobs", "resume"]
    assert s9.run_or_resume("new", ["t"], Path("h.json"), {}) == "run"
    assert calls[-1][:2] == ["harbor", "run"]
    fake_job(jobs / "zeros", ["APIConnectionError", "APIConnectionError"])
    assert s9.run_or_resume("zeros", ["t"], Path("h.json"), {}) == "run"  # every trial failed
    assert not (jobs / "zeros").exists() and (jobs / "failed").exists()


def test_a_dead_server_is_restarted_and_server_errors_are_rerun(jobs_dir):
    s9, jobs, calls = jobs_dir
    log, servers = [], []

    def start():
        servers.append(FakeServer(log))
        return servers[-1]

    fake_job(jobs / "a", [None, "APIConnectionError"])  # finished, one trial lost to the server
    fake_job(jobs / "b", [None, None])
    state = s9.load_state("v06")
    plan = [("full", "a"), ("full", "b")]
    s9.run_plan("v06", plan, {"full": Path("h.json")}, ["t"], state, start)
    # job a: a server started, then restarted for each retry; the errors stay in this fake, so
    # it stops after MAX_RETRIES rounds; job b is done and clean, so it is skipped
    resumes = [c for c in calls if "-f" in c]
    assert len(resumes) == s9.MAX_RETRIES
    assert all(k in resumes[0] for k in s9.SERVER_ERRORS)
    assert state["retries"] == {"a": s9.MAX_RETRIES}
    assert len(servers) == 1 + s9.MAX_RETRIES and log.count("stop") == len(servers)
    saved = json.loads((jobs.parent / "state.json").read_text())["v06"]
    assert len(saved["server_starts_s"]) == len(servers)
    # run again: nothing left to do, so no server is started at all
    s9.run_plan("v06", plan, {"full": Path("h.json")}, ["t"], s9.load_state("v06"), start)
    assert len(servers) == 1 + s9.MAX_RETRIES


def test_a_server_that_died_between_jobs_is_replaced(jobs_dir):
    s9, jobs, calls = jobs_dir
    log, servers = [], []

    def start():
        servers.append(FakeServer(log))
        return servers[-1]

    class DiesAfterFirstJob:
        def __init__(self):
            self.n = 0

        def __call__(self, cmd, **kw):
            calls.append(cmd)
            servers[-1].up = False  # vLLM crashed during this job

    s9.subprocess.run = DiesAfterFirstJob()
    plan = [("full", "x"), ("full", "y")]
    s9.run_plan("v06", plan, {"full": Path("h.json")}, ["t"], s9.load_state("v06"), start)
    assert len(servers) == 2 and servers[0].up is False
    assert [c[c.index("--job-name") + 1] for c in calls] == ["x", "y"]


def test_gpu_hours_are_the_union_of_the_trials_times(jobs_dir):
    """A resumed job keeps its first started_at, so the job's own span would count the gap."""
    s9, jobs, _ = jobs_dir
    fake_job(jobs / "a", [None, None, None])
    times = [("10:00", "10:30"), ("10:20", "10:40"), ("12:00", "12:15")]  # overlap, then a gap
    for i, (start, end) in enumerate(times):
        path = jobs / "a" / f"t{i}__x" / "result.json"
        r = json.loads(path.read_text())
        r.update(started_at=f"2027-01-01T{start}:00Z", finished_at=f"2027-01-01T{end}:00Z")
        path.write_text(json.dumps(r))
    assert s9.job_hours(jobs / "a") == pytest.approx((40 + 15) / 60)
    assert s9.exceptions(jobs / "a") == {}
    assert s9.job_hours(jobs / "missing") is None


def test_a_loss_of_exactly_the_band_is_not_beyond_it():
    """Three identical full runs give the one-task floor; losing one task is equal to it, which
    rounding must not turn into a keep."""
    s9 = step9()
    full = [6 / 30] * 3
    band = s9.band_points(full)
    effect = 100 * (sum(full) / 3 - 5 / 30)  # 3.3333333333333384, one task
    assert effect > band  # the rounding the rule has to absorb
    assert s9.verdict(effect, band, None, 17.2)[0] == "delete"
    assert s9.verdict(-effect, band, None, 17.2)[0] == "delete"
    assert s9.verdict(100 * 2 / 30, band, None, 17.2)[0] == "keep"


def test_incomplete_jobs_make_their_verdicts_unknown():
    s9 = step9()
    row = {"input_tokens_per_task": 1000.0}
    jobs = {
        "full": [{**row, "pass_rate": 0.5}] * 3,
        "no_offload": [{**row, "pass_rate": 0.0}],
        "no_fixit_hints": [{**row, "pass_rate": 0.5}],
        "bare": [{**row, "pass_rate": 0.0}],
    }
    a = s9.analyse("b_offload", jobs, {"no_offload", "bare"})
    by = {f["feature"]: f["verdict"] for f in a["features"]}
    assert by == {"offload": "unknown", "fixit_hints": "delete"}
    assert a["whole_harness_points"] is None and a["delete"] == ["fixit_hints"]
    a = s9.analyse("b_offload", jobs, {"full"})
    assert {f["verdict"] for f in a["features"]} == {"unknown"}


def test_a_cut_state_file_or_trajectory_line_is_tolerated(jobs_dir):
    s9, jobs, _ = jobs_dir
    s9.STATE.write_text('{"v06": {"retries": {"a"')  # killed mid-write
    assert s9.load_state("v06") == {"server_starts_s": [], "retries": {}}
    s9.save_state("v06", {"server_starts_s": [1.0], "retries": {}})
    assert s9.load_state("v06")["server_starts_s"] == [1.0]
    log = jobs / "j" / "t0__x" / "agent" / "trajectory.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"event": "tool_result", "command": ""}\n{"event": "tool_res')
    assert s9.malformed_calls(jobs / "j") == 1


def test_the_trace_summary_counts_stops_time_outs_checks_and_compactions(jobs_dir):
    s9, jobs, _ = jobs_dir
    fake_job(jobs / "j", [None, "AgentTimeoutError", None])
    path = jobs / "j" / "t2__x" / "result.json"  # a trial whose agent ended the run itself
    r = json.loads(path.read_text())
    r["agent_result"] = {"metadata": {"stop_reason": "finished"}}
    path.write_text(json.dumps(r))
    events = [
        {"event": "tool_result", "exit_code": 124, "output": "timed out after 120 s"},
        {"event": "tool_result", "exit_code": 124, "output": ""},  # the agent's own `timeout`
        {"event": "tool_result", "exit_code": 124, "who": "explore", "output": ""},
        {"event": "finish_refused", "reason": "Before you finish, check your work once more."},
        {"event": "tool_result", "exit_code": 0, "output": "ok"},
        {"event": "finish_refused", "reason": "Your reply had no tool call"},
        {"event": "compacted"},
        {"event": "tool_result", "exit_code": 1, "output": 'service "main" is not running'},
    ]
    log = jobs / "j" / "t0__x" / "agent" / "trajectory.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("\n".join(json.dumps(e) for e in events) + '\n{"event": "compa')
    t = s9.trace_summary(jobs / "j")
    assert t["stop_reasons"] == {"unknown": 1, "harbor: AgentTimeoutError": 1, "finished": 1}
    assert t["commands_timed_out"] == 1  # not the agent's own timeout, not the explore helper's
    assert (t["requirement_checks"], t["finish_checks"], t["compactions"]) == (1, 1, 1)
    assert t["trials_with_container_stopped"] == 1
    assert t["commands_after_requirement_check"] == 1  # up to the next sent-back finish
