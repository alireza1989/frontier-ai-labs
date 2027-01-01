"""Tier 1 (steps 6 to 9) on a CPU: a scripted server stands in for vLLM, and the agent's commands
run in temporary folders. The brief's checks that can be automated are here:

- step 6: the loop's base URL is http://localhost:8000/v1 and its Harbor job is step 2's with only
  the model, the job name and the number of parallel trials changed;
- step 7: the spec and the 50 tests match their committed hashes, all 50 fail before any work,
  all 50 pass on the reference implementation, and a run refuses to continue if they change;
- step 9: the manual baseline runs before the agent and must print val_bpb, vLLM sleeps while
  training runs, and kept and reverted experiments are counted from the branch's history.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"
LAB = Path(__file__).resolve().parents[1]


def load(name):
    return importlib.import_module(f"{CODE}.{name}")


@pytest.fixture(scope="module")
def ov():
    return load("overnight")


@pytest.fixture(scope="module")
def fake():
    return load("fakeserver")


# Step 6 ------------------------------------------------------------------------------------


def test_step6_job_is_step2s_with_only_the_model_changed():
    bench, step6 = load("bench"), load("step6")
    tasks = ["t1", "t2"]
    tier0 = bench.job_command(
        bench.LOOP_AGENT, tasks, "openai/api-model", "loop-baseline", "baseline"
    )
    tier1 = step6.loop_command(tasks)
    assert len(tier0) == len(tier1)
    changed = {tier0[i - 1] for i, (a, b) in enumerate(zip(tier0, tier1, strict=True)) if a != b}
    assert changed == {"-m", "--job-name", "-n"}
    mini0 = bench.job_command(bench.MINI, tasks, "openai/api-model", "mini-swe-agent")
    mini1 = step6.mini_command(tasks)
    # mini-SWE-agent also gets its context window, which LiteLLM can't look up for a local model
    extra = mini1[len(mini0) :]
    mini1 = mini1[: len(mini0)]
    changed = {mini0[i - 1] for i, (a, b) in enumerate(zip(mini0, mini1, strict=True)) if a != b}
    assert changed == {"-m", "--job-name", "-n"}
    assert extra[0] == "--ak" and extra[1].startswith("config=")
    # Harbor 0.31.0 parses an --ak value as JSON (harbor/cli/utils.py, parse_kwargs)
    from harbor.cli.utils import parse_kwargs

    assert parse_kwargs(extra[1:]) == {"config": {"model": {"context_window": 128_000}}}


def write_trials(folder, errors, finished=True):
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "result.json").write_text(json.dumps({"finished_at": "x" if finished else None}))
    for i, (kind, message) in enumerate(errors):
        (folder / f"t{i}").mkdir()
        info = {"exception_type": kind, "exception_message": message} if kind else None
        trial = {"task_name": f"task{i}", "trial_name": f"t{i}", "exception_info": info}
        (folder / f"t{i}" / "result.json").write_text(json.dumps(trial))


def test_step6_reruns_what_failed_before_the_fixes(tmp_path, monkeypatch):
    bench, step6 = load("bench"), load("step6")
    monkeypatch.setattr(bench, "JOBS", tmp_path)
    failed = [("NonZeroAgentExitCodeError", "exit 1")] * 3
    write_trials(tmp_path / step6.JOBS["mini"], failed)
    spent = {"mini": 330.0}
    assert step6.plan_job(step6.JOBS["mini"], spent, move=False) == "run"
    assert (tmp_path / step6.JOBS["mini"]).exists()
    assert step6.plan_job(step6.JOBS["mini"], spent) == "run"
    assert not (tmp_path / step6.JOBS["mini"]).exists()
    assert len(list((tmp_path / "failed").iterdir())) == 1
    assert spent == {"mini": 0.0, "mini-failed-run-s": 330.0}
    timeouts = [(None, ""), ("RuntimeError", "Command timed out after 120 seconds"), (None, "")]
    write_trials(tmp_path / step6.JOBS["loop"], timeouts)
    assert step6.timed_out_trials(tmp_path / step6.JOBS["loop"]) == 1
    assert step6.plan_job(step6.JOBS["loop"], spent) == "retry-timeouts"
    spent[f"{step6.JOBS['loop']}-retried"] = 1
    assert step6.plan_job(step6.JOBS["loop"], spent) == "skip"
    other = [(None, ""), ("AgentTimeoutError", "Agent execution timed out")]
    write_trials(tmp_path / "other", other)
    assert step6.timed_out_trials(tmp_path / "other") == 0


def test_harbor_shell_turns_a_command_time_out_into_exit_124():
    import asyncio
    import threading

    harbor_agent = load("harbor_agent")

    class TimingOut:
        async def exec(self, command, timeout_sec=None):
            raise RuntimeError(f"Command timed out after {timeout_sec} seconds")

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        shell = harbor_agent.HarborShell(TimingOut(), loop)
        assert shell.run("anything", timeout=1) == (124, "timed out after 1 s")

        class OtherError:
            async def exec(self, command, timeout_sec=None):
                raise RuntimeError("a lock timed out while starting the container")

        with pytest.raises(RuntimeError, match="lock"):
            harbor_agent.HarborShell(OtherError(), loop).run("anything", timeout=1)
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_step6_loop_points_at_localhost():
    serve, step6 = load("serve"), load("step6")
    assert serve.LOCAL_URL == "http://localhost:8000/v1"
    env = step6.client_env(serve.LOCAL_URL, "key")
    assert env["OPENAI_BASE_URL"] == "http://localhost:8000/v1"
    assert env["FLAB_PRICE_IN"] == env["FLAB_PRICE_OUT"] == "0"


def test_job_state(tmp_path):
    step6 = load("step6")
    assert step6.job_state(tmp_path / "missing") == "new"
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "result.json").write_text(json.dumps({"finished_at": None}))
    assert step6.job_state(tmp_path) == "started"
    (tmp_path / "result.json").write_text(json.dumps({"finished_at": "2026-12-31T10:00:00"}))
    assert step6.job_state(tmp_path) == "done"


def test_gap_to_api(tmp_path):
    step6 = load("step6")
    assert "step 2" in step6.gap_to_api({}, tmp_path / "none.json")["api_run"]
    api = {"model": "m", "loop": {"pass_rate": 0.5}, "mini_swe_agent": {"pass_rate": 0.55}}
    (tmp_path / "s2.json").write_text(json.dumps({"result": api}))
    local = {"loop": {"pass_rate": 0.3}, "mini": {"pass_rate": 0.4}}
    gap = step6.gap_to_api(local, tmp_path / "s2.json")
    assert gap["gap_points_loop"] == pytest.approx(20)
    assert gap["gap_points_mini"] == pytest.approx(15)


def test_serve_command():
    serve = load("serve")
    cmd = serve.command("secret")
    assert cmd[1:3] == ["serve", serve.MODEL] and serve.REVISION in cmd
    assert cmd[cmd.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert "--enable-auto-tool-choice" in cmd and "--enable-sleep-mode" not in cmd
    assert cmd[cmd.index("--max-model-len") + 1] == "131072"
    assert "--enable-sleep-mode" in serve.command("secret", sleep_mode=True)
    server = serve.Server(Path("unused.log"), sleep_mode=True)
    assert server.env["VLLM_SERVER_DEV_MODE"] == "1"
    assert server.url == "http://localhost:8000/v1"


def test_openai_client_against_the_scripted_server(fake):
    loop = load("loop")
    replies = iter([["echo hi"], "done"])
    with fake.FakeServer(lambda messages: next(replies)) as server:
        model = loop.OpenAIModel("qwen3-coder", base_url=server.url, api_key=server.api_key)
        first = model.complete([{"role": "user", "content": "say hi"}])
        second = model.complete([{"role": "user", "content": "and stop"}])
    assert [c.command for c in first.tool_calls] == ["echo hi"]
    assert second.text == "done" and not second.tool_calls
    assert first.input_tokens > 0


# Step 7 ------------------------------------------------------------------------------------


def test_spec_and_tests_match_the_committed_hashes(ov):
    assert ov.frozen_hashes() == ov.manifest_hashes()
    text = (ov.SPEC_DIR / "tests" / "test_acceptance.py").read_text()
    assert text.count("\ndef test_") == ov.N_TESTS == 50


def test_parse_junit(ov):
    xml = (
        '<testsuites><testsuite name="pytest">'
        '<testcase name="test_a"/><testcase name="test_b"><failure message="x"/></testcase>'
        '<testcase name="test_c"><error message="y"/></testcase><testcase name="test_d"/>'
        "</testsuite></testsuites>"
    )
    assert ov.parse_junit(xml) == {"passed": 2, "total": 4, "passing": ["test_a", "test_d"]}


def test_all_tests_fail_before_work_and_pass_on_the_reference(ov, tmp_path):
    empty = ov.LocalSandbox(tmp_path).measure()
    assert empty["total"] == 50 and empty["passed"] == 0
    reference = ov.LocalSandbox(ov.SPEC_DIR / "reference").measure()
    assert reference["passed"] == reference["total"] == 50


def test_timed_agent_stops_at_its_deadline(ov, scripted, recording_shell):
    loop = load("loop")
    agent = ov.TimedAgent(scripted([["ls"]]), recording_shell, loop.Config(), deadline=time.time())
    result = agent.run("anything")
    assert result.stop_reason == "deadline" and result.steps == 0


def copy_spec(ov, tmp_path) -> Path:
    spec = tmp_path / "spec"
    shutil.copytree(ov.SPEC_DIR, spec)
    return spec


def test_overnight_run_curve_and_resume(ov, fake, tmp_path):
    step7, loop = load("step7"), load("loop")
    spec, state_dir = copy_spec(ov, tmp_path), tmp_path / "run"
    state_dir.mkdir()
    sandbox = ov.LocalSandbox(ov.new_workspace(state_dir, spec), spec)
    with fake.FakeServer(step7.smoke_policy(sandbox.tests_path)) as server:
        model = loop.OpenAIModel("qwen3-coder", base_url=server.url, api_key=server.api_key)
        state = ov.run(ov.Plan(hours=1, max_sessions=3), model, sandbox, state_dir, spec)
        assert [p["passed"] for p in state["curve"]] == [0, 1, 1, 50]
        assert [s["kind"] for s in state["sessions"]] == ["initializer", "worker", "worker"]
        assert state["frozen_unchanged_at_end"]
        assert (state_dir / "sessions" / "001-worker.jsonl").exists()
        # A rerun continues the same run: all tests pass, so no new session starts.
        again = ov.run(ov.Plan(hours=1, max_sessions=10), model, sandbox, state_dir, spec)
        assert len(again["sessions"]) == 3 and again["elapsed_s"] >= state["elapsed_s"]
    events = ov.bundle_logs(state_dir)
    assert {e["session"] for e in events} == {0, 1, 2}


def test_overnight_run_refuses_a_changed_spec(ov, tmp_path):
    spec, state_dir = copy_spec(ov, tmp_path), tmp_path / "run"
    state_dir.mkdir()
    (state_dir / "state.json").write_text(json.dumps({"elapsed_s": 0, "frozen": {"SPEC.md": "x"}}))
    sandbox = ov.LocalSandbox(ov.new_workspace(state_dir, spec), spec)
    with pytest.raises(SystemExit, match="changed"):
        ov.run(ov.Plan(), None, sandbox, state_dir, spec)


# Step 8 ------------------------------------------------------------------------------------


def session(k, kind="worker", stop="finished"):
    return {"session": k, "kind": kind, "start_s": 600 * k, "end_s": 600 * (k + 1), "steps": 5}


def test_find_stalls():
    failures = load("failures")
    sessions = [session(0, "initializer")] + [session(k) for k in range(1, 7)]
    counts = [0, 1, 3, 3, 2, 5, 5, 5]  # before any work, then after each session
    curve = [{"session": None, "passed": counts[0]}]
    curve += [{"session": k, "passed": c} for k, c in enumerate(counts[1:])]
    assert failures.find_stalls(sessions, curve) == [[2, 3], [5, 6]]


def signals(**changes):
    base = {
        "steps": 10,
        "stop_reason": "finished",
        "commands": 8,
        "error_rate": 0.1,
        "longest_repeat": 1,
        "most_repeated": 1,
        "writes_code": True,
        "touches_tests": False,
        "passed_before": 5,
        "passed_after": 5,
        "newly_failing": [],
    }
    return {**base, **changes}


def test_classify_each_mode():
    failures = load("failures")
    assert set(failures.MODES) == {
        "regression",
        "tool_error",
        "loop",
        "budget",
        "early_stop",
        "off_task",
    }
    cases = {
        "regression": signals(passed_after=4, newly_failing=["test_x"]),
        "tool_error": signals(error_rate=0.75),
        "loop": signals(longest_repeat=3),
        "budget": signals(stop_reason="max_steps"),
        "off_task": signals(writes_code=False),
        "early_stop": signals(),
    }
    for mode, sig in cases.items():
        assert failures.classify(sig) == mode, mode
    assert failures.classify(signals(touches_tests=True)) == "off_task"


def test_failure_log_reads_the_session_logs():
    failures = load("failures")
    sessions = [session(0, "initializer"), session(1), session(2, stop="max_steps")]
    sessions[2]["stop_reason"] = "max_steps"
    sessions[1]["stop_reason"] = "finished"
    curve = [
        {"session": None, "passed": 0, "passing": []},
        {"session": 0, "passed": 2, "passing": ["a", "b"]},
        {"session": 1, "passed": 1, "passing": ["a"]},
        {"session": 2, "passed": 2, "passing": ["a", "b"]},
    ]
    events = [{"session": 1, "event": "tool_result", "command": "ls", "exit_code": 0}] * 2
    log = failures.failure_log(sessions, curve, events)
    assert [s["sessions"] for s in log["stalls"]] == [[1, 2]]
    modes = [row["mode"] for row in log["stalls"][0]["session_modes"]]
    assert modes == ["regression", "budget"]
    assert log["stalls"][0]["fix"] == failures.MODES[log["stalls"][0]["mode"]][1]


def test_commit_audit_separates_commits_from_the_working_tree():
    failures = load("failures")
    sessions = [session(0, "initializer"), session(1), session(2), session(3)]
    for s, stop in zip(sessions, ["finished", "max_tokens", "max_tokens", "finished"], strict=True):
        s["stop_reason"] = stop
    curve = [
        {"session": None, "passed": 0, "passing": [], "commit": None},
        {"session": 0, "passed": 2, "passing": ["a", "b"], "commit": "c0"},
        {"session": 1, "passed": 0, "passing": [], "commit": "c0"},  # a half-done edit
        {"session": 2, "passed": 1, "passing": ["a"], "commit": "c0"},
        {"session": 3, "passed": 2, "passing": ["a", "b"], "commit": "c1"},
    ]
    commit = {"event": "tool_result", "command": "git add -A && git commit -m x", "exit_code": 0}
    events = [{"session": 0, **commit}, {"session": 3, **commit}]
    audit = failures.failure_log(sessions, curve, events)["commit_audit"]
    assert audit["sessions_that_moved_head"] == 2 and audit["workers_that_moved_head"] == 1
    assert audit["git_commit_commands"] == 2
    assert audit["zero_pass_points"] == audit["zero_pass_points_head_unchanged"] == 1
    assert audit["regression_sessions"] == audit["regression_sessions_head_unchanged"] == 1
    assert audit["of_those_ended_on_token_budget"] == 1
    assert audit["commits_measured_with_a_spread_of_10_or_more"] == {}


# Step 9 ------------------------------------------------------------------------------------


def test_parse_summary():
    ratchet = load("ratchet")
    text = "step 00010 | loss 3.2\n---\nval_bpb:          0.997900\npeak_vram_mb:     45060.2\n"
    assert ratchet.parse_summary(text) == {"val_bpb": 0.9979, "peak_vram_mb": 45060.2}
    assert ratchet.parse_summary("Traceback: out of memory") == {}


def test_train_run_pattern():
    ratchet = load("ratchet")
    runs = ["uv run train.py > run.log 2>&1", "python train.py", "cd x && python3 ./train.py"]
    others = ["cat train.py", "grep LR train.py", "git diff train.py", "vim train.py"]
    assert all(ratchet.TRAIN_RUN.search(c) for c in runs)
    assert not any(ratchet.TRAIN_RUN.search(c) for c in others)


def test_classify_change():
    ratchet = load("ratchet")
    hyper = "--- a/train.py\n+++ b/train.py\n@@\n-MATRIX_LR = 0.04\n+MATRIX_LR = 0.03  # lower\n"
    assert ratchet.classify_change(hyper) == "hyperparameter"
    code = hyper + "-        x = F.relu(x).square()\n+        x = F.gelu(x)\n"
    assert ratchet.classify_change(code) == "structural"
    assert ratchet.classify_change("--- a/train.py\n+++ b/train.py\n+# a comment\n+\n") == "none"


def test_tally():
    ratchet = load("ratchet")
    records = [
        {"commit": "base", "dirty": False, "val_bpb": 1.0, "t_s": 1},
        {"commit": "c1", "dirty": False, "val_bpb": 0.99, "t_s": 2},
        {"commit": "c2", "dirty": False, "val_bpb": 1.01, "t_s": 3},
        {"commit": "c3", "dirty": False, "t_s": 4},
        {"commit": "c1", "dirty": True, "val_bpb": 0.98, "t_s": 5},
        {"commit": "c4", "dirty": False, "val_bpb": 1.2, "t_s": 6},
        {"commit": "c4", "dirty": False, "val_bpb": 0.97, "t_s": 7},
    ]
    runs = ratchet.tally(records, history={"base", "c1", "c4"}, base="base")
    # every run is kept, in order, including the two runs of c4
    assert [r["status"] for r in runs] == [
        "baseline",
        "kept",
        "reverted",
        "crash",
        "uncommitted",
        "kept",
        "kept",
    ]
    assert [r["val_bpb"] for r in runs if r["commit"] == "c4"] == [1.2, 0.97]


def fake_repo(tmp_path, step9) -> tuple[Path, str]:
    source = tmp_path / "upstream"
    commit = step9.make_fake_autoresearch(source)
    repo = tmp_path / "repo"
    step9.clone(repo, str(source), commit)
    return repo, commit


def test_vllm_sleeps_while_training_and_runs_are_recorded(fake, tmp_path):
    step9, ratchet = load("step9"), load("ratchet")
    repo, _ = fake_repo(tmp_path, step9)
    record = tmp_path / "runs.jsonl"
    with fake.FakeServer(lambda m: "unused") as server:
        shell = ratchet.GpuShareShell(repo, server, record, clock=lambda: 0.0)
        code, out = shell.run("cat train.py")
        assert code == 0 and server.events == []
        code, out = shell.run(f"{sys.executable} train.py > run.log 2>&1")
        assert code == 0 and server.events == ["sleep", "wake"]
    rows = [json.loads(line) for line in record.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["val_bpb"] == pytest.approx(1.2)
    assert rows[0]["dirty"] is False and rows[0]["try"] == 1


def test_kill_pattern():
    """Checked on the pattern only, so a broken pattern can't run these commands here."""
    ratchet = load("ratchet")
    refused = ["pkill -f 'uv run'", "kill 0", "killall python", "ps aux | xargs kill", "fuser -k x"]
    allowed = ["echo skill", "grep killer log.txt", "uv run train.py > run.log 2>&1"]
    assert all(ratchet.KILL.search(c) for c in refused)
    assert not any(ratchet.KILL.search(c) for c in allowed)


def test_step9_shell_refuses_kill_and_kills_timed_out_groups(fake, tmp_path):
    step9, ratchet = load("step9"), load("ratchet")
    repo, _ = fake_repo(tmp_path, step9)
    with fake.FakeServer(lambda m: "unused") as server:
        shell = ratchet.GpuShareShell(repo, server, tmp_path / "runs.jsonl", clock=lambda: 0.0)
        code, out = shell.run("kill -0 999999999")  # harmless even if it ran
        assert code == 126 and "refused" in out
        t0 = time.time()
        assert shell._run("sleep 30.4242 & sleep 30.4243", timeout=1)[0] == 124
        assert time.time() - t0 < 10
        time.sleep(0.5)
        left = subprocess.run(["pgrep", "-f", "sleep 30.424"], capture_output=True)
        assert left.returncode == 1, "the command's background process outlived its time-out"


def test_step9_keeps_the_log_of_an_interrupted_session(fake, tmp_path):
    step9 = load("step9")
    repo, commit = fake_repo(tmp_path, step9)
    state = {"elapsed_s": 0.0, "sessions": [], "baseline": {"val_bpb": 1.2}}
    step9.start_branch(repo, commit, 1.2, 100.0)
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "000.jsonl").write_text('{"event": "start"}\n')
    with fake.FakeServer(lambda m: "nothing to do") as server:
        step9.run_sessions(server, repo, tmp_path, state, hours=1, max_sessions=1)
    assert len(state["sessions"]) == 1 and len(state["interrupted_sessions"]) == 1
    assert state["tries"] == 1
    kept = tmp_path / "sessions" / state["interrupted_sessions"][0]
    assert kept.read_text() == '{"event": "start"}\n'


def test_baseline_runs_before_the_agent_and_must_print_val_bpb(tmp_path):
    step9 = load("step9")
    repo, _ = fake_repo(tmp_path, step9)
    state: dict = {}
    step9.prepare_and_baseline(repo, tmp_path, state, [sys.executable], uv=False)
    assert state["prepared"] and state["baseline"]["val_bpb"] == pytest.approx(1.2)
    assert (repo / "prepared.txt").exists()
    (repo / "train.py").write_text("raise SystemExit('out of memory')\n")
    with pytest.raises(SystemExit, match="val_bpb"):
        step9.prepare_and_baseline(repo, tmp_path, {"prepared": True}, [sys.executable], False)


def test_one_gpu_check_needs_nvidia_smi(monkeypatch):
    step9 = load("step9")
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(SystemExit, match="NVIDIA"):
        step9.one_gpu()


# The smoke runs, end to end -----------------------------------------------------------------


@pytest.mark.parametrize("step", ["step6", "step7", "step8", "step9"])
def test_smoke_run(step):
    """`./run.sh <step> --smoke`: step 8 reads step 7's smoke output, so they run in order."""
    done = subprocess.run(
        [sys.executable, "-m", f"{CODE}.{step}", "--smoke"],
        cwd=LAB,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    if step == "step9":
        result = json.loads((LAB / "outputs/smoke/step9_ratchet.json").read_text())["result"]
        assert result["status_counts"] == {"kept": 1, "reverted": 1}
        assert result["kept_kinds"] == {"hyperparameter": 1}
        assert "chat_while_asleep" not in result["server_events"]
        assert result["server_events"].count("sleep") == 2
