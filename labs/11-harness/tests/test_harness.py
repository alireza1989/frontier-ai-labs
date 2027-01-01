import importlib
import json
import os

import pytest

pytestmark = pytest.mark.cpu
CODE = os.environ.get("FLAB_CODE") or "solution"


def mod(name):
    return importlib.import_module(f"{CODE}.{name}")


def test_cache_hit_rate_is_cache_reads_over_all_input():
    m = mod("metrics")
    assert m.cache_hit_rate(750, 1000) == 0.75
    assert m.cache_hit_rate(0, 0) == 0.0


def test_cost_per_solved_divides_by_solved_not_attempted():
    m = mod("metrics")
    assert m.cost_per_solved([1.0, 1.0, 2.0], [True, False, False]) == 4.0
    assert m.cost_per_solved([1.0], [False]) is None


def test_read_job_and_summarise(tmp_path):
    m = mod("metrics")
    for i, (solved, cache) in enumerate([(1.0, 600), (0.0, 200)]):
        d = tmp_path / f"t{i}"
        d.mkdir()
        (d / "result.json").write_text(
            json.dumps(
                {
                    "task_name": f"task{i}",
                    "verifier_result": {"rewards": {"reward": solved}},
                    "agent_result": {
                        "n_input_tokens": 1000,
                        "n_cache_tokens": cache,
                        "n_output_tokens": 50,
                        "cost_usd": 0.5,
                        "metadata": {"steps": 10, "tool_calls": 8, "tool_errors": 2},
                    },
                }
            )
        )
    s = m.summarise(m.read_job(tmp_path))
    assert s["pass_rate"] == 0.5 and s["cache_hit_rate"] == pytest.approx(0.4)
    assert s["cost_per_solved_usd"] == pytest.approx(1.0) and s["tool_error_rate"] == pytest.approx(
        0.25
    )


def test_the_audit_counts_cost_that_harbor_did_not_record(tmp_path):
    s3 = mod("step3")
    (tmp_path / "result.json").write_text(json.dumps({"n_total_trials": 2}))
    for i, (reward, cost, error) in enumerate([(1.0, 0.5, None), (0.0, None, "RuntimeError")]):
        d = tmp_path / f"t{i}"
        (d / "agent").mkdir(parents=True)
        (d / "result.json").write_text(
            json.dumps(
                {
                    "task_name": f"bench/task{i}",
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_result": {"cost_usd": cost},
                    "exception_info": {"exception_type": error} if error else None,
                }
            )
        )
        replies = [{"event": "model_reply", "cost_usd": 0.25}, {"event": "tool_result"}] * 2
        (d / "agent" / "trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in replies))
    row = s3.audit_job(tmp_path)
    assert row["solved"] == 1 and row["errors"] == {"RuntimeError": ["task1"]}
    assert row["trials_with_no_recorded_usage"] == ["task1"]
    assert row["cost_usd_recorded_by_harbor"] == pytest.approx(0.5)
    assert row["cost_usd_from_agent_logs"] == pytest.approx(1.0)


def test_split_is_disjoint_and_fixed():
    s = mod("splits")
    names = [f"t{i:02d}" for i in range(89)]
    dev, sealed = s.split(names, 0, 60)
    assert len(dev) == len(sealed) == 30 and not set(dev) & set(sealed)
    assert (dev, sealed) == s.split(names, 0, 60)
    assert (dev, sealed) != s.split(names, 1, 60)


def test_the_ladder_adds_one_change_at_a_time():
    h = mod("harbor_agent")
    v = h.VARIANTS
    assert v["naive"] == {"naive_prompt": True}
    assert "naive_prompt" not in v["a_stable_prefix"]
    assert v["b_offload"].keys() - v["a_stable_prefix"].keys() == {"offload_over_chars"}
    assert v["c_todo"].keys() - v["b_offload"].keys() == {"recite_todo"}
    assert set(v["f_fixit_hints"]) >= set(v["e_explore"])


def test_a_naive_prompt_changes_every_turn_and_a_stable_one_does_not(loop, scripted, tmp_path):
    ctx = mod("context")
    stable = loop.Agent(scripted([]), loop.LocalShell(tmp_path), loop.Config())
    stable.messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "t"}]
    first = ctx.build_messages(stable)[0]
    stable.messages.append({"role": "assistant", "content": "a"})
    assert ctx.build_messages(stable)[0] == first  # the prefix is the same on every turn
    naive = loop.Agent(scripted([]), loop.LocalShell(tmp_path), loop.Config(naive_prompt=True))
    naive.messages = list(stable.messages[:2])
    one = ctx.build_messages(naive)[0]
    naive.messages.append({"role": "assistant", "content": "a"})
    assert ctx.build_messages(naive)[0] != one


def test_long_output_is_written_to_a_file(loop, scripted, tmp_path):
    shell = loop.LocalShell(tmp_path)
    cfg = loop.Config(offload_over_chars=100)
    model = scripted([["python3 -c \"print('x' * 5000)\""], "done"])
    agent = loop.Agent(model, shell, cfg)
    agent.run("t")
    tool_msg = [m for m in model.seen[-1] if m["role"] == "tool"][0]["content"]
    assert len(tool_msg) < 800 and "saved to /tmp/output_" in tool_msg
    path = tool_msg.split("saved to ")[1].split(";")[0]
    import os

    assert open(path).read().strip() == "x" * 5000  # the whole output is in the file
    os.remove(path)


def test_offload_does_not_claim_a_file_that_failed_to_save(loop, scripted):
    ctx = mod("context")

    class Failing:
        def run(self, command, timeout=120):
            return 1, "disk full"

    agent = loop.Agent(scripted([]), Failing(), loop.Config(offload_over_chars=10))
    call = loop.ToolCall("1", "cat big")
    out = ctx.shape_output(agent, call, 0, "y" * 1000)
    assert "saved to" not in out and "could not be saved" in out


def test_the_todo_note_is_in_the_system_prompt_and_stays_constant(loop, scripted, tmp_path):
    ctx = mod("context")
    agent = loop.Agent(scripted([]), loop.LocalShell(tmp_path), loop.Config(recite_todo=True))
    agent.messages = [{"role": "system", "content": "base"}, {"role": "user", "content": "t"}]
    first = ctx.system_prompt(agent)
    agent.messages.append({"role": "assistant", "content": "a"})
    assert "/tmp/todo.md" in first and ctx.system_prompt(agent) == first


def test_todo_list_is_the_last_message_of_the_request(loop, scripted, tmp_path):
    (tmp_path / "todo.md").write_text("- [ ] write the parser\n")
    shell = loop.LocalShell(tmp_path)
    ctx = mod("context")
    agent = loop.Agent(scripted([]), shell, loop.Config(recite_todo=True))
    agent.messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "t"}]
    # the real path is /tmp/todo.md; the fake shell below answers with the list instead
    shell.run("true")

    class Fake:
        def run(self, command, timeout=120):
            return 0, "- [ ] write the parser\n"

    agent.shell = Fake()
    msgs = ctx.build_messages(agent)
    assert msgs[-1]["role"] == "user" and "write the parser" in msgs[-1]["content"]
    assert len(agent.messages) == 2  # not stored in the history


def test_phase_end_triggers_compaction(loop, scripted, tmp_path):
    ctx = mod("context")
    agent = loop.Agent(scripted([]), loop.LocalShell(tmp_path), loop.Config(compact_at_phase=True))
    assert not ctx.phase_ended(agent)
    agent.last_command = ("pytest -q", 0)
    assert ctx.phase_ended(agent)
    agent.last_command = ("pytest -q", 1)
    assert not ctx.phase_ended(agent)
    agent.last_command = ("ls", 0)
    assert not ctx.phase_ended(agent)
    agent.last_command = ("grep pytest setup.cfg", 0)
    assert not ctx.phase_ended(agent)  # only a command that runs the tests ends a phase
    agent.last_command = ("pytest -q | tail -3", 0)
    assert not ctx.phase_ended(agent)  # the pipe hides pytest's own exit code


def test_read_only_shell_refuses_writes(loop, tmp_path):
    ctx = mod("context")
    assert ctx.is_read_only("ls -la && cat a.txt | grep x")
    assert not ctx.is_read_only("echo hi > a.txt")
    assert not ctx.is_read_only("cat a | tee b")
    assert not ctx.is_read_only("ls; rm a")
    assert not ctx.is_read_only("sed -i s/a/b/ f")
    for sneaky in [
        "cat $(touch /tmp/x)",
        "cat `touch /tmp/x`",
        "find . -delete",
        "find . -exec rm {} +",
        "sort -o f f",
        "rg --pre sh x",
        "tree -o f",
        "sed -n 'w out' f",
    ]:
        assert not ctx.is_read_only(sneaky), sneaky
    assert ctx.is_read_only("cat f 2>/dev/null") and ctx.is_read_only("grep '->' f")
    shell = ctx.ReadOnlyShell(loop.LocalShell(tmp_path))
    assert shell.run("touch x")[0] == 126 and not (tmp_path / "x").exists()


def test_explore_runs_a_read_only_sub_agent_and_returns_only_its_summary(loop, scripted, tmp_path):
    (tmp_path / "notes.txt").write_text("the answer is 7\n")
    model = scripted(
        [
            loop.Reply("", [loop.ToolCall("e1", "what is in notes.txt?", "explore")], 100, 10),
            loop.Reply("", [loop.ToolCall("e2", "cat notes.txt")], 100, 10),  # the sub-agent reads
            loop.Reply("It says 7.", [], 100, 10),  # the sub-agent's answer
            loop.Reply("done", [], 100, 10),
        ]
    )
    agent = loop.Agent(model, loop.LocalShell(tmp_path), loop.Config(explore_tool=True))
    agent.run("t")
    tool_results = [m["content"] for m in agent.messages if m["role"] == "tool"]
    assert tool_results[0].startswith("It says 7.")  # the summary, not the sub-agent's transcript
    assert not any("cat notes.txt" in str(m) for m in agent.messages)


def test_the_explore_helper_writes_its_replies_to_the_runs_log(loop, scripted, tmp_path):
    (tmp_path / "notes.txt").write_text("the answer is 7\n")
    model = scripted(
        [
            loop.Reply("", [loop.ToolCall("e1", "what is in notes.txt?", "explore")], 100, 10),
            loop.Reply("", [loop.ToolCall("e2", "cat notes.txt")], 100, 10),
            loop.Reply("It says 7.", [], 100, 10),
            loop.Reply("done", [], 100, 10),
        ]
    )
    log = tmp_path / "trajectory.jsonl"
    cfg = loop.Config(explore_tool=True)
    loop.Agent(model, loop.LocalShell(tmp_path), cfg, log_path=log).run("t")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    replies = [e["who"] for e in events if e["event"] == "model_reply"]
    assert replies == ["agent", "explore", "explore", "agent"]


def test_fixit_hints_are_added_to_errors():
    t = mod("tools")
    assert "ls" in t.hint_for("cat x", "cat: x: No such file or directory")
    assert t.hint_for("true", "all good") == ""


def test_code_style_access_is_smaller_than_loading_everything():
    t = mod("tools")
    many = [
        {
            "type": "function",
            "function": {
                "name": f"t{i}",
                "description": f"Does {i}. Long text " * 5,
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for i in range(40)
    ]
    index, defs = t.code_style_index(many)
    assert len(index) < t.definition_chars(many) / 3 and len(defs) == 40


def test_merging_tools_replaces_them_with_one():
    t = mod("tools")
    tools = [
        {"type": "function", "function": {"name": n, "description": "d", "parameters": {}}}
        for n in ("a", "b", "c")
    ]
    merged = t.merge_search_tools(tools, ["a", "b"], "ab", "one tool for a and b")
    assert [x["function"]["name"] for x in merged] == ["c", "ab"]


def test_skill_loads_only_on_request():
    s = mod("skills")
    from pathlib import Path

    found = s.discover(Path(__file__).resolve().parents[1] / "skills")
    assert "run-evals" in found
    index = s.index_text(found)
    assert "run-evals" in index and "Run this project's test suite" in index
    assert "Count passes and failures" not in index  # the body is not in the prompt
    loaded: list[str] = []
    load = s.make_loader(found, loaded)
    assert "Count passes" in load("run-evals") and loaded == ["run-evals"]
    assert "no skill named" in load("nope") and loaded == ["run-evals"]


def test_skill_front_matter_is_checked():
    s = mod("skills")
    with pytest.raises(ValueError):
        s.parse("no front matter")
    with pytest.raises(ValueError):
        s.parse("---\nname: x\n---\nbody")


def test_meta_search_folder_and_prompt(tmp_path):
    m = mod("meta")
    v0 = m.next_version(tmp_path)
    (v0 / "score.json").write_text(json.dumps({"pass_rate": 0.4, "cost_per_solved_usd": 1.2}))
    assert m.next_version(tmp_path).name == "v01"
    text = m.prompt_for_next(tmp_path, 7.5)
    assert "v00: pass_rate=0.4" in text and "v02/harness.json" in text and "7.5 points" in text


def test_overfit_compares_the_drop_with_the_band():
    m = mod("meta")
    assert m.overfit(0.50, 0.40, 5.0)["overfit"] is True
    assert m.overfit(0.50, 0.47, 5.0)["overfit"] is False
    assert m.overfit(0.40, 0.45, 5.0)["drop_points"] == pytest.approx(-5.0)


def test_step4_counts_a_gain_only_above_the_band():
    s4 = mod("step4")
    assert s4.counts(8.0, 5.0) and not s4.counts(5.0, 5.0) and not s4.counts(-3.0, 5.0)


def test_a_versions_hooks_change_the_prompt_the_output_and_the_finish(loop, scripted, tmp_path):
    m = mod("meta")
    folder = tmp_path / "v03"
    folder.mkdir()
    (folder / "hooks.py").write_text(
        "SYSTEM_EXTRA = ' Check your work.'\n"
        "def shape_output(agent, call, code, out):\n"
        "    return out.upper()\n"
        "def may_finish(agent, reply):\n"
        "    if reply.text == 'not yet':\n"
        "        return 'keep going'\n"
    )
    hooks = m.load_hooks(folder)
    model = scripted([["echo hi"], "not yet", "done"])
    agent = loop.Agent(model, loop.LocalShell(tmp_path), loop.Config(hooks=hooks))
    result = agent.run("task")
    assert result.finished and result.final_text == "done" and result.steps == 3
    assert model.seen[0][0]["content"].endswith("Check your work.")
    assert model.seen[0][0]["content"] == model.seen[2][0]["content"]  # the prefix stays stable
    assert any(msg["content"].startswith("HI") for msg in model.seen[1] if msg["role"] == "tool")
    assert {"role": "user", "content": "keep going"} in model.seen[2]
    assert m.load_hooks(tmp_path) is None  # no hooks.py: the plain harness


def test_scoring_saves_traces_and_the_best_version_wins_ties_on_cost(tmp_path):
    m = mod("meta")
    job = tmp_path / "job"
    for i, reward in enumerate([1.0, 0.0]):
        trial = job / f"task{i}__abc"
        (trial / "agent").mkdir(parents=True)
        (trial / "agent" / "trajectory.jsonl").write_text('{"event": "start"}\n')
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": f"task{i}",
                    "trial_name": trial.name,
                    "verifier_result": {"rewards": {"reward": reward}},
                    "agent_result": {"metadata": {"stop_reason": "finished", "steps": 3}},
                }
            )
        )
    search = tmp_path / "search"
    rows = m.save_traces(m.next_version(search), job)
    assert [r["solved"] for r in rows] == [True, False]
    assert (search / "v00" / "traces" / "task1.jsonl").exists()
    assert json.loads((search / "v00" / "tasks.json").read_text()) == rows
    for name, rate, cost in (("v00", 0.5, 0.04), ("v01", 0.6, 0.05), ("v02", 0.6, 0.03)):
        (search / name).mkdir(exist_ok=True)
        (search / name / "score.json").write_text(
            json.dumps({"pass_rate": rate, "cost_per_solved_usd_all_trials": cost})
        )
    assert m.best(search).name == "v02"
