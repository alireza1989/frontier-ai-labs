"""The stage commands' wiring, the pre-registration rule and the runs.json record.

These run in the capstone's environment in seconds, with no network and no lab environment:
they check what the stages decide and write, not the labs' code they call (each lab tests its
own, and `./run.sh <stage> --small` runs the whole path).
"""

import copy
import json
import tomllib
from pathlib import Path

import dashboard
import pytest
from stages import common as c
from stages import inspect_stage, run, serve, train

pytestmark = pytest.mark.cpu


def filled() -> dict:
    """The configs with every PRE-REGISTER value written, as a reader would before a run."""
    cfgs = copy.deepcopy(c.load_configs())
    cfgs["model"]["model"]["revision"] = "0123abc"
    cfgs["model"]["baselines"]["api_model"] = "openai/some-model"
    d = cfgs["train"]["distill"]
    d.update(teacher="Qwen/Qwen3-8B", teacher_revision="b96", teacher_prompts=3000)
    d.update(traces=1500, min_traces=800)
    cfgs["train"]["grpo"].update(math_steps=100, sql_steps=100)
    cfgs["train"]["gate"]["max_drop_points"] = 3.0
    cfgs["serve"]["server"]["concurrency"] = 8
    cfgs["serve"]["speculative"].update(method="ngram", tokens=5)
    cfgs["serve"]["target"].update(ttft_ms_p50=500, tpot_ms_p50=20)
    cfgs["serve"]["cost"]["gpu_usd_per_hour"] = 6.59
    cfgs["run"]["suites"]["subset_size"] = 10
    cfgs["run"]["api"].update(price_in=0.1, price_out=0.5)
    return cfgs


# --- pre-registration ---------------------------------------------------------------------------


def test_the_committed_configs_leave_every_preregistered_value_unset():
    cfgs = c.load_configs()
    for stage in c.STAGES:
        assert c.missing_preregistered(cfgs, stage), stage
    assert len(c.missing_preregistered(cfgs, "train")) == len(c.PREREGISTERED["train"])


def test_filled_configs_may_start_every_stage():
    cfgs = filled()
    for stage in c.STAGES:
        assert c.missing_preregistered(cfgs, stage) == [], stage


@pytest.mark.parametrize("value", ["", 0, 0.0, None])
def test_empty_or_zero_counts_as_unset(value):
    cfgs = filled()
    cfgs["train"]["gate"]["max_drop_points"] = value
    assert c.missing_preregistered(cfgs, "train") == ["train.gate.max_drop_points is not set"]


def test_train_needs_min_traces_le_traces_le_teacher_prompts():
    cfgs = filled()
    cfgs["train"]["distill"]["traces"] = 4000
    assert any("min_traces <= traces" in p for p in c.missing_preregistered(cfgs, "train"))


def test_a_drafter_is_needed_unless_the_method_is_ngram():
    cfgs = filled()
    cfgs["serve"]["speculative"]["method"] = "eagle3"
    assert c.missing_preregistered(cfgs, "serve") == [
        "serve.speculative.drafter is not set (method eagle3)"
    ]
    cfgs["serve"]["speculative"].update(drafter="some/drafter", drafter_revision="r1")
    assert c.missing_preregistered(cfgs, "serve") == []
    cfgs["serve"]["speculative"]["method"] = "medusa"
    assert "must be one of" in c.missing_preregistered(cfgs, "serve")[0]


def test_refuse_full_exits_while_a_value_is_unset(monkeypatch, capsys):
    monkeypatch.setattr(c, "has_cuda", lambda: True)
    monkeypatch.setattr(c, "uncommitted_configs", lambda: False)
    with pytest.raises(SystemExit) as e:
        c.refuse_full(c.load_configs(), "serve")
    assert e.value.code == c.EXIT_NOT_READY
    assert "serve.target.ttft_ms_p50 is not set" in capsys.readouterr().err
    c.refuse_full(filled(), "serve")  # everything set: returns


def test_refuse_full_wants_the_values_committed_and_a_gpu(monkeypatch, capsys):
    monkeypatch.setattr(c, "has_cuda", lambda: True)
    monkeypatch.setattr(c, "uncommitted_configs", lambda: True)
    with pytest.raises(SystemExit):
        c.refuse_full(filled(), "train")
    assert "uncommitted" in capsys.readouterr().err
    monkeypatch.setattr(c, "uncommitted_configs", lambda: False)
    monkeypatch.setattr(c, "has_cuda", lambda: False)
    with pytest.raises(SystemExit):
        c.refuse_full(filled(), "train")
    c.refuse_full(filled(), "inspect", need_cuda=False)


@pytest.mark.parametrize("module", [train, serve, run, inspect_stage])
def test_every_stage_refuses_a_full_run_with_the_committed_configs(module, monkeypatch):
    monkeypatch.setattr(c, "has_cuda", lambda: True)
    with pytest.raises(SystemExit) as e:
        module.main([])
    assert e.value.code == c.EXIT_NOT_READY


# --- wiring -------------------------------------------------------------------------------------


def test_train_runs_the_labs_in_the_briefs_order_with_a_gate_after_each_checkpoint():
    parts = train.plan(c.Mode(True, "train"), c.load_configs())
    names = [p["name"] for p in parts]
    assert names == [
        "base",
        "distill",
        "gate_distill",
        "math_rl",
        "gate_math_rl",
        "sql_rl",
        "gate_sql_rl",
        "scoreboard_base",
        "scoreboard_trained",
    ]
    labs = {p["name"]: p["lab"] for p in parts}
    assert labs["distill"] == labs["math_rl"] == "08-thinking"
    assert labs["sql_rl"] == "09-rl" and labs["gate_sql_rl"] == "19-continual"
    assert labs["scoreboard_trained"] == "07-posttraining"
    gated = [p["gate"] for p in parts if "gate" in p]
    trained = [p["name"] for p in parts if p["name"] in ("distill", "math_rl", "sql_rl")]
    assert gated == trained
    assert next(p for p in parts if p["name"] == "sql_rl")["from"] == "math_rl"


def test_small_runs_use_the_labs_main_environments_and_full_runs_their_cuda_ones():
    small = train.plan(c.Mode(True, "train"), c.load_configs())
    full = train.plan(c.Mode(False, "train"), filled())
    assert {p["env"] for p in small} == {None}
    assert {p["env"] for p in full} == {"tier1"}
    assert "base" not in [p["name"] for p in full]  # the Hub model, not a tiny one


def test_every_driver_a_stage_names_exists():
    named = {p["driver"] for p in train.plan(c.Mode(True, "train"), c.load_configs())}
    named |= {"lab06_serve.py", "lab11_run.py", "lab20_inspect.py", "_spec.py"}
    for name in named:
        assert (c.DRIVERS / name).exists(), name


def test_the_capstone_settings_land_in_the_labs_own_keys():
    o8 = train.overrides_08(filled(), small=False)
    assert o8["models"]["base"] == "Qwen/Qwen3-4B-Base"
    assert o8["models"]["teacher"] == "Qwen/Qwen3-8B"
    assert o8["traces"] == {"teacher_prompts": 3000, "keep": 1500, "min_keep": 800}
    assert {r["steps"] for r in o8["runs"].values()} == {100}
    o9 = train.overrides_09(filled(), small=False)
    assert o9["train"]["layout"] == "colocate"  # one H100
    assert train.overrides_08(filled(), small=True) == train.overrides_09(filled(), True) == {}


def test_lab_config_merges_overrides_and_keeps_the_smoke_tables(tmp_path):
    path = c.lab_config("08-thinking", train.overrides_08(filled(), False), tmp_path / "x.toml")
    merged = tomllib.loads(path.read_text())
    original = tomllib.loads((c.LABS / "08-thinking" / "tier1.toml").read_text())
    assert merged["models"]["base"] == "Qwen/Qwen3-4B-Base"
    assert merged["smoke"] == original["smoke"]
    assert merged["sft"] == original["sft"]


def test_the_gate_limit_is_the_placeholder_only_in_small_runs():
    cfgs = filled()
    assert train.max_drop(cfgs, small=False) == 3.0
    assert train.max_drop(cfgs, small=True) == cfgs["train"]["small"]["max_drop_points"]


def test_serve_spec_takes_the_preregistered_target_in_a_full_run(monkeypatch):
    monkeypatch.setattr(c, "trained_model", lambda mode, planned=False: {"path": "m"})
    full = serve.spec(c.Mode(False, "serve"), filled())
    assert full["target"] == {"ttft_ms_p50": 500, "tpot_ms_p50": 20}
    assert full["concurrency"] == 8 and not full["placeholders"]
    small = serve.spec(c.Mode(True, "serve"), filled())
    assert small["placeholders"]


def test_the_stages_find_the_trained_model_in_the_train_result(tmp_path, monkeypatch):
    monkeypatch.setattr(c.Mode, "results", property(lambda self: tmp_path))
    mode = c.Mode(True, "serve")
    with pytest.raises(SystemExit):
        c.trained_model(mode)
    body = {"result": {"final_model": {"path": "capstone/outputs/x", "revision": None}}}
    (tmp_path / "train.json").write_text(json.dumps(body))
    assert c.trained_model(mode)["path"] == "capstone/outputs/x"


def test_small_and_full_runs_write_to_different_places():
    assert c.Mode(True, "run").results == c.ROOT / "outputs" / "small" / "results"
    assert c.Mode(False, "run").results == c.ROOT / "results"
    assert c.Mode(False, "run").runs_json == c.ROOT / "results" / "runs.json"


def test_result_files_name_no_absolute_path():
    inside = str(c.ROOT / "outputs" / "small" / "models" / "base")
    home = str(Path.home() / ".cache" / "huggingface")
    out = c.shown({"a": [inside, Path(home)], "b": 3})
    assert out == {"a": ["capstone/outputs/small/models/base", "~/.cache/huggingface"], "b": 3}


# --- the API baseline -----------------------------------------------------------------------------


def test_the_api_estimate_is_trials_times_tokens_times_prices():
    s = run.settings(c.Mode(False, "run"), filled())
    est = run.api_estimate(s)
    assert est["trials"] == 3 * 10 * 3  # three suites, ten tasks, three repeats
    t = est["tokens_per_trial"]
    assert est["usd"] == pytest.approx(est["trials"] * (t["input"] * 0.1 + t["output"] * 0.5) / 1e6)
    assert est["cap_usd"] == 5.0


def test_lab11s_tokens_per_trial_give_back_its_recorded_cost():
    t = run.tokens_per_trial()
    rung = json.loads((c.LABS / "11-harness/results/step4_ladder.json").read_text())
    cost = rung["result"]["ladder"]["b_offload"]["cost_per_task_usd"]
    p_in, p_out = run.LAB11_PRICES
    assert (t["input"] * p_in + t["output"] * p_out) / 1e6 == pytest.approx(cost)
    assert t["output"] > 0


def test_small_runs_skip_terminal_bench_and_use_placeholder_prices():
    s = run.settings(c.Mode(True, "run"), c.load_configs())
    assert s["suites"] == ["sql", "private"]
    assert s["repeats"] >= 2  # a noise band needs at least two attempts


def test_a_full_run_with_the_api_needs_yes(monkeypatch, capsys):
    cfgs = filled()
    monkeypatch.setattr(c, "load_configs", lambda: cfgs)
    monkeypatch.setattr(c, "refuse_full", lambda *a, **k: None)
    with pytest.raises(SystemExit) as e:
        run.main([])
    assert e.value.code == c.EXIT_NOT_READY
    out = capsys.readouterr().out
    assert "expected $" in out and "--yes" in out


def test_a_full_run_refuses_an_estimate_above_the_cap(monkeypatch, capsys):
    cfgs = filled()
    cfgs["run"]["api"]["price_in"] = 100.0  # an expensive model
    monkeypatch.setattr(c, "load_configs", lambda: cfgs)
    monkeypatch.setattr(c, "refuse_full", lambda *a, **k: None)
    with pytest.raises(SystemExit):
        run.main(["--yes"])
    assert "above the cap" in capsys.readouterr().out


# --- runs.json ----------------------------------------------------------------------------------


def rec(model, suite, task, attempt, reward=1.0):
    return {
        "model": model,
        "suite": suite,
        "task": task,
        "attempt": attempt,
        "reward": reward,
        "cost_usd": 0.01,
        "seconds": 2.0,
    }


def test_a_rerun_replaces_that_model_and_suite_only():
    old = [
        rec("base", "sql", "t1", 0, 0.0),
        rec("base", "private", "p1", 0),
        rec("api", "sql", "t1", 0),
    ]
    new = [rec("base", "sql", "t1", 0, 1.0), rec("base", "sql", "t1", 1, 1.0)]
    merged = c.merge_runs(old, new)
    assert [r for r in merged if (r["model"], r["suite"]) == ("base", "sql")] == new
    assert rec("base", "private", "p1", 0) in merged and rec("api", "sql", "t1", 0) in merged


@pytest.mark.parametrize("bad", [{"reward": 2.0}, {"cost_usd": -1.0}])
def test_a_bad_record_is_refused(bad):
    with pytest.raises(ValueError):
        c.merge_runs([], [rec("base", "sql", "t1", 0) | bad])
    broken = rec("base", "sql", "t1", 0)
    del broken["seconds"]
    with pytest.raises(ValueError):
        c.merge_runs([], [broken])


def test_update_runs_writes_what_the_dashboard_reads(tmp_path):
    path = tmp_path / "runs.json"
    c.update_runs(
        path, [rec("base", "sql", f"t{i}", a, float(i < 2)) for i in range(4) for a in (0, 1)]
    )
    c.update_runs(path, [rec("trained", "sql", f"t{i}", a, 1.0) for i in range(4) for a in (0, 1)])
    s = dashboard.summarise(json.loads(path.read_text()))
    assert s[("base", "sql")]["pass_rate"] == 0.5 and s[("trained", "sql")]["pass_rate"] == 1.0
    assert dashboard.beats(s, "sql") is True  # both bands are zero: identical attempts


def test_the_report_prints_the_model_card_numbers(tmp_path, capsys):
    c.update_runs(tmp_path / "runs.json", [rec("base", "sql", "t1", a) for a in (0, 1)])
    serve_result = {
        "mode": "small",
        "concurrency": 1,
        "target_placeholders": True,
        "served": {
            "ttft_ms_p50": 10.0,
            "tpot_ms_p50": 1.0,
            "target": {"ttft_ms_p50": 1000, "tpot_ms_p50": 50},
            "meets_target": True,
            "output_tokens_per_s": 500.0,
            "usd_per_million_output_tokens": 0.5,
        },
    }
    (tmp_path / "serve.json").write_text(json.dumps({"result": serve_result}))
    dashboard.main([str(tmp_path / "runs.json")])
    out = capsys.readouterr().out
    assert "For the model card" in out and "placeholder target" in out
