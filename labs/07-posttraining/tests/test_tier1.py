"""Tier 1 on a CPU: the answer checks, the config rules, and every training stage on tiny models.

The GPU steps can't run here, but almost all of their code can: the reward and the answer
extraction, the course's checks (a parseable format after SFT, the same settings for every row of
the scoreboard, one tokenizer for teacher and student, a higher learning rate for LoRA), and the
five TRL trainers themselves, on tiny random models with made-up data (tiny.py), including a run
that is stopped and resumed. What is left for the GPU machine: vLLM (colocate mode and the
scoreboard's engine), lm-eval's IFEval checkers, the real models and datasets, and bf16.
"""

import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu


# --- answers ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so the answer is \\boxed{72}.", "72"),
        ("\\boxed{1} first, then \\boxed{ 2 }", "2"),  # the last box, stripped
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),  # nested braces
        ("\\boxed{\\sqrt{\\frac{3}{4}}} done", "\\sqrt{\\frac{3}{4}}"),
        ("no box here: 72", None),
        ("cut off \\boxed{\\frac{1}{2", None),  # unclosed
        ("\\boxed{}", None),  # empty
    ],
)
def test_extract_boxed(answers, text, expected):
    assert answers.extract_boxed(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,000", "1000"),
        ("$18", "18"),
        ("\\$5", "5"),
        ("18.00", "18"),
        ("-3.50", "-3.5"),
        ("5\\%", "5"),
        ("\\text{42}", "42"),
        ("x = 4", None),
        ("\\frac{1}{2}", None),
        ("four", None),
    ],
)
def test_normalize_number(answers, text, expected):
    assert answers.normalize_number(text) == expected


def test_gsm8k_correct_and_reward(answers):
    assert answers.gsm8k_correct("48 / 2 = 24, so \\boxed{1,024}", "1024")
    assert answers.gsm8k_correct("\\boxed{18.0}", "18")
    assert not answers.gsm8k_correct("\\boxed{17}", "18")
    assert not answers.gsm8k_correct("the answer is 18", "18")  # no box: the reward can't read it
    rewards = answers.gsm8k_reward(
        prompts=["p", "p", "p"],
        completions=["\\boxed{3}", "\\boxed{4}", "3"],
        answer=["3", "3", "3"],
        trainer_state=None,  # TRL passes extra keyword arguments; they must be accepted
    )
    assert rewards == [1.0, 0.0, 0.0]


def test_math_correct_uses_math_verify(answers):
    pytest.importorskip("math_verify")
    assert answers.math_correct("so \\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}")
    assert answers.math_correct("\\boxed{\\frac{2}{4}}", "\\frac{1}{2}")
    assert not answers.math_correct("\\boxed{2}", "\\frac{1}{2}")
    assert not answers.math_correct("one half", "\\frac{1}{2}")


def test_format_report_counts_what_the_reward_can_read(answers):
    """Step 4's check after SFT, on replies written by hand."""
    replies = ["so \\boxed{3}", "\\boxed{x+1}", "it is 3", "\\boxed{4} and more"]
    finish = ["stop", "stop", "length", "stop"]
    r = answers.format_report(replies, finish, ["3", "3", "3", "3"])
    assert r["n"] == 4
    assert r["parse_rate"] == 0.75
    assert r["number_rate"] == 0.5
    assert r["stopped_rate"] == 0.75
    assert r["reward_mean"] == 0.25


# --- prompts and data -------------------------------------------------------------------------


def test_prompt_is_one_user_turn_with_thinking_off(tier1_data):
    p = tier1_data.math_prompt("What is 2 + 2?")
    assert p == (
        "<|im_start|>user\nWhat is 2 + 2?\n"
        "Please reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_gsm8k_gold_is_the_number_after_the_marker(tier1_data):
    answer = "She sold 48/2 = <<48/2=24>>24 clips.\n#### 1,234"
    assert tier1_data.gsm8k_gold(answer) == "1234"


def test_data_is_built_once_and_then_read_from_disk(tier1_data, tmp_path):
    calls = []

    def build():
        calls.append(1)
        return [{"a": 1}, {"a": 2}]

    path = tmp_path / "rows.jsonl"
    first = tier1_data.cached(path, build)
    assert tier1_data.cached(path, build) == first == [{"a": 1}, {"a": 2}]
    assert len(calls) == 1


# --- the config's rules -----------------------------------------------------------------------


def test_committed_config_follows_the_rules(config):
    cfg = config.load()
    assert cfg["grpo_lora"]["lr"] > cfg["grpo"]["lr"]  # the step 7 check
    assert cfg["grpo_lora"]["steps"] == cfg["grpo"]["steps"]
    assert cfg["distill"]["max_completion_length"] == cfg["grpo"]["max_completion_length"]
    smoke = config.load(smoke=True)
    assert smoke["grpo"]["steps"] < cfg["grpo"]["steps"] and smoke["smoke"]


def test_config_refuses_lora_at_full_fine_tunings_learning_rate(config):
    cfg = config.load()
    cfg["grpo_lora"]["lr"] = cfg["grpo"]["lr"]
    with pytest.raises(ValueError, match="higher"):
        config.check(cfg)


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("grpo_lora", "steps", 7),
        ("grpo_lora", "temperature", 0.7),
        ("distill", "temperature", 0.7),
        ("grpo_lora", "weight_decay", 0.1),  # a setting only the LoRA run has
    ],
)
def test_config_refuses_runs_that_differ_in_more_than_the_method(config, section, key, value):
    cfg = config.load()
    cfg[section][key] = value
    with pytest.raises(ValueError):
        config.check(cfg)


# --- the step 6 check and the compute ratio ---------------------------------------------------


def test_clock_refuses_a_checkpoint_without_its_saved_time(train, tmp_path):
    assert train.Clock.resume(None).seconds == 0.0
    good = tmp_path / "checkpoint-50"
    good.mkdir()
    (good / train.Clock.FILE).write_text(json.dumps({"step": 50, "seconds": 123.5}))
    assert train.Clock.resume(str(good)).seconds == 123.5
    bad = tmp_path / "checkpoint-100"
    bad.mkdir()
    with pytest.raises(RuntimeError, match="checkpoint-100"):
        train.Clock.resume(str(bad))


def test_same_tokenizer(train, tiny):
    a, b = tiny.tokenizer(), tiny.tokenizer()
    assert train.same_tokenizer(a, b)
    b.add_tokens(["<extra_token>"])
    assert not train.same_tokenizer(a, b)


def test_hours_to_reach(scoreboard):
    curve = [(0.0, 0.40), (0.5, 0.55), (1.0, 0.62), (1.5, 0.60), (2.0, 0.65)]
    assert scoreboard.hours_to_reach(curve, 0.60) == 1.0
    assert scoreboard.hours_to_reach(curve, 0.65) == 2.0
    assert scoreboard.hours_to_reach(curve, 0.30) == 0.0
    assert scoreboard.hours_to_reach(curve, 0.70) is None


def test_wilson_interval(scoreboard):
    lo, hi = scoreboard.wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = scoreboard.wilson_interval(0, 20)  # stays inside [0, 1] at the edges
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.2


def test_scoreboard_refuses_rows_scored_differently(scoreboard):
    same = {"temperature": 0.0, "prompts_sha256": "abc"}
    evals = {
        "sft": {"gsm8k": {"settings": same}},
        "dpo": {"gsm8k": {"settings": dict(same)}, "ifeval": {"settings": {"x": 1}}},
    }
    scoreboard.check_same_settings(evals)  # same settings, and one row has an extra benchmark
    evals["dpo"]["gsm8k"]["settings"] = {**same, "temperature": 0.6}
    with pytest.raises(ValueError, match="gsm8k"):
        scoreboard.check_same_settings(evals)


# --- every stage on tiny models ---------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, config, train):
    """Run the five stages on tiny models. SFT is stopped after one step and resumed."""
    cfg = config.load(smoke=True)
    root = tmp_path_factory.mktemp("tier1")
    stopped = train.train_stage("sft", cfg, root, stop_after=1)
    records = {"sft_stopped": stopped}
    for stage in ("sft", "dpo", "grpo", "grpo_lora", "distill"):
        records[stage] = train.train_stage(stage, cfg, root)
    return cfg, root, records


def test_a_stopped_run_resumes_from_its_checkpoint(pipeline):
    cfg, root, rec = pipeline
    assert rec["sft_stopped"]["stopped_at"] == 1
    sft = rec["sft"]
    assert sft["resumed_from"] == "checkpoint-1"
    assert sft["global_step"] > 1
    # the clock carried over: the resumed record counts the first step's time too
    assert sft["train_seconds"] >= rec["sft_stopped"]["train_seconds"] > 0
    # the log comes back with the checkpoint: step 1 from the first process, once, then the rest
    steps = [e["step"] for e in sft["log_history"] if "loss" in e]
    assert steps == list(range(1, sft["global_step"] + 1))


def test_finished_stages_are_kept_and_not_rerun(pipeline, config, train):
    cfg, root, _ = pipeline
    for stage in config.STAGES:
        final = config.final_dir(root, stage)
        assert (final / "flab_stage.json").exists() and (final / "config.json").exists()
        assert not (config.stage_dir(root, stage) / "trainer").exists()  # checkpoints removed
    assert train.train_stage("dpo", cfg, root)["skipped"] is True


def test_sft_teaches_the_end_of_turn_token(pipeline, config):
    """Every later stage and the scoreboard stop replies at <|im_end|>; SFT must set it up."""
    from transformers import AutoTokenizer, GenerationConfig

    _, root, _ = pipeline
    final = config.final_dir(root, "sft")
    tok = AutoTokenizer.from_pretrained(final)
    assert tok.eos_token == "<|im_end|>"
    eos = GenerationConfig.from_pretrained(final).eos_token_id
    assert tok.convert_tokens_to_ids("<|im_end|>") in (eos if isinstance(eos, list) else [eos])


def test_models_are_saved_in_bf16(pipeline, config, train):
    _, root, _ = pipeline
    for folder in [config.final_dir(root, "grpo"), train.snapshots(root, "grpo")[0]["path"]]:
        data = json.loads((Path(folder) / "config.json").read_text())
        assert data.get("dtype", data.get("torch_dtype")) == "bfloat16"


def test_grpo_snapshots_record_growing_gpu_time(pipeline, train):
    cfg, root, rec = pipeline
    snaps = train.snapshots(root, "grpo")
    assert [s["step"] for s in snaps] == list(range(1, cfg["grpo"]["steps"] + 1))
    assert 0 < snaps[0]["train_seconds"] <= snaps[-1]["train_seconds"]
    assert snaps[-1]["train_seconds"] == pytest.approx(rec["grpo"]["train_seconds"])
    assert train.snapshots(root, "grpo_lora") == []  # snapshot_every = 0 for LoRA


def test_grpo_logs_the_reward_step_7_plots(pipeline):
    _, _, rec = pipeline
    for stage in ("grpo", "grpo_lora"):
        rewards = [e["reward"] for e in rec[stage]["log_history"] if "reward" in e]
        assert len(rewards) == rec[stage]["global_step"]
        assert all(0.0 <= r <= 1.0 for r in rewards)


def test_lora_is_merged_into_a_plain_model(pipeline, config):
    from safetensors import safe_open

    _, root, rec = pipeline
    assert rec["grpo_lora"]["trainer"] == "GRPOTrainer"
    final = config.final_dir(root, "grpo_lora")
    assert not (final / "adapter_config.json").exists()
    with safe_open(str(final / "model.safetensors"), "pt") as f:
        assert not [k for k in f.keys() if "lora" in k]


def test_distillation_trained_from_sft_with_the_teacher(pipeline):
    _, _, rec = pipeline
    d = rec["distill"]
    assert d["trainer"] == "DistillationTrainer"
    assert d["start"]["model"].endswith("sft/final")
    assert any("loss" in e for e in d["log_history"])


def test_evaluation_is_reused_and_the_table_adds_up_hours(pipeline, scoreboard, monkeypatch):
    cfg, root, rec = pipeline
    benchmarks = ("gsm8k",)
    for row in ("base", "sft", "dpo", "grpo"):
        scoreboard.evaluate(row, scoreboard.model_ref(row, cfg, root), cfg, root, benchmarks)

    def refuse(*args, **kwargs):
        raise AssertionError("a saved evaluation was generated again")

    monkeypatch.setattr(scoreboard, "make_generator", refuse)
    again = scoreboard.evaluate(
        "sft", scoreboard.model_ref("sft", cfg, root), cfg, root, benchmarks
    )
    assert again["gsm8k"]["summary"]["n"] == cfg["eval"]["gsm8k_n"]

    rows = ("base", "sft", "dpo", "grpo")
    lines = {line["stage"]: line for line in scoreboard.table(cfg, root, rows)}
    assert lines["base"]["cumulative_gpu_hours"] == 0.0
    expected = sum(rec[s]["gpu_hours"] for s in ("sft", "dpo", "grpo"))
    assert math.isclose(lines["grpo"]["cumulative_gpu_hours"], expected)
    assert 0.0 <= lines["grpo"]["gsm8k"] <= 1.0
