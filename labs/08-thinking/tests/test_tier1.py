"""Tier 1 on a CPU: the rewards, pass@k, the config rules, and every training stage on tiny models.

The GPU steps can't run here, but most of their code can: the reward functions and the brief's
check on hand-made answers, the self-check counter, the unbiased pass@k estimator, the rules that
keep step 9's and step 11's comparisons fair, and TRL's GRPO and SFT trainers themselves on tiny
random models (tiny.py), including a run that is stopped and resumed, the rollout record step 8
plots, the evaluation cache and the Harbor task set's verifier. What is left for the GPU machine:
vLLM (colocate mode, the offline engine and the server), Docker and Harbor, the real models and
datasets, and bf16.
"""

import itertools
import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu

CD = json.dumps({"nums": [3, 5, 7], "target": 22})


# --- rewards ------------------------------------------------------------------------------------


def test_reward_agrees_with_hand_made_answers(step7):
    """The brief's check: test the reward on hand-made answers (step 7 refuses to train if not)."""
    check = step7.reward_check()
    assert check["passed"], check["wrong"]
    assert len(check["cases"]) >= 10


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("3 * 5 + 7", True),
        ("(5 * 3) + 7 = 22", True),
        ("7 + 5 * 3", True),
        ("3 * 5 + 7 = 23", False),  # wrong right-hand side
        ("3 * 7 + 5", False),  # 26
        ("5 * 5 - 3", False),  # 5 twice, 7 unused
        ("3 * 5", False),  # 7 unused
        ("3 * 5 + 7 + 0", False),  # 0 is not given
        ("3 ** 5 + 7", False),  # no powers
        ("__import__('os').system('ls')", False),
        ("22", False),
        ("", False),
        (None, False),
        ("(3 + 5) / (7 - 7)", False),  # 7 twice, and division by zero
    ],
)
def test_countdown_correct(tasks, answer, expected):
    assert tasks.countdown_correct(answer, [3, 5, 7], 22) is expected


def test_countdown_numbers_are_a_multiset(tasks):
    assert tasks.countdown_correct("3 * 3 + 5", [3, 3, 5], 14)
    assert not tasks.countdown_correct("3 * 5 - 1", [3, 3, 5], 14)
    assert tasks.countdown_correct("8 / (3 - 8 / 3)", [8, 3, 8, 3], 24)  # fractions on the way


@pytest.mark.parametrize(
    "reply, expected",
    [
        (" 3 + 4 = 7 </think> <answer> 7 </answer>", True),
        (" 3 + 4 = 7 </think>\n<answer>7</answer>\n", True),
        (" </think> <answer> 7 </answer>", False),  # no reasoning
        (" a </think> <answer> 7 </answer> more text", False),
        (" a </think> <answer> 7 </answer> <answer> 8 </answer>", False),
        (" a </think> <answer>  </answer>", False),  # empty answer
        (" a <think> b </think> <answer> 7 </answer>", False),
        (" a </think> b </think> <answer> 7 </answer>", False),
        (" just text 7", False),
    ],
)
def test_format_ok(tasks, reply, expected):
    assert tasks.format_ok(reply) is expected


def test_extract_tagged_takes_the_last_block_and_its_box(tasks):
    assert tasks.extract_tagged("<answer> 3 </answer> then <answer> 4 </answer>") == "4"
    assert tasks.extract_tagged("<answer> so \\boxed{\\frac{1}{2}} </answer>") == "\\frac{1}{2}"
    assert tasks.extract_tagged("<answer>   </answer>") is None
    assert tasks.extract_tagged("<answer> 4") is None  # never closed


def test_math_reward_uses_the_tier0_verifier(tasks):
    rewards = tasks.correctness_reward(
        prompts=["p"] * 4,
        completions=[
            " x </think> <answer> 0.5 </answer>",
            " x </think> <answer> \\frac{1}{2} </answer>",
            " x </think> <answer> 1/3 </answer>",
            " the answer is 1/2",  # no tags: the reward can't read it
        ],
        task=["gsm8k"] * 4,
        gold=["1/2"] * 4,
        trainer_state=None,  # TRL passes extra keyword arguments; they must be accepted
    )
    assert rewards == [1.0, 1.0, 0.0, 0.0]


def test_prompts_end_inside_the_thinking(tasks):
    p = tasks.math_prompt("What is 2 + 2?")
    assert p.endswith("User: What is 2 + 2?" + tasks.MATH_SUFFIX + "\nAssistant: <think>")
    assert p.startswith("A conversation between User and Assistant.")
    assert "Using the numbers [3, 5, 7]" in tasks.countdown_prompt([3, 5, 7], 22)


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("3 + 4 = 7. Wait, that's wrong.", True),
        ("Let me verify: 7 - 4 = 3.", True),
        ("let's double-check the sum", True),
        ("Recheck the last line.", True),
        ("After verifying, it is 7.", True),
        ("3 + 4 = 7, so the answer is 7.", False),
        ("The waiter brought 7 plates.", False),  # "wait" inside another word doesn't count
    ],
)
def test_self_checks(tasks, reply, expected):
    assert tasks.has_self_check(reply) is expected


# --- pass@k and the verdict -----------------------------------------------------------------------


def brute_force_pass_at_k(n, c, k):
    """The share of all k-subsets of n samples (c right) that contain a right one."""
    flags = [True] * c + [False] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    return sum(any(flags[i] for i in s) for s in subsets) / len(subsets)


@pytest.mark.parametrize(
    "n, c, k", [(5, 0, 1), (5, 1, 1), (5, 2, 3), (6, 3, 2), (6, 5, 6), (7, 1, 7)]
)
def test_pass_at_k_is_the_unbiased_estimator(metrics, n, c, k):
    assert math.isclose(metrics.pass_at_k(n, c, k), brute_force_pass_at_k(n, c, k))


def test_pass_at_k_edges(metrics):
    assert metrics.pass_at_k(64, 0, 64) == 0.0
    assert metrics.pass_at_k(64, 1, 64) == 1.0  # with k = n, any right sample counts
    assert math.isclose(metrics.pass_at_k(64, 16, 1), 0.25)  # pass@1 is the share right
    with pytest.raises(ValueError):
        metrics.pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        metrics.pass_at_k(4, 1, 5)


def test_pass_curve_never_falls(metrics):
    counts = [0, 1, 3, 10, 64, 32]
    curve = metrics.pass_curve(counts, 64, list(range(1, 65)))
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(curve))
    assert math.isclose(curve[-1], 5 / 6)


def test_bootstrap_and_verdict(metrics):
    same = [3, 0, 64, 10]
    d = metrics.bootstrap_diff(same, same, 64, 1)
    assert d == (0.0, 0.0, 0.0)
    assert "don't show" in metrics.verdict(d, d, 64)
    up, flat, down = (0.1, 0.05, 0.15), (0.0, -0.02, 0.02), (-0.1, -0.15, -0.05)
    assert metrics.verdict(up, flat, 64).startswith("RL sharpened")
    assert metrics.verdict(up, down, 64).startswith("RL sharpened")
    assert metrics.verdict(up, up, 64).startswith("RL expanded")
    assert metrics.verdict(flat, down, 64).startswith("RL lost coverage")
    # a sharpening model: right more often where it already was, never right anywhere new
    base, rl = [8] * 50 + [0] * 50, [40] * 50 + [0] * 50
    d1, d64 = metrics.bootstrap_diff(base, rl, 64, 1), metrics.bootstrap_diff(base, rl, 64, 64)
    assert metrics.verdict(d1, d64, 64).startswith("RL sharpened")


def test_majority_vote_groups_equivalent_answers(metrics):
    assert metrics.majority_correct(["0.5", "3", "1/2", None], "1/2")
    assert not metrics.majority_correct(["3", "3", "1/2"], "1/2")


def test_rollouts_keep_the_last_record_of_a_repeated_step(metrics):
    lines = [{"step": 0, "x": 1}, {"step": 4, "x": 2}, {"step": 4, "x": 3}, {"step": 8, "x": 4}]
    assert [r["x"] for r in metrics.dedupe_rollouts(lines)] == [1, 3, 4]


def test_samples_are_saved_at_the_first_rollout_and_every_50_steps(train):
    saved = [s for s in range(0, 200, 4) if train.crosses(s, 4, 50)]
    assert saved == [0, 48, 96, 148, 196]


# --- the config's rules ---------------------------------------------------------------------------


def test_committed_config_follows_the_rules(tier1_config):
    cfg = tier1_config.load()
    rl, fixed, d_rl = (cfg["runs"][n] for n in ("gsm8k", "gsm8k_fixed", "distill_rl"))
    assert {k for k in rl if rl[k] != fixed[k]} - tier1_config.BOOKKEEPING == tier1_config.FIXES
    assert (fixed["loss_type"], fixed["scale_rewards"], fixed["epsilon_high"]) == (
        "dr_grpo",
        "none",
        0.28,
    )
    assert d_rl["steps"] == 100 and d_rl["start"] == "distill"  # the brief's 100 steps
    assert d_rl["steps"] in rl["snapshot_steps"]
    assert cfg["eval"]["samples"] >= 64  # step 10's check
    assert tier1_config.load(smoke=True)["smoke"]


@pytest.mark.parametrize(
    "run, key, value",
    [
        ("gsm8k_fixed", "lr", 1e-5),
        ("gsm8k_fixed", "temperature", 0.7),
        ("distill_rl", "loss_type", "dr_grpo"),
        ("distill_rl", "generations", 4),
        ("distill_rl", "start", "base"),
        ("countdown", "save_steps", 3),  # not a multiple of updates_per_rollout
    ],
)
def test_config_refuses_unfair_comparisons(tier1_config, run, key, value):
    cfg = tier1_config.load()
    cfg["runs"][run][key] = value
    with pytest.raises(ValueError):
        tier1_config.check(cfg)


def test_config_needs_a_snapshot_for_step_11(tier1_config):
    cfg = tier1_config.load()
    cfg["runs"]["gsm8k"]["snapshot_steps"] = []
    with pytest.raises(ValueError, match="snapshot"):
        tier1_config.check(cfg)


def test_grpo_reuses_each_rollout_for_several_updates(tier1_config, train, tmp_path):
    """Clip-higher only acts when a rollout feeds more than one optimizer step: TRL then keeps the
    rollout's log-probabilities (grpo_trainer.py: gradient_accumulation_steps % generate_every)."""
    cfg = tier1_config.load(smoke=True)
    run = cfg["runs"]["gsm8k_fixed"]
    args = train.grpo_args(run, cfg, tmp_path)
    assert args.generation_batch_size == run["prompts_per_rollout"] * run["generations"]
    assert (
        args.steps_per_generation == args.gradient_accumulation_steps * run["updates_per_rollout"]
    )
    assert args.gradient_accumulation_steps % args.steps_per_generation != 0
    assert (args.loss_type, args.scale_rewards, args.epsilon_high) == ("dr_grpo", "none", 0.28)


# --- step 11's traces -----------------------------------------------------------------------------


def test_teacher_replies_are_filtered(traces, tasks):
    questions = [{"question": f"q{i}", "gold": "7"} for i in range(5)]
    replies = [
        "<think>\n3 + 4 = 7\n</think>\n\nSo \\boxed{7}.",  # kept
        "<think>\n3 + 4 = 7 and on and on",  # thinking never closed
        "<think>\nok\n</think>\nIt is 7.",  # no box
        "<think>\nok\n</think>\n\\boxed{8}",  # wrong
        "<think>\n" + "long " * 50 + "\n</think>\n\\boxed{7}",  # too long
    ]
    rows, report = traces.filter_teacher(questions, replies, lambda t: len(t.split()), 20)
    assert report == {"replies": 5, "closed": 4, "boxed": 3, "right": 2, "fits": 1}
    (row,) = rows
    assert row["completion"] == " 3 + 4 = 7\n</think>\n<answer> 7 </answer>"
    assert tasks.format_ok(row["completion"]) and tasks.correct("gsm8k", row["completion"], "7")
    assert row["prompt"] == tasks.math_prompt("q0")


def test_teacher_prompt_is_qwen3_chat_with_thinking_on(traces):
    p = traces.teacher_prompt("What is 2 + 2?")
    assert p.startswith("<|im_start|>user\nWhat is 2 + 2?\nPlease reason step by step")
    assert p.endswith("<|im_end|>\n<|im_start|>assistant\n")


# --- every stage on tiny models -------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, tier1_config, train, traces):
    """GSM8K GRPO (stopped after 2 steps, then resumed), the traces, SFT and GRPO on top."""
    cfg = tier1_config.load(smoke=True)
    root = tmp_path_factory.mktemp("tier1")
    rec = {"gsm8k_stopped": train.train_stage("gsm8k", cfg, root, stop_after=2)}
    rec["gsm8k"] = train.train_stage("gsm8k", cfg, root)
    rec["traces"] = traces.make_traces(cfg, root)
    rec["distill"] = train.train_stage("distill", cfg, root)
    rec["distill_rl"] = train.train_stage("distill_rl", cfg, root)
    return cfg, root, rec


def test_a_stopped_run_resumes_from_its_checkpoint(pipeline):
    cfg, root, rec = pipeline
    assert rec["gsm8k_stopped"]["stopped_at"] == 2
    g = rec["gsm8k"]
    assert g["resumed_from"] == "checkpoint-2"
    assert g["global_step"] == cfg["runs"]["gsm8k"]["steps"]
    assert g["train_seconds"] >= rec["gsm8k_stopped"]["train_seconds"] > 0
    steps = [e["step"] for e in g["log_history"] if "loss" in e]
    assert steps == list(range(1, g["global_step"] + 1))


def test_rollouts_and_raw_samples_are_recorded(pipeline, train):
    cfg, root, _ = pipeline
    run = cfg["runs"]["gsm8k"]
    lines = train.rollouts(root, "gsm8k")
    assert [r["step"] for r in lines] == list(range(0, run["steps"], run["updates_per_rollout"]))
    for r in lines:
        assert r["n"] == run["prompts_per_rollout"] * run["generations"]
        assert 0 <= r["reward_mean"] <= 1 + run["format_weight"]
        assert 0 <= r["self_check_rate"] <= 1 and r["length_mean"] > 0
    saved = train.samples(root, "gsm8k")
    assert 0 in saved
    first = saved[0][0]
    assert {"prompt", "completion", "gold", "correct", "tokens", "self_check"} <= set(first)
    assert first["prompt"].endswith("Assistant: <think>")


def test_finished_stages_are_merged_kept_and_not_rerun(pipeline, train):
    from safetensors import safe_open

    cfg, root, _ = pipeline
    for stage in ("gsm8k", "distill", "distill_rl"):
        final = train.final_dir(root, stage)
        assert (final / "flab_stage.json").exists()
        assert not (final / "adapter_config.json").exists()
        with safe_open(str(final / "model.safetensors"), "pt") as f:
            assert not [k for k in f.keys() if "lora" in k]
        data = json.loads((final / "config.json").read_text())
        assert data.get("dtype", data.get("torch_dtype")) == "bfloat16"
        assert not (train.stage_dir(root, stage) / "trainer").exists()
    assert train.train_stage("gsm8k", cfg, root)["skipped"] is True


def test_snapshot_at_step_11s_length(pipeline, train, evaluate):
    cfg, root, rec = pipeline
    steps = cfg["runs"]["distill_rl"]["steps"]
    (snap,) = train.snapshots(root, "gsm8k")
    assert snap["step"] == steps
    assert 0 < snap["train_seconds"] <= rec["gsm8k"]["train_seconds"]
    merged = evaluate.model_for(f"gsm8k-step-{steps:05d}", cfg, root)
    assert (merged / "config.json").exists()


def test_distillation_trains_from_base_and_rl_from_distill(pipeline):
    _, _, rec = pipeline
    assert rec["traces"]["made_up"] and rec["traces"]["kept"] > 0
    assert rec["distill"]["trainer"] == "SFTTrainer"
    assert rec["distill_rl"]["trainer"] == "GRPOTrainer"
    assert rec["distill_rl"]["start"].endswith("distill/final")


def test_evaluation_is_reused_and_scored_the_same_way(pipeline, evaluate, metrics, monkeypatch):
    cfg, root, _ = pipeline
    model = evaluate.model_for("base", cfg, root)
    greedy = evaluate.evaluate("base", model, cfg, root, "greedy")
    samples = evaluate.evaluate("base", model, cfg, root, "samples")
    assert greedy["settings"]["prompts_sha256"] == samples["settings"]["prompts_sha256"]
    assert all(len(it["correct"]) == cfg["eval"]["samples"] for it in samples["items"])

    def refuse(*args, **kwargs):
        raise AssertionError("a saved evaluation was generated again")

    monkeypatch.setattr(evaluate, "make_generator", refuse)
    again = evaluate.evaluate("base", model, cfg, root, "samples")
    assert again["summary"] == samples["summary"]
    counts = [sum(it["correct"]) for it in samples["items"]]
    curve = metrics.pass_curve(counts, cfg["eval"]["samples"], [1])
    assert math.isclose(curve[0], samples["summary"]["accuracy"])  # pass@1 is the share right


def test_score_reads_the_answer_tags(evaluate, tasks):
    problems = [{"id": "a", "source": "s", "gold": "7"}, {"id": "b", "source": "t", "gold": "1/2"}]
    replies = [
        [(" x </think> <answer> 7 </answer>", 9, "stop"), (" 7", 2, "length")],
        [
            (" x </think> <answer> 0.5 </answer>", 5, "stop"),
            (" y </think> <answer> 2 </answer>", 6, "stop"),
        ],
    ]
    summary, items = evaluate.score(problems, replies)
    assert [it["correct"] for it in items] == [[True, False], [True, False]]
    assert summary["accuracy"] == 0.5 and summary["mean_tokens"] == 22 / 4
    assert summary["parse_rate"] == 0.75 and summary["stopped_rate"] == 0.75


# --- step 12's Harbor tasks -----------------------------------------------------------------------


def test_harbor_verifier_matches_the_reward(harbor_math, tasks, tmp_path):
    problems = [
        {"id": "gsm8k-1", "source": "gsm8k", "gold": "24"},
        {"id": "math500-x", "source": "math500", "gold": "\\frac{1}{2}"},
    ]
    dirs = harbor_math.write_all(tmp_path / "tasks", problems, ["q one", "q two"])
    assert [d.name for d in dirs] == ["p000", "p001"]
    assert (dirs[0] / "instruction.md").read_text() == "q one"
    replies = [
        " so </think> <answer> 24 </answer>",
        " so </think> <answer> \\boxed{0.5} </answer>",
        " so </think> <answer> 25 </answer>",
        " the answer is 24",
        "",
    ]
    for d, p in zip(dirs, problems, strict=True):
        for r in replies:
            here = harbor_math.verify_locally(d, r, tmp_path / "scratch")
            assert here == int(tasks.correct("math", r, p["gold"])), (p, r)
        script = (d / "solution" / "solve.sh").read_text()
        oracle = script.split("<<'REPLY'\n")[1].split("\nREPLY\n")[0]
        assert harbor_math.verify_locally(d, oracle, tmp_path / "scratch") == 1


def test_harbor_job_results_are_read_by_task(harbor_math, tmp_path):
    for i, reward in enumerate([1.0, 0.0]):
        trial = tmp_path / f"p00{i}__abc"
        trial.mkdir()
        result = {
            "task_name": f"p00{i}",
            "trial_name": trial.name,
            "verifier_result": {"rewards": {"reward": reward}},
            "agent_result": {"n_output_tokens": 12},
        }
        (trial / "result.json").write_text(json.dumps(result))
    crashed = tmp_path / "p002__def"
    crashed.mkdir()
    (crashed / "result.json").write_text(json.dumps({"task_name": "p002", "trial_name": "x"}))
    job = harbor_math.read_job(tmp_path)
    assert job["p000"]["reward"] == 1.0 and job["p001"]["reward"] == 0.0
    assert job["p002"] == {"reward": 0.0, "errored": True, "output_tokens": None}


def test_step12_picks_the_best_trained_model(step12, tmp_path):
    rows = [
        {"kind": "greedy", "model": "base", "accuracy": 0.9},
        {"kind": "greedy", "model": "gsm8k", "accuracy": 0.5},
        {"kind": "greedy", "model": "distill_rl", "accuracy": 0.6},
        {"kind": "samples", "model": "base", "accuracy": 0.95},
    ]
    (tmp_path / "step11_table.json").write_text(json.dumps({"result": {"rows": rows}}))
    assert step12.best_model(tmp_path)["model"] == "distill_rl"
    cmd = step12.harbor_command(Path("t"), "distill_rl", Path("j"), 8, 1024)
    assert cmd[:5] == ["uv", "run", "--project", "tier1-bench", "harbor"]
    assert step12.AGENT in cmd and step12.AGENT.endswith(".harbor_agent:OneShotAgent")
    assert "openai/distill_rl" in cmd


def test_recorder_warns_when_no_reply_is_well_formed(train, tier1_config, tmp_path, capsys):
    """Added after the GPU run: five rollouts with no well-formed reply print a warning."""
    run = tier1_config.load(smoke=True)["runs"]["gsm8k"]
    rec = train.Recorder(tmp_path, run)
    for _ in range(train.Recorder.FORMAT_WARN_AFTER):
        rec.record(["p"], [" 7 <answer> 7 </answer>"], ["7"], [True], [[1, 2, 3]], None)
    assert "WARNING: no well-formed reply" in capsys.readouterr().out
    ok = train.Recorder(tmp_path / "ok", run)
    for _ in range(train.Recorder.FORMAT_WARN_AFTER):
        ok.record(["p"], [" x </think> <answer> 7 </answer>"], ["7"], [True], [[1, 2]], None)
    assert "WARNING" not in capsys.readouterr().out
