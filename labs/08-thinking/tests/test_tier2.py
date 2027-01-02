"""Tier 2 on a CPU: the length penalty, the merge prompt, steps and their labels, the AUC, beam
search with a scripted model, and GRPO and the reward model on tiny random models.

What is left for the GPU machine: vLLM, Qwen3-0.6B itself, bf16, and the real runs.
"""

import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu


# --- step 13: the length penalty ---------------------------------------------------------------


def test_wrong_replies_get_nothing_and_right_ones_beat_them(step13):
    r = step13.length_penalised([True, False, True, False], [100, 10, 300, 900], 0.4)
    assert r[1] == r[3] == 0.0
    assert min(r[0], r[2]) >= 1 - 0.4
    assert r[0] > r[2]  # the shorter right reply gets more


def test_alpha_zero_is_plain_correctness(step13):
    assert step13.length_penalised([True, False, True], [5, 50, 500], 0.0) == [1.0, 0.0, 1.0]


def test_equal_lengths_give_equal_rewards(step13):
    """With no spread among the right replies, the penalty can't favour any of them, so a group
    of right replies of equal length has zero advantage."""
    r = step13.length_penalised([True, True, True], [200, 200, 200], 0.4)
    assert r == [pytest.approx(0.8)] * 3


def test_penalty_uses_the_mean_and_std_of_right_replies_only(step13):
    r = step13.length_penalised([True, True, False], [100, 300, 5000], 0.2)
    # mean 200, std 100: z = -1 and +1
    assert r[0] == pytest.approx(1 - 0.2 / (1 + math.exp(1)))
    assert r[1] == pytest.approx(1 - 0.2 / (1 + math.exp(-1)))


def test_rewards_are_grouped_by_prompt(step13):
    prompts = ["a", "b", "a", "b"]
    r = step13.group_rewards(prompts, [True, True, True, True], [100, 100, 300, 900], 0.4)
    assert r[0] > r[2]  # within "a"
    assert r[1] > r[3]  # within "b"
    assert r[0] == pytest.approx(r[1])  # each the shorter of its group, by one std


def test_step13_compares_against_base_and_control(step13):
    easy = {"p1"}

    def rows(correct, tokens):
        return [
            {"id": f"p{i}", "source": "s", "correct": c, "tokens": t, "finish": "eos"}
            for i, (c, t) in enumerate(zip(correct, tokens, strict=True))
        ]

    models = {
        "base": rows([True, True, False], [300, 300, 300]),
        "step13-alpha-0.0": rows([True, True, False], [300, 300, 300]),
        "step13-alpha-0.4": rows([True, True, True], [100, 150, 100]),
    }
    out = step13.compare(models, easy, {"step13": {"target_cut": 1 / 3}})
    pen = out["step13-alpha-0.4"]
    assert pen["easy"]["mean_tokens"] == 150
    assert pen["easy_token_cut_vs_base"] == pytest.approx(0.5)
    assert pen["check"] == {"easy_cut_at_least_target": True, "accuracy_not_below_base": True}
    assert pen["accuracy_minus_control"][0] == pytest.approx(1 / 3)


def test_easy_problems_come_from_tier0s_samples(tier2):
    cfg = tier2.load()
    easy = tier2.easy_ids(cfg)
    assert len(easy) == 68  # at least 12 of 16 right in results/step3_samples.json


# --- the config ----------------------------------------------------------------------------------


def test_committed_tier2_config_loads(tier2):
    for smoke in (False, True):
        cfg = tier2.load(smoke=smoke)
        assert 0.0 in cfg["step13"]["alphas"]
        assert cfg["models"]["policy"] == "Qwen/Qwen3-0.6B"


def test_config_needs_a_control_run_and_whole_beams(tier2, tmp_path):
    text = (Path(tier2.CONFIG)).read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace("alphas = [0.0, 0.2, 0.4]", "alphas = [0.2, 0.4]"))
    with pytest.raises(ValueError, match="control"):
        tier2.load(path=bad)
    bad.write_text(text.replace("beam_widths = [4, 8, 16]", "beam_widths = [4, 6, 16]"))
    with pytest.raises(ValueError, match="multiple"):
        tier2.load(path=bad)


def test_the_policy_and_prompt_are_tier0s(tier2, modelio, shared):
    cfg = tier2.load()
    assert cfg["models"]["policy_revision"] == modelio.MODEL_REVISION
    s = cfg["sampling"]
    assert s["max_tokens"] == shared.MAX_TOKENS
    assert s["temperature"] == shared.TEMP
    assert s["top_p"] == shared.TOP_P
    assert cfg["grpo"]["max_completion_length"] == shared.MAX_TOKENS


def test_paired_difference(tier2):
    d, lo, hi = tier2.paired_diff([False] * 10, [True] * 10)
    assert d == lo == hi == 1.0
    d, lo, hi = tier2.paired_diff([True, False] * 50, [True, False] * 50)
    assert d == lo == hi == 0.0


# --- step 14: parallel paths and a merge step ---------------------------------------------------


def test_merge_prompt_holds_the_question_and_every_path(step14):
    text = step14.merge_user("What is 2 + 2?", ["It is 4. \\boxed{4}", " 5\n", "4", "four"])
    assert "What is 2 + 2?" in text
    for i in range(1, 5):
        assert f"Attempt {i}:" in text
    assert "Attempt 2:\n5" in text  # paths are stripped
    assert "\\boxed{}" in text


def test_matched_n_is_the_smallest_n_that_spends_as_much(step14):
    tokens = [400, 800, 1200, 1600]
    assert step14.matched_n(tokens, 1250) == 4
    assert step14.matched_n(tokens, 1200) == 3
    assert step14.matched_n(tokens, 100) == 1
    assert step14.matched_n(tokens, 2000) is None


def test_step14_counts_the_paths_and_the_merge_reply(step14):
    def reply(ans, right, tokens):
        return {"answer": ans, "correct": right, "tokens": tokens, "finish": "eos", "text": ans}

    samples = {
        "items": [
            {
                "id": "p0",
                "gold": "4",
                "replies": [reply("5", False, 100)]
                + [reply("4", True, 100)] * 2
                + [reply("5", False, 100)] * 3,
            },
            {
                "id": "p1",
                "gold": "7",
                "replies": [reply("6", False, 100)] * 3 + [reply("7", True, 100)] * 3,
            },
        ]
    }
    merges = {
        "trained": [
            {
                "id": "p0",
                "prompt_tokens": 500,
                "answer": "4",
                "correct": True,
                "tokens": 20,
                "finish": "eos",
            },
            {
                "id": "p1",
                "prompt_tokens": 500,
                "answer": "7",
                "correct": True,
                "tokens": 40,
                "finish": "eos",
            },
        ]
    }
    out = step14.compare(samples, merges, 4)
    m = out["merge"]["trained"]
    assert m["mean_tokens"] == 400 + 30
    assert m["matched_self_consistency_n"] == 5
    assert m["right_where_majority_wrong"] == 2  # majority of 4 says 5 and 6
    assert out["self_consistency"][3]["accuracy"] == 0.0


# --- step 15: steps, labels, the reward model and beam search ----------------------------------


def test_steps_split_at_blank_lines_and_join_back(prm):
    text = "First.\n\nSecond line\nstill second.\n\n\nThird \\boxed{3}"
    steps = prm.split_steps(text, 16)
    assert "".join(steps) == text
    assert steps == ["First.\n\n", "Second line\nstill second.\n\n\n", "Third \\boxed{3}"]
    capped = prm.split_steps(text, 2)
    assert len(capped) == 2 and "".join(capped) == text
    assert prm.split_steps("a\n\nb\n\n", 16) == ["a\n\n", "b\n\n"]


def test_shepherd_labels(prm):
    labels = prm.shepherd_labels([[True, False, False, False], [True, True, True, True]], False)
    assert labels == [0.25, 1.0, 0.0]
    assert prm.shepherd_labels([], True) == [1.0]


def test_auc(prm):
    assert prm.auc([0.9, 0.8, 0.1], [True, True, False]) == 1.0
    assert prm.auc([0.1, 0.9], [True, False]) == 0.0
    assert prm.auc([0.5, 0.5], [True, False]) == 0.5
    assert prm.auc([0.5], [True]) is None


def test_step_positions_point_at_each_steps_last_token(prm, tiny, tmp_path):
    tok = tiny.tokenizer()
    steps = ["3 + 4 = 7.\n\n", "Wait, let me verify.\n\n", "<answer> 7 </answer>"]
    ids, pos = prm.step_positions(tok, "User: What is 3 plus 4? Assistant:", steps)
    assert pos[-1] == len(ids) - 1
    assert pos == sorted(pos) and len(set(pos)) == 3
    for p, s in zip(pos, steps, strict=True):
        assert tok.decode(ids[: p + 1]).endswith(s)


class ScriptedModel:
    """Every continuation is one step of 10 tokens; a beam ends on its third step. The PRM likes
    texts with more "a" in them."""

    def __init__(self):
        self.calls = 0

    def generate(self, texts, ns, caps):
        from solution.tier2 import Reply

        self.calls += 1
        out = []
        for t, n in zip(texts, ns, strict=True):
            depth = t.count("|")
            row = []
            for j in range(n):
                step = ("a" * j) + "|"
                row.append(Reply(step, 10, "eos" if depth == 2 else "stop"))
            out.append(row)
        return out

    def score(self, texts):
        return [t.split("P:")[-1].count("a") / 100 for t in texts]


def test_beam_search_keeps_the_best_and_counts_every_token(prm):
    model = ScriptedModel()
    found = prm.beam_search(
        ["P:"],
        model.generate,
        model.score,
        n=8,
        expand=4,
        max_tokens=768,
        step_max=256,
        max_iterations=10,
    )
    s = found[0]
    assert s.iterations == 3
    # 8 first steps, then 2 kept beams x 4, then 2 x 4 again: 24 candidates of 10 tokens
    assert s.candidates == 24 and s.generated == 240
    assert len(s.finished) == 8
    best = prm.answer(s)
    assert best.text == "aaaaaaa|aaa|aaa|"  # the best candidate at every step


def test_select_stops_once_enough_have_finished(prm):
    search = prm.Search()
    cands = [prm.Beam("x", 5, 0.9, done=True), prm.Beam("y", 5, 0.1), prm.Beam("z", 5, 0.5)]
    prm.select(search, cands, 2)
    assert [b.text for b in search.active] == ["z", "y"] and len(search.finished) == 1
    prm.select(search, [prm.Beam("w", 9, 0.2, done=True)], 2)
    assert search.active == [] and len(search.finished) == 2


def test_beam_search_stops_at_the_token_limit(prm):
    model = ScriptedModel()
    found = prm.beam_search(
        ["P:"],
        model.generate,
        model.score,
        n=4,
        expand=4,
        max_tokens=15,
        step_max=256,
        max_iterations=10,
    )
    assert found[0].iterations == 2  # 10 tokens, then 20 >= 15 ends every candidate
    assert all(b.done for b in found[0].finished)


def test_weighted_vote_adds_scores_of_equal_answers(step15):
    assert step15.weighted_vote(["1/2", "0.5", "3", None], [0.3, 0.3, 0.5, 0.9]) == "1/2"
    assert step15.weighted_vote([None], [1.0]) is None


# --- tiny models: GRPO with the penalty, and the reward model -----------------------------------


def test_grpo_with_the_length_penalty_stops_and_resumes(tier2, step13, tmp_path):
    cfg = tier2.load(smoke=True)
    first = step13.train(0.4, cfg, tmp_path, stop_after=2)
    assert first["stopped_at"] == 2
    meta = step13.train(0.4, cfg, tmp_path)
    assert meta["resumed_from"] == "checkpoint-2"
    assert meta["global_step"] == cfg["grpo"]["steps"]
    name = step13.stage_name(0.4)
    assert (tmp_path / "models" / name / "adapter" / "adapter_config.json").exists()
    lines = tier2.rollouts(tmp_path, name)
    assert lines and all("length_mean_right" in x for x in lines)
    assert step13.train(0.4, cfg, tmp_path)["skipped"]


def test_reward_model_trains_and_scores(prm, tier2, tmp_path):
    cfg = tier2.load(smoke=True)
    policy = tier2.policy_dir(cfg, tmp_path)
    tok = tier2.tokenizer(policy)
    ex = []
    for i in range(6):
        steps = ["3 + 4 = 7.\n\n", f"so {i}\n\n", "<answer> 7 </answer>"]
        ids, pos = prm.step_positions(tok, "User: What is 3 plus 4? Assistant:", steps)
        ex.append({"ids": ids, "positions": pos, "labels": [1.0, 0.5, float(i % 2)]})
    meta = prm.train_prm(ex, policy, tmp_path / "prm", epochs=1, lr=1e-4, batch_tokens=256, seed=0)
    assert meta["optimizer_steps"] >= 1
    assert json.loads((tmp_path / "prm" / "flab_prm.json").read_text())["examples"] == 6
    scorer = prm.Scorer(tmp_path / "prm")
    scores = scorer([e["ids"] for e in ex], [e["positions"] for e in ex])
    assert all(len(s) == 3 and all(0 < x < 1 for x in s) for s in scores)
    last = scorer.last(["User: hi Assistant: 7"])
    assert len(last) == 1 and scorer.tokens_read > 0


def test_beam_search_is_matched_with_best_of_n_by_n(step15):
    bon = [
        {"n": 4, "family": step15.BON_FAMILY, "mean_tokens": 1000.0, "correct": [True, False]},
        {"n": 4, "family": "majority vote", "mean_tokens": 1000.0, "correct": [False, False]},
    ]
    beams = [{"n": 4, "mean_tokens": 900.0, "correct": [True, True]}]
    rows = step15.matched_rows(bon, beams)
    assert len(rows) == 1
    assert rows[0]["token_ratio_beam_over_bon"] == pytest.approx(0.9)
    assert rows[0]["beam_minus_best_of_n"][0] == pytest.approx(0.5)


def test_best_of_n_rows_carry_the_family_the_match_looks_for(step15):
    items = [{"gold": "1", "replies": [{"answer": "1", "correct": True, "tokens": 10}] * 4}]
    rows = step15.best_of_n({"items": items}, [[[0.5, 0.9]] * 4], [4])
    assert any(r["family"] == step15.BON_FAMILY for r in rows)


def test_best_of_n_picks_the_highest_last_step_score(step15):
    """Reply 2 has the highest last-step score and is the only right one; reply 0 has the highest
    lowest-step score. Only the samples within N count."""
    replies = [
        {"answer": "5", "correct": False, "tokens": 10},
        {"answer": "6", "correct": False, "tokens": 10},
        {"answer": "7", "correct": True, "tokens": 10},
        {"answer": "7", "correct": True, "tokens": 10},
        {"answer": "9", "correct": False, "tokens": 10},
    ]
    scores = [[0.9, 0.5], [0.2, 0.6], [0.1, 0.8], [0.1, 0.7], [0.9, 0.99]]
    rows = step15.best_of_n({"items": [{"gold": "7", "replies": replies}]}, [scores], [4])
    by = {r["family"]: r for r in rows}
    assert by[step15.BON_FAMILY]["correct"] == [True]  # reply 2, not reply 4 (outside N = 4)
    assert by["best-of-N, PRM, lowest step"]["correct"] == [False]  # reply 0
    assert by[step15.BON_FAMILY]["mean_tokens"] == 40
