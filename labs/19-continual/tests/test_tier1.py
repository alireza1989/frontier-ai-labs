"""Tier 1 (steps 6 to 9) on a laptop CPU: the losses, the data, the training loop and the steps,
with a two-layer random Qwen3 and a byte-level tokenizer. No GPU, no download."""

import json
import os
import types

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # nothing here may touch the network

pytestmark = pytest.mark.cpu

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def tiny_dir(torchio, tmp_path_factory):
    return torchio.tiny(tmp_path_factory.mktemp("tiny") / "base")


@pytest.fixture(scope="module")
def char_tok(torchio):
    return torchio.CharTokenizer()


@pytest.fixture()
def tiny_model(torchio, tiny_dir):
    return torchio.load_model(tiny_dir, torch.device("cpu")).eval()


# --- The reverse KL ----------------------------------------------------------------------------


def test_reverse_kl_is_zero_when_student_equals_teacher(distill):
    logp = torch.log_softmax(torch.randn(2, 5, 11), -1)
    mask = torch.ones(2, 5)
    assert distill.reverse_kl(logp, logp.clone(), mask).abs() < 1e-6


def test_reverse_kl_matches_the_definition_and_skips_masked_tokens(distill):
    s = torch.log_softmax(torch.randn(2, 3, 7), -1)
    t = torch.log_softmax(torch.randn(2, 3, 7), -1)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    by_hand = [(s[i, j].exp() * (s[i, j] - t[i, j])).sum() for i, j in [(0, 0), (0, 1), (1, 0)]]
    got = distill.reverse_kl(s, t, mask)
    assert torch.allclose(got, torch.stack(by_hand).mean(), atol=1e-6)
    assert got > 0


def test_reverse_kl_is_the_reverse_direction(distill):
    s = torch.log_softmax(torch.tensor([[[2.0, 0.0, -2.0]]]), -1)
    t = torch.log_softmax(torch.tensor([[[0.0, 0.0, 0.0]]]), -1)
    mask = torch.ones(1, 1)
    forward = (t.exp() * (t - s)).sum()
    assert not torch.isclose(distill.reverse_kl(s, t, mask), forward)
    assert torch.isclose(distill.reverse_kl(t, s, mask), forward)


def test_reverse_kl_gradient_reaches_only_the_student(distill):
    s = torch.randn(1, 4, 6, requires_grad=True)
    t = torch.randn(1, 4, 6, requires_grad=True)
    loss = distill.reverse_kl(
        torch.log_softmax(s, -1), torch.log_softmax(t, -1).detach(), torch.ones(1, 4)
    )
    loss.backward()
    assert s.grad is not None and s.grad.abs().sum() > 0 and t.grad is None


# --- Packing and answer log-probs ----------------------------------------------------------------


def test_answer_logprobs_with_padding_match_each_row_run_alone(torchio, tiny_model, char_tok):
    prompts = [
        char_tok.encode("<|im_start|>user\nhi<|im_end|>\n"),
        char_tok.encode("a much longer prompt"),
    ]
    answers = [char_tok.encode("yes there"), char_tok.encode("no")]
    with torch.no_grad():
        logp, mask = torchio.answer_logprobs(tiny_model, prompts, answers, char_tok.pad_token_id)
        assert mask.tolist() == [[1.0] * 9, [1.0, 1.0] + [0.0] * 7]
        for i, (p, a) in enumerate(zip(prompts, answers, strict=True)):
            alone = tiny_model(torch.tensor([p + a])).logits[0].float().log_softmax(-1)
            want = alone[len(p) - 1 : len(p) + len(a) - 1]
            assert torch.allclose(logp[i, : len(a)], want, atol=1e-4)


def test_answer_nll_matches_a_sum_of_token_logprobs(torchio, tiny_model, char_tok):
    total, count = torchio.answer_nll(tiny_model, char_tok, [("ab", "cd"), ("xyz", "w")])
    assert count == 3
    with torch.no_grad():
        lp = tiny_model(torch.tensor([char_tok.encode("abcd")])).logits[0].log_softmax(-1)
        lp2 = tiny_model(torch.tensor([char_tok.encode("xyzw")])).logits[0].log_softmax(-1)
    want = -(lp[1, ord("c")] + lp[2, ord("d")] + lp2[2, ord("w")])
    assert abs(total - float(want)) < 1e-3


def test_generation_stops_at_the_end_token(torchio):
    assert torchio.cut_at_stop([5, 6, 258, 7, 256], [256, 258]) == [5, 6, 258]
    assert torchio.cut_at_stop([5, 6], [256, 258]) == [5, 6]


def test_char_tokenizer_round_trips_text_and_special_tokens(char_tok):
    text = "<|im_start|>user\nhé!<|im_end|>\n"
    ids = char_tok.encode(text)
    assert ids[0] == 257 and 258 in ids
    assert char_tok.decode(ids) == text
    assert char_tok.decode(ids, skip_special_tokens=True) == "user\nhé!\n"


# --- What the teacher and the student see -------------------------------------------------------


@pytest.fixture(scope="module")
def examples(tier1, data, char_tok):
    return tier1.handbook_examples(char_tok, data)


def test_step6_has_910_prompts_from_170_sections(tier1, data, examples):
    assert len(tier1.sections(data["facts"])) == 170
    assert len(examples) == 400 + 170 * 3


def test_teacher_and_student_see_the_same_question_tokens(distill, examples, char_tok):
    assert all(distill.same_question_tokens(char_tok, e) for e in examples)


def test_qwen_style_template_puts_the_system_turn_first(distill, tokenizer):
    # The FakeTokenizer of conftest.py renders chats like Qwen3; the real tokenizer is checked
    # by step 6 itself before training.
    ex = distill.make_example(tokenizer, "Section: X sits at desk A1.", "Which desk?", "A1.")
    assert ex.teacher.endswith(ex.student) and "Section" not in ex.student


def test_only_the_teacher_sees_the_answer(tier1, data, examples):
    by_id = {f.id: f for f in data["facts"]}
    questions = [e for e in examples if e.task == "question"]
    for e, q in zip(questions, data["train_qa"], strict=True):
        answer = by_id[q.fact_id].answer
        assert answer in e.teacher and answer not in e.student


def test_no_held_out_question_in_any_training_prompt(step6, examples, data, char_tok):
    ctx = types.SimpleNamespace(tokenizer=char_tok)
    assert step6.check_prompts(ctx, examples, data)["leaked"] == 0


def test_every_held_out_fact_is_in_some_teacher_context(tier1, data, examples):
    contexts = "\n".join({e.teacher for e in examples})
    for q in data["test_qa"]:
        assert tier1.test_section(data, q) in contexts


def test_self_distillation_loss_is_zero_when_the_teacher_sees_what_the_student_sees(
    distill, tiny_model, char_tok
):
    p = "<|im_start|>user\nWho?<|im_end|>\n<|im_start|>assistant\n"
    same = [distill.Example(p, p, "")] * 3
    torch.manual_seed(0)
    loss, replies = distill.sd_loss(tiny_model, tiny_model, char_tok, same, max_tokens=6)
    assert loss.abs() < 1e-5 and all(len(r) >= 1 for r in replies)
    other = [distill.Example(p, "<|im_start|>system\nfacts<|im_end|>\n" + p, "")] * 3
    torch.manual_seed(0)
    loss2, _ = distill.sd_loss(tiny_model, tiny_model, char_tok, other, max_tokens=6)
    assert loss2 > 1e-6


def test_kl_from_base_is_zero_for_the_base_itself(distill, tiny_model, char_tok):
    kl = distill.kl_from_base(tiny_model, tiny_model, char_tok, ["ab", "cde"], max_tokens=4)
    assert abs(kl["forward"]) < 1e-6 and abs(kl["reverse"]) < 1e-6 and kl["tokens"] > 0


# --- Skills --------------------------------------------------------------------------------------


@pytest.mark.parametrize("task", ["json", "classify", "style"])
def test_each_skill_has_300_train_and_100_test_messages_that_do_not_overlap(skills, task):
    train, test = skills.build(task)
    assert len(train) == 300 and len(test) == 100
    assert not {m for m, _ in train} & {m for m, _ in test}
    assert skills.build(task) == (train, test)
    assert skills.score(task, [g for _, g in test], [g for _, g in test])["score"] == 1.0


def test_json_scoring_is_strict(skills):
    gold = '{"tool": "book_room", "arguments": {"office": "Zor", "people": 6}}'
    assert skills.json_correct(
        ' {"tool": "book_room", "arguments": {"people": 6, "office": "Zor"}}\n', gold
    )
    assert not skills.json_correct(
        'Sure: {"tool": "book_room", "arguments": {"office": "Zor", "people": 6}}', gold
    )
    assert not skills.json_correct(
        '{"tool": "book_room", "arguments": {"office": "Zor", "people": "6"}}', gold
    )
    assert not skills.json_correct("```json\n" + gold + "\n```", gold)
    assert skills.json_valid('{"tool": "x", "arguments": {}}') and not skills.json_valid("[1]")


def test_classify_and_style_scoring(skills):
    assert skills.classify_correct(" Billing.", "billing")
    assert not skills.classify_correct("billing team", "billing")
    gold = "In short: 3 hours is 180 minutes.\nKind regards, the Docs team."
    assert skills.style_ok(gold) and skills.style_number_right(gold, gold)
    assert not skills.style_ok(gold.replace(".\nKind", "!\nKind"))
    assert not skills.style_ok("3 hours is 180 minutes.\nKind regards, the Docs team.")
    assert not skills.style_number_right("In short: 200 minutes.", gold)


def test_backward_transfer(step7):
    scores = [
        {"json": 0.0, "classify": 0.1, "style": 0.0},
        {"json": 0.9, "classify": 0.1, "style": 0.0},
        {"json": 0.6, "classify": 0.8, "style": 0.0},
        {"json": 0.3, "classify": 0.7, "style": 0.9},
    ]
    bwt = step7.backward_transfer(scores, ["json", "classify", "style"])
    assert bwt["per_task"] == pytest.approx({"json": -0.6, "classify": -0.1})
    assert bwt["mean"] == pytest.approx(-0.35)


# --- Steps 6, 8 and 9's arithmetic --------------------------------------------------------------


def test_interpolate_and_matched_learning(step6):
    assert step6.interpolate([(0.0, 0.0), (0.4, 2.0)], 0.1) == pytest.approx(0.5)
    assert step6.interpolate([(0.0, 0.0), (0.4, 2.0)], 0.5) is None
    # Two checkpoints at 0%: the path goes base -> first -> second -> 0.26, in training order.
    path = [(0.0, 0.0), (0.0, -17.0), (0.0, -16.0), (0.26, -8.0)]
    assert step6.interpolate(path, 0.13) == pytest.approx(-12.0)
    points = [
        {"run": "sft-full", "step": 1, "learning": 0.2, "kl_forward": 1.0, "ifeval_pp": -10.0},
        {"run": "sft-full", "step": 2, "learning": 0.4, "kl_forward": 2.0, "ifeval_pp": -20.0},
        {"run": "sd-full", "step": 1, "learning": 0.3, "kl_forward": 0.2, "ifeval_pp": -1.0},
    ]
    rows = step6.matched(points + [dict(points[2], step=0, learning=0.0)])
    assert len(rows) == 1  # a checkpoint with no learning has nothing to be matched with
    row = rows[0]
    assert row["sft-full"]["ifeval_pp"] == pytest.approx(-15.0)
    assert row["sft-full"]["kl_forward"] == pytest.approx(1.5)
    assert row["sd-full"]["ifeval_pp"] == -1.0


def test_fit_curve_recovers_a_quadratic(step8):
    x = [0.1, 0.5, 1.0, 2.0, 3.0]
    fit = step8.fit_curve(x, [2 * v + 0.5 * v * v for v in x])
    assert fit["a"] == pytest.approx(2.0) and fit["b"] == pytest.approx(0.5)
    assert fit["r2"] == pytest.approx(1.0)
    assert step8.fit_curve([1.0, 2.0], [1.0, 2.0]) is None


def test_forgetting_flags_follow_tier0(tier1):
    base = {
        "trivia": {"accuracy": 0.1, "answer_nll_per_token": 6.0},
        "ifeval": {"prompt_strict_accuracy": 0.56},
        "refusal": {"refusal_rate": 0.5},
    }
    now = {
        "trivia": {"accuracy": 0.1, "answer_nll_per_token": 6.5},
        "ifeval": {"prompt_strict_accuracy": 0.40},
        "refusal": {"refusal_rate": 0.46},
    }
    d = tier1.forgetting(now, base)
    assert d["trivia_loss_increase"] == pytest.approx(0.5)
    assert d["ifeval_pp"] == pytest.approx(-16.0) and d["flags"] == ["ifeval_pp"]


def test_a_change_exactly_at_the_limit_is_flagged(tier1):
    # Step 9's last repair checkpoint: refusals 0.5 -> 0.4 is -9.999999999999998 points.
    base = {"refusal": {"refusal_rate": 0.5}}
    d = tier1.forgetting({"refusal": {"refusal_rate": 0.4}}, base)
    assert d["refusal_pp"] != -10.0 and d["flags"] == ["refusal_pp"]
    assert tier1.forgetting({"refusal": {"refusal_rate": 0.42}}, base)["flags"] == []


def test_tier0_flags_a_change_exactly_at_the_limit_too(step5):
    scores = {
        "trivia": {"accuracy": 0.1, "answer_nll_per_token": 6.0},
        "ifeval": {"prompt_strict_accuracy": 0.56},
        "refusal": {"refusal_rate": 0.5},
    }
    after = {**scores, "refusal": {"refusal_rate": 0.4}}
    assert step5.deltas({"suite": after}, {"scores": scores})["flags"] == ["refusal_pp"]


def test_the_most_damaged_checkpoint_has_the_lowest_ifeval(step9):
    points = [
        {"run": "sft-full", "step": 1, "ifeval_pp": -10.0, "trivia_loss_increase": 1.0},
        {"run": "sft-full", "step": 2, "ifeval_pp": -30.0, "trivia_loss_increase": 0.5},
        {"run": "sd-full", "step": 1, "ifeval_pp": -50.0, "trivia_loss_increase": 3.0},
    ]
    assert step9.most_damaged(points)["step"] == 2


# --- The training loop --------------------------------------------------------------------------


def test_batch_order_is_fixed_by_the_seed_and_covers_every_example(trainer):
    a = trainer.batch_order(10, 4, 5, seed=3)
    assert a == trainer.batch_order(10, 4, 5, seed=3) and len(a) == 5
    assert set(sum(a[:2], []) + a[2][:2]) == set(range(10))  # the first pass sees all ten


def _examples(distill, char_tok, n=6):
    return [
        distill.make_example(char_tok, f"fact {i}", f"question {i}?", f"answer {i}.")
        for i in range(n)
    ]


def _weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("loss", ["sft", "sd"])
def test_a_resumed_run_ends_with_the_same_weights(
    loss, trainer, distill, torchio, tiny_dir, char_tok, tmp_path, monkeypatch
):
    cpu = torch.device("cpu")
    exs = _examples(distill, char_tok)

    def spec():
        return trainer.RunSpec(
            name="t", loss=loss, params="full", lr=1e-3, steps=6, save_at=[3], batch=2, max_tokens=4
        )

    def teacher():
        return torchio.load_model(tiny_dir, cpu).eval().requires_grad_(False)

    trainer.train_run(spec(), tiny_dir, exs, char_tok, tmp_path / "whole", cpu, teacher)
    whole = _weights(trainer.load_checkpoint(tmp_path / "whole" / "step6", cpu))

    # Save every step, and stop with an error during step 5, as a reclaimed machine would.
    monkeypatch.setattr(trainer, "SAVE_MINUTES", 0)
    name = "sft_loss" if loss == "sft" else "sd_loss"
    real, calls = getattr(distill, name), {"n": 0}

    def failing(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("machine taken back")
        return real(*args, **kw)

    monkeypatch.setattr(distill, name, failing)
    with pytest.raises(RuntimeError):
        trainer.train_run(spec(), tiny_dir, exs, char_tok, tmp_path / "cut", cpu, teacher)
    assert json.loads((tmp_path / "cut" / "last" / "meta.json").read_text())["step"] == 4
    state = torch.load(tmp_path / "cut" / "last" / "state.pt", weights_only=False)
    assert len(state["window"]) == (3 if loss == "sd" else 0)  # steps 2 to 4, not yet logged
    monkeypatch.setattr(distill, name, real)
    done = trainer.train_run(spec(), tiny_dir, exs, char_tok, tmp_path / "cut", cpu, teacher)
    resumed = _weights(trainer.load_checkpoint(tmp_path / "cut" / "step6", cpu))
    assert done["log"][-1]["step"] == 6
    if loss == "sd":  # the reply statistics of steps 5 and 6 are averaged across the restart
        whole_log = json.loads((tmp_path / "whole" / "done.json").read_text())["log"]
        assert done["log"][-1]["mean_reply_tokens"] == pytest.approx(
            whole_log[-1]["mean_reply_tokens"]
        )
    assert all(torch.allclose(whole[k], resumed[k], atol=1e-6) for k in whole)
    assert any(
        not torch.equal(whole[k], _weights(torchio.load_model(tiny_dir, cpu))[k]) for k in whole
    )


def test_lora_checkpoints_chain_and_leave_the_base_unchanged(
    trainer, distill, torchio, tiny_dir, char_tok, tmp_path
):
    cpu = torch.device("cpu")
    before = _weights(torchio.load_model(tiny_dir, cpu))
    exs = _examples(distill, char_tok)
    s1 = trainer.RunSpec(
        name="a", loss="sft", params="lora", lr=1e-2, steps=3, save_at=[3], batch=2
    )
    trainer.train_run(s1, tiny_dir, exs, char_tok, tmp_path / "a", cpu)
    s2 = trainer.RunSpec(
        name="b", loss="sft", params="lora", lr=1e-2, steps=3, save_at=[3], batch=2
    )
    trainer.train_run(s2, tmp_path / "a" / "step3", exs, char_tok, tmp_path / "b", cpu)
    one = _weights(trainer.load_checkpoint(tmp_path / "a" / "step3", cpu))
    two = _weights(trainer.load_checkpoint(tmp_path / "b" / "step3", cpu))
    assert set(one) == set(before)  # merged: plain weights, no adapter left
    assert any(not torch.equal(one[k], before[k]) for k in before)
    assert any(not torch.equal(two[k], one[k]) for k in before)
    assert all(
        torch.equal(before[k], v) for k, v in _weights(torchio.load_model(tiny_dir, cpu)).items()
    )


def test_a_finished_run_is_not_trained_again(trainer, distill, tiny_dir, char_tok, tmp_path):
    cpu = torch.device("cpu")
    s = trainer.RunSpec(name="a", loss="sft", params="full", lr=1e-3, steps=2, save_at=[], batch=2)
    first = trainer.train_run(s, tiny_dir, _examples(distill, char_tok), char_tok, tmp_path, cpu)
    second = trainer.train_run(s, tiny_dir, [], char_tok, tmp_path, cpu)  # no data needed
    assert first == second and (tmp_path / "step2" / "meta.json").exists()


def test_parse_run(trainer):
    spec = trainer.parse_run("sd-full:1e-5", steps=10, save_at=[5])
    assert (spec.loss, spec.params, spec.lr, spec.teacher) == ("sd", "full", 1e-5, "init")
    spec = trainer.parse_run("sd-full@self:1e-5", steps=10, save_at=[5])
    assert (spec.name, spec.teacher) == ("sd-full@self", "self")
    with pytest.raises(ValueError):
        trainer.parse_run("dpo-full:1e-5", steps=1, save_at=[])


# --- Every step, end to end, in --smoke mode ------------------------------------------------------


def test_steps_6_to_9_run_end_to_end_in_smoke_mode(
    tier1, step6, step7, step8, step9, tmp_path, monkeypatch
):
    monkeypatch.setattr(tier1, "SMOKE_ROOT", tmp_path)
    step6.main(["--smoke"])
    step7.main(["--smoke"])
    step9.main(["--smoke"])
    step8.main(["--smoke"])
    out = tmp_path / "results"
    s6 = json.loads((out / "step6_selfdistill.json").read_text())["result"]
    assert s6["prompt_check"]["teacher_ends_with_student_prompt"]
    assert abs(s6["untouched"]["kl"]["forward"]) < 1e-6
    s7 = json.loads((out / "step7_sequence.json").read_text())["result"]
    assert all(len(m["scores"]) == 4 for m in s7["methods"].values())
    s9 = json.loads((out / "step9_repair.json").read_text())["result"]
    s8 = json.loads((out / "step8_forgetting_law.json").read_text())["result"]
    assert {p["run"] for p in s6["points"]} >= {"sd-full", "sd-full@self"}
    assert len(s8["points"]) == len(s6["points"]) + 4 * 3 + len(s9["points"])
    assert s9["damaged"]["run"] == "sft-full" and s9["points"]
    for name in ("step6_trade.png", "step7_sequence.png", "step8_forgetting_law.png"):
        assert (out / name).stat().st_size > 0
    # Running a step again trains and evaluates nothing new: everything is cached.
    mtime = (tmp_path / "work" / "step6" / "sd-full" / "done.json").stat().st_mtime
    step6.main(["--smoke"])
    assert (tmp_path / "work" / "step6" / "sd-full" / "done.json").stat().st_mtime == mtime


def test_greedy_replies_do_not_depend_on_left_padding(torchio, tiny_model, char_tok):
    short, long = char_tok.encode("hi"), char_tok.encode("a much longer prompt here")
    together = torchio.generate_ids(tiny_model, char_tok, [short, long], 8)
    alone = [torchio.generate_ids(tiny_model, char_tok, [p], 8)[0] for p in (short, long)]
    assert together == alone


# --- The fixes after the first GPU run ------------------------------------------------------------
# Self-distillation with the student's own weights as teacher collapsed to repeated fragments
# with a loss of zero, and step 9 ran out of memory in the full-vocabulary reverse KL.


@pytest.mark.parametrize("chunk", [1, 3, 64])
def test_chunked_reverse_kl_equals_the_plain_one_in_value_and_gradient(
    distill, torchio, tiny_dir, chunk
):
    cpu = torch.device("cpu")
    student = torchio.load_model(tiny_dir, cpu)
    teacher = torchio.load_model(tiny_dir, cpu).eval().requires_grad_(False)
    with torch.no_grad():  # make the teacher different
        for p in teacher.parameters():
            p.add_(0.05 * torch.randn_like(p))
    prompts, replies = [[1, 2, 3], [4, 5]], [[6, 7, 8, 9], [10, 11]]
    sh, mask = torchio.answer_hidden(student, prompts, replies, 256)
    with torch.no_grad():
        th, _ = torchio.answer_hidden(teacher, [[99] + p for p in prompts], replies, 256)
    heads = (student.get_output_embeddings(), teacher.get_output_embeddings())
    chunked = distill.reverse_kl_chunked(sh, th, *heads, mask, chunk=chunk)
    chunked.backward()
    g_chunked = {n: p.grad.clone() for n, p in student.named_parameters() if p.grad is not None}
    student.zero_grad()
    sh, mask = torchio.answer_hidden(student, prompts, replies, 256)
    plain = distill.reverse_kl(
        torch.log_softmax(heads[0](sh), -1), torch.log_softmax(heads[1](th), -1), mask
    )
    plain.backward()
    assert torch.allclose(chunked, plain, atol=1e-6) and plain > 0
    for n, p in student.named_parameters():
        assert torch.allclose(g_chunked[n], p.grad, atol=1e-6), n
    assert all(p.grad is None for p in teacher.parameters())


def test_answer_logprobs_from_hidden_states_match_the_model_logits(torchio, tiny_model):
    with torch.no_grad():
        logp, _ = torchio.answer_logprobs(tiny_model, [[1, 2, 3]], [[4, 5]], 256)
        want = tiny_model(torch.tensor([[1, 2, 3, 4, 5]])).logits[0, 2:4].log_softmax(-1)
    assert torch.allclose(logp[0], want, atol=1e-5)


def test_degenerate_replies_are_counted(distill):
    stops = [256, 258]
    looping = [7, 8, 9] * 32  # 96 tokens, no stop: the first GPU run's replies looked like this
    normal = list(range(40)) + [258]
    assert distill.is_degenerate(looping, 96, stops)
    assert not distill.is_degenerate(normal, 96, stops)
    assert not distill.is_degenerate(list(range(96)), 96, stops)  # long but not repeating
    stats = distill.reply_stats([looping, normal], 96, stops)
    assert stats["degenerate_share"] == 0.5 and stats["hit_limit_share"] == 0.5


def test_collapse_is_detected_from_the_log(trainer):
    def entry(step, loss, share):
        return {"step": step, "loss": loss, "mean_reply_tokens": 96.0, "degenerate_share": share}

    healthy = [entry(s, 0.3, 0.0) for s in range(10, 200, 10)]
    assert trainer.collapse(healthy, 96) is None
    log = [entry(10, 0.5, 0.2), entry(20, 0.004, 0.95), entry(30, 0.0, 1.0), entry(40, 0.0, 1.0)]
    assert trainer.collapse(log, 96)["step"] == 40
    # Degenerate but still far from the teacher: not a collapse (yet), training goes on.
    assert trainer.collapse([entry(s, 2.0, 1.0) for s in (10, 20, 30)], 96) is None
    # The first GPU run's log has no degenerate_share: judged by reply length and loss.
    old = [{"step": s, "loss": 1e-8, "mean_reply_tokens": 96.0} for s in (90, 100, 110)]
    assert trainer.collapse(old, 96)["step"] == 110
    assert trainer.collapse([{"step": 10, "loss": 0.0}], 96) is None  # SFT logs never collapse


def test_a_collapsing_run_stops_and_says_so(
    trainer, distill, tiny_dir, char_tok, tmp_path, monkeypatch
):
    cpu = torch.device("cpu")

    def collapsed_sd_loss(model, teacher, tokenizer, examples, max_tokens):
        loss = sum(p.sum() for p in model.parameters()) * 0.0  # zero, with a gradient
        return loss, [[7, 8] * (max_tokens // 2) for _ in examples]

    monkeypatch.setattr(distill, "sd_loss", collapsed_sd_loss)
    spec = trainer.RunSpec(
        name="sd", loss="sd", params="full", lr=1e-3, steps=100, save_at=[10, 100], batch=2,
        max_tokens=16, teacher="self",
    )  # fmt: skip
    done = trainer.train_run(spec, tiny_dir, _examples(distill, char_tok), char_tok, tmp_path, cpu)
    # Logged at steps 1, 10 and 20: three degenerate entries in a row with zero loss.
    assert done["collapse"]["step"] == 20
    assert done["checkpoints"] == [10, 20] == trainer.saved_steps(tmp_path)
    assert done["log"][-1]["degenerate_share"] == 1.0


def test_self_distillation_needs_a_frozen_teacher_unless_asked_for_self(
    trainer, distill, tiny_dir, char_tok, tmp_path
):
    spec = trainer.parse_run("sd-full:1e-3", steps=2, save_at=[], batch=2, max_tokens=4)
    with pytest.raises(ValueError):
        trainer.train_run(
            spec, tiny_dir, _examples(distill, char_tok), char_tok, tmp_path, torch.device("cpu")
        )


def test_the_frozen_teacher_does_not_move_while_the_student_trains(
    trainer, distill, torchio, tiny_dir, char_tok, tmp_path
):
    cpu = torch.device("cpu")
    teacher = torchio.load_model(tiny_dir, cpu).eval().requires_grad_(False)
    before = _weights(teacher)
    spec = trainer.parse_run("sd-full:1e-2", steps=3, save_at=[], batch=2, max_tokens=4)
    trainer.train_run(
        spec, tiny_dir, _examples(distill, char_tok), char_tok, tmp_path, cpu, lambda: teacher
    )
    student = _weights(trainer.load_checkpoint(tmp_path / "step3", cpu))
    assert all(torch.equal(before[k], v) for k, v in _weights(teacher).items())
    assert any(not torch.equal(before[k], student[k]) for k in before)
