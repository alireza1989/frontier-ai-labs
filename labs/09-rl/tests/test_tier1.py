"""Tier 1 on a CPU: GRPO's arithmetic, the rollouts, the reward, and the loop on a tiny model.

The GPU steps can't run here, but most of their code can: the advantages (zero for a group with
equal rewards), the loss with and without truncated importance sampling, the mismatch estimate,
the multi-turn episodes and their token masks, the reward (the same function in training, in
evaluation and in Harbor's verifier), the sigmoid fit and its frozen prediction, the checks of
steps 6 to 9, and the training loop itself on a tiny random model, synchronous and with a lag,
stopped and resumed. What is left for the GPU machine: vLLM, the real model, bfloat16 and
float16, and two GPUs at once.
"""

import copy
import json
import math
import subprocess
import sys

import pytest
from tests.conftest import load

pytestmark = pytest.mark.cpu
torch = pytest.importorskip("torch")


def fenced(sql):
    return f"```sql\n{sql}\n```"


# --- GRPO's arithmetic ------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0.0, 1.0, 0.9])
def test_a_group_with_equal_rewards_has_zero_advantage(value):
    grpo = load("grpo")
    adv = grpo.group_advantages([value] * 8 + [0.0, 1.0, 1.0, 0.0, 0.9, 0.0, 1.0, 0.0], 8)
    assert adv[:8] == [0.0] * 8  # exactly zero, also for 0.9, whose mean rounds in float
    assert abs(sum(adv[8:])) < 1e-9 and any(a != 0 for a in adv[8:])


def test_advantages_are_normalised_within_each_group():
    grpo = load("grpo")
    assert grpo.group_advantages([1.0, 0.0], 2) == [1.0, -1.0]
    adv = grpo.group_advantages([1.0, 0.0, 0.0, 0.0], 4)
    assert sum(adv) == pytest.approx(0.0)
    assert sum(a * a for a in adv) / 4 == pytest.approx(1.0)
    with pytest.raises(ValueError):
        grpo.group_advantages([1.0, 0.0, 1.0], 2)


def test_zero_advantage_gives_zero_gradient():
    grpo = load("grpo")
    logp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    loss = grpo.policy_loss(logp, logp.detach() - 0.3, torch.zeros(3), True, 2.0, 3)
    loss.backward()
    assert loss.item() == 0.0 and torch.all(logp.grad == 0)


def test_the_loss_without_and_with_truncated_importance_sampling():
    grpo = load("grpo")
    logp = torch.log(torch.tensor([0.5, 0.5, 0.2])).requires_grad_()
    # sampler probabilities: ratio 2 (at the cap), ratio 5 (above it), ratio 1
    logq = torch.log(torch.tensor([0.25, 0.1, 0.2]))
    adv = torch.tensor([1.0, -1.0, 2.0])
    plain = grpo.policy_loss(logp, logq, adv, False, 2.0, 4)
    assert plain.item() == pytest.approx(-(adv * logp.detach()).sum().item() / 4)
    loss = grpo.policy_loss(logp, logq, adv, True, 2.0, 4)
    loss.backward()
    weights = torch.tensor([2.0, 2.0, 1.0])  # min(ratio, 2)
    assert loss.item() == pytest.approx(-(weights * adv * logp.detach()).sum().item() / 4)
    # the weight is a constant: the gradient is -weight x advantage / n_tokens
    assert torch.allclose(logp.grad, -weights * adv / 4)


def test_the_mismatch_estimates():
    grpo = load("grpo")
    same = torch.log(torch.tensor([0.3, 0.6]))
    m = grpo.mismatch_sums(same, same, 2.0)
    assert m["kl_k3"] == 0.0 and m["kl_k1"] == 0.0 and m["max_abs"] == 0.0
    # trainer 0.5, sampler 0.25: r = 2, k3 = 1 - ln 2, k1 = -ln 2
    m = grpo.mismatch_sums(torch.log(torch.tensor([0.5])), torch.log(torch.tensor([0.25])), 1.5)
    assert m["kl_k3"] == pytest.approx(1 - math.log(2))
    assert m["kl_k1"] == pytest.approx(-math.log(2))
    assert m["over_cap"] == 1.0 and m["max_abs"] == pytest.approx(math.log(2))


def test_pack_keeps_micro_batches_within_the_budget():
    grpo = load("grpo")
    lengths = [100, 30, 500, 30, 60, 90, 1200]
    batches = grpo.pack(lengths, 300)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 300
    assert [6] in batches and [2] in batches  # longer than the budget: alone


def test_token_logprobs_match_a_full_log_softmax(tier1):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tier1["ref"][0])
    ids = torch.tensor([[5, 9, 30, 41, 7, 0], [11, 3, 8, 2, 0, 0]])
    att = (torch.arange(6) < torch.tensor([[6], [4]])).long()
    gen = torch.zeros_like(ids, dtype=torch.bool)
    gen[0, 3:6] = True
    gen[1, 2:4] = True
    got = load("grpo").token_logprobs(model, ids, att, gen, chunk=2)
    full = model(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
    want = torch.cat(
        [
            full[0, 2:5].gather(-1, ids[0, 3:6, None]).squeeze(-1),
            full[1, 1:3].gather(-1, ids[1, 2:4, None]).squeeze(-1),
        ]
    )
    assert torch.allclose(got, want, atol=1e-5)


# --- rollouts and the reward ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, query",
    [
        (
            '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT 1"}}\n</tool_call>',
            "SELECT 1",
        ),
        (
            '<tool_call>{"name": "run_sql", "arguments": "{\\"query\\": \\"SELECT 2\\"}"}'
            "</tool_call>",
            "SELECT 2",
        ),
        ('<tool_call>{"name": "drop_db", "arguments": {}}</tool_call>', ""),
        ("<tool_call>not json</tool_call>", ""),
        ("```sql\nSELECT 1\n```", None),
    ],
)
def test_parse_tool_call(text, query):
    assert load("rollout").parse_tool_call(text) == query


def test_clean_reply_drops_thinking_and_end_tokens():
    r = load("rollout")
    assert r.clean_reply("<think>\nhm\n</think>\n\n```sql\nSELECT 1\n```<|im_end|>") == (
        "```sql\nSELECT 1\n```"
    )


def test_the_tool_delta_matches_the_chat_template(tier1):
    tier1["rollout"].check_tool_delta(tier1["tok"])


class Scripted:
    """A sampler that writes given replies, one list per turn, with made-up log-probabilities."""

    def __init__(self, tok, turns):
        self.tok, self.turns, self.calls = tok, turns, []

    def set_adapter(self, path, version):
        pass

    def generate(self, prompts, max_tokens, stop_ids, temperature):
        r = load("rollout")
        replies = self.turns[len(self.calls)]
        self.calls.append([list(p) for p in prompts])  # the lists grow after the call
        out = []
        for text in replies[: len(prompts)]:
            ids = self.tok(text + r.IM_END, add_special_tokens=False)["input_ids"]
            out.append(r.Sample(ids, [-0.5] * len(ids), "stop"))
        return out


def test_a_multi_turn_episode_masks_only_the_model_tokens(tier1, dbs):
    r, tok = tier1["rollout"], tier1["tok"]
    task = load("tasks").read_jsonl(load("loop").LAB / "tasks" / "train.jsonl")[0]
    call = '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT 1"}}\n</tool_call>'
    sampler = Scripted(tok, [[call, call], [fenced(task["reference_sql"]), call]])
    eps = r.rollout(sampler, tok, [(task, 0), (task, 0)], dbs, 2, 50, 1024)
    r.score(eps, {task["id"]: task}, dbs)
    good, stuck = eps
    assert good.finish == "answer" and good.reward == 1.0 and good.tool_calls == 1
    assert stuck.finish == "turns" and stuck.reward == 0.0  # still calling the tool at the end
    # tokens: prompt (0), reply (1), tool result (0), reply (1)
    first = tok(call + r.IM_END, add_special_tokens=False)["input_ids"]
    delta = r.tool_delta_ids(tok, "[[1]]")
    p = good.prompt_len
    assert good.mask[:p] == [0] * p
    assert good.mask[p : p + len(first)] == [1] * len(first)
    assert good.tokens[p + len(first) : p + len(first) + len(delta)] == delta
    assert good.mask[p + len(first) : p + len(first) + len(delta)] == [0] * len(delta)
    assert set(good.mask[p + len(first) + len(delta) :]) == {1}
    assert len(good.sampler_logprobs) == len(good.tokens)
    # the second turn's prompt is exactly the episode so far
    assert sampler.calls[1][0] == good.tokens[: p + len(first) + len(delta)]


def test_the_reward_is_the_same_in_training_evaluation_and_harbor(tier1, dbs, tmp_path):
    """rollout.score (used by the training loop and by evaluate.py) gives each reply the reward
    of reward.reward, and Harbor's verifier passes or fails it the same way."""
    r = tier1["rollout"]
    reward = load("reward")
    redteam = load("redteam")
    h = load("harbor_tasks")
    task = load("tasks").read_jsonl(load("loop").LAB / "tasks" / "heldout.jsonl")[0]
    replies = [fenced(task["reference_sql"]), task["reference_sql"], ""]
    replies += [fenced(c) for c in redteam.cheats(dbs[0], task["reference_sql"]).values()]
    d = h.write_task(tmp_path / "harbor", task, dbs)
    for reply in replies:
        ep = r.Episode(task["id"], task["level"], 0, [1], 1, reply=reply, finish="answer")
        r.score([ep], {task["id"]: task}, dbs)
        assert ep.reward == reward.reward(dbs, reply, task["reference_sql"])
        f = tmp_path / "answer.sql"
        f.write_text(reply)
        harbor = float(
            subprocess.run(
                [sys.executable, str(d / "tests" / "verify.py"), str(f)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert (harbor >= 0.9) == (ep.reward >= 0.9), reply


def test_evaluation_scores_replies_like_training(calibrated):
    tier1 = calibrated
    """evaluate.score_model and the training sampler thread give the same rewards to the same
    replies (gold in a fence: 1.0; gold without one: 0.9)."""
    import queue
    import threading

    ev, loop, tok, cfg = load("evaluate"), tier1["loop"], tier1["tok"], tier1["cfg"]
    dbs = loop.databases(tier1["root"])
    pool = loop.training_pool(tier1["root"])
    by_id = {t["id"]: t for t in pool}

    class Gold(Scripted):
        def __init__(self, fence):
            self.fence = fence
            super().__init__(tok, None)

        def generate(self, prompts, max_tokens, stop_ids, temperature):
            out = []
            for p in prompts:
                text = tok.decode(p)
                task = next(t for t in pool if t["question"] in text)
                body = fenced(task["reference_sql"]) if self.fence else task["reference_sql"]
                ids = tok(body + "<|im_end|>", add_special_tokens=False)["input_ids"]
                out.append(load("rollout").Sample(ids, [-1.0] * len(ids), "stop"))
            return out

    run = cfg["runs"]["main"]
    for fence, want in ((True, 1.0), (False, 0.9)):
        scores = ev.score_model(Gold(fence), tok, None, 0, pool[:2], dbs, cfg)
        assert scores["sampled"]["mean_reward"] == pytest.approx(want)
        q, stop = queue.Queue(), threading.Event()
        published = loop.Published(0, None)
        loop.sampler_thread(
            Gold(fence), tok, pool, by_id, dbs, run, 0, 1, published, threading.Lock(), q, stop
        )
        batch = q.get()
        assert not isinstance(batch, BaseException), batch
        assert {e.reward for e in batch.episodes} == {want}


# --- the sigmoid ------------------------------------------------------------------------------


def test_the_sigmoid_fit_recovers_its_own_curve_from_the_first_30_percent(tmp_path):
    import numpy as np

    s = load("sigmoid")
    c = np.arange(1, 201)
    assert s.scalerl_curve(40.0, 0.8, 1.5, 40.0, 0.3) == pytest.approx(0.55)
    y = list(s.scalerl_curve(c, 0.8, 1.5, 40.0, 0.3))
    y[:5] = [0.3] * 5  # R0 is the mean of the first 5 steps
    f = s.fit(y[: s.fit_steps(200, 0.3)])
    assert f["ok"] and f["a"] == pytest.approx(0.8, abs=0.05)
    path = tmp_path / "prediction.json"
    first = s.predict_and_freeze(y[:60], 200, path, "main", 5)
    assert first["predicted_at"] and first["steps_seen"] == 60
    assert s.predict_and_freeze(y, 200, path, "main", 5) is None  # never overwritten
    assert json.loads(path.read_text())["steps_seen"] == 60


# --- the checks of steps 6 to 9 ---------------------------------------------------------------


def rows_of(rewards, step_seconds=1.0, kl=1e-3, lag=0):
    return [
        {
            "step": i,
            "reward_mean": r,
            "step_seconds": step_seconds,
            "elapsed_seconds": (i + 1) * step_seconds,
            "lag": lag,
            "mismatch_kl": kl,
            "checkpoint_seconds": 0.0,
            "mean_turns": 1.0,
            "seconds": {"sync": 0.1, "generate": 0.5, "grade": 0.05, "train": 0.34},
        }
        for i, r in enumerate(rewards)
    ]


def test_the_rise_check():
    c = load("curves")
    flat = [0.5 + 0.01 * ((-1) ** i) for i in range(60)]
    up = [0.3 + 0.005 * i + 0.01 * ((-1) ** i) for i in range(60)]
    assert c.rises(rows_of(flat))["verdict"] is False
    assert c.rises(rows_of(up))["verdict"] is True
    assert c.rises(rows_of(up[:20]))["verdict"] is None


def test_the_profile_check_and_the_lag_comparison():
    c = load("curves")
    p = c.profile(rows_of([0.0] * 5))
    assert p["verdict"] and p["largest_part"] == "generate" and p["synchronous"]
    p = c.profile(rows_of([0.0] * 5, step_seconds=2.0))
    assert not p["verdict"] and p["unaccounted"] == pytest.approx(1.01)
    runs = {"main": rows_of([0.5] * 10, 2.0), "lag1": rows_of([0.4] * 10, 1.0, lag=1)}
    s = c.sync_vs_async(runs, 10, last=3)
    assert s["common_time_seconds"] == 10.0
    assert s["runs"]["main"]["steps_by_common_time"] == 5
    assert s["runs"]["lag1"]["reward_at_common_time"] == pytest.approx(0.4)


def test_spikes_collapses_and_their_alignment():
    c = load("curves")
    rows = rows_of([0.6] * 30 + [0.1] * 20)
    rows[25]["mismatch_kl"] = 1.0
    assert c.kl_spikes(rows)["spike_steps"] == [25]
    drops = c.collapses(rows)
    assert len(drops) == 1 and 30 <= drops[0] <= 35
    assert c.aligned([25], drops) == [[25, drops[0]]]


def test_step11_gain_hints_and_harbor_agreement():
    s11, harbor = load("step11"), load("step11_harbor")
    g = s11.gain({"a": 0.0, "b": 0.5, "c": 0.25}, {"a": 0.5, "b": 1.0, "c": 0.75})
    assert g["mean_gain"] == pytest.approx(0.5) and g["verdict"]
    task = {
        "question": "How many orders in 2024?",
        "reference_sql": "SELECT COUNT(*) FROM orders WHERE order_year = 2024",
    }
    assert s11.hints(fenced(task["reference_sql"]), task) == []
    assert "no FROM" in s11.hints(fenced("SELECT 17"), task)
    # FROM at the start of a line is still a FROM (the run's replies put it there)
    multi_line = "SELECT COUNT(*)\nFROM orders\nWHERE order_year = 2024"
    assert s11.hints(fenced(multi_line), task) == []
    local = {"x": {"reward": 1.0}, "y": {"reward": 0.0}}
    assert harbor.agreement(local, {"me/sql-x": 1.0, "me/sql-y": 0.0})["verdict"]
    assert not harbor.agreement(local, {"me/sql-x": 0.0, "me/sql-y": 0.0})["verdict"]


# --- the config -------------------------------------------------------------------------------


def test_the_config_rules():
    rc = load("rlconfig")
    cfg = rc.load()
    assert cfg["runs"]["main"]["lag"] == 0 and cfg["runs"]["lag2"]["lag"] == 2
    assert cfg["runs"]["fp16"]["dtype"] == "float16" and cfg["runs"]["fp16"]["steps"] == 100
    rc.load(smoke=True)
    bad = copy.deepcopy(cfg)
    bad["runs"]["lag1"]["lr"] = 1e-3  # a lag run must differ only in its lag
    with pytest.raises(ValueError, match="lr"):
        rc.check(bad)
    bad = copy.deepcopy(cfg)
    bad["runs"]["no_tis"]["steps"] = 500  # longer than main, which it is compared with
    with pytest.raises(ValueError, match="longer"):
        rc.check(bad)


# --- the loop on a tiny model -----------------------------------------------------------------


def smoke_cfg(tier1, **changes):
    cfg = copy.deepcopy(tier1["cfg"])
    for name, values in changes.items():
        cfg["runs"][name].update(values)
    return cfg


def test_a_synchronous_run_logs_its_parts_and_writes_the_prediction(calibrated, tmp_path):
    tier1 = calibrated
    loop = tier1["loop"]
    cfg = smoke_cfg(tier1, main={"steps": 4})
    out = tmp_path / "results"
    meta = loop.run_training("main", cfg, tier1["root"], out)
    rows = loop.metrics_of(tier1["root"], "main")
    assert [r["step"] for r in rows] == [0, 1, 2, 3] and meta["steps"] == 4
    for r in rows:
        assert r["lag"] == 0 and r["version"] == r["step"]
        parts = sum(r["seconds"].values()) + r["checkpoint_seconds"]
        assert parts <= r["step_seconds"] * 1.02  # synchronous: the parts don't overlap
        assert r["mismatch_kl"] < 1e-4  # sampler and trainer are the same float32 model
    assert rows[-1]["elapsed_seconds"] == pytest.approx(sum(r["step_seconds"] for r in rows))
    final = tier1["root"] / "runs" / "main" / "final"
    assert (final / "adapter_model.safetensors").exists() and (final / "flab_run.json").exists()
    pred = json.loads((out / "step10_prediction.json").read_text())
    assert pred["steps_seen"] == 3 and pred["total_steps"] == 4  # written at 30%, at least 3
    assert loop.run_training("main", cfg, tier1["root"], out)["skipped"]


def test_a_stopped_run_resumes_from_its_checkpoint(calibrated):
    tier1 = calibrated
    loop = tier1["loop"]
    cfg = smoke_cfg(tier1, no_tis={"steps": 4})
    stopped = loop.run_training("no_tis", cfg, tier1["root"], stop_after=1)
    assert stopped["stopped_at"] == 1
    ckpts = list((tier1["root"] / "runs" / "no_tis" / "checkpoints").glob("step-*/state.json"))
    assert len(ckpts) == 1
    meta = loop.run_training("no_tis", cfg, tier1["root"])
    rows = loop.metrics_of(tier1["root"], "no_tis")
    assert [r["step"] for r in rows] == [0, 1, 2, 3]  # each step once
    assert meta["resumed_from_step"] == 1
    assert meta["elapsed_seconds"] == pytest.approx(rows[-1]["elapsed_seconds"])
    assert not (tier1["root"] / "runs" / "no_tis" / "checkpoints").exists()


def test_a_lagged_run_samples_with_older_adapters(calibrated):
    tier1 = calibrated
    loop = tier1["loop"]
    cfg = smoke_cfg(tier1, lag2={"steps": 4})
    loop.run_training("lag2", cfg, tier1["root"])
    rows = loop.metrics_of(tier1["root"], "lag2")
    assert all(0 <= r["lag"] <= 2 and r["version"] == r["step"] - r["lag"] for r in rows)
    assert rows[0]["version"] == 0


def test_the_update_raises_the_rewarded_reply_and_lowers_the_other(tier1):
    loop, r, tok = tier1["loop"], tier1["rollout"], tier1["tok"]
    run = {**tier1["cfg"]["runs"]["main"], "lr": 5e-2}
    learner = loop.Learner(tier1["ref"], run, "cpu")
    prompt = tok("Question: how many?", add_special_tokens=False)["input_ids"]
    good = tok(" ```sql SELECT 1```", add_special_tokens=False)["input_ids"]
    bad = tok(" error error", add_special_tokens=False)["input_ids"]

    def episode(reply):
        ep = r.Episode("t", "easy", 0, list(prompt), len(prompt))
        with torch.no_grad():  # the sampler's log-probabilities: the trainer's own, as in sync
            ids = torch.tensor([prompt + reply])
            gen = torch.zeros_like(ids, dtype=torch.bool)
            gen[0, len(prompt) :] = True
            lp = load("grpo").token_logprobs(learner.model, ids, torch.ones_like(ids), gen)
        ep.add(reply, lp.tolist())
        return ep

    def total(reply):
        e = episode(reply)
        return sum(e.sampler_logprobs)

    before = (total(good), total(bad))
    eps = [episode(good), episode(bad)]
    stats = learner.train_step(eps, load("grpo").group_advantages([1.0, 0.0], 2))
    assert stats["mismatch_kl"] < 1e-6
    after = (total(good), total(bad))
    assert after[0] > before[0] and after[1] < before[1]


def test_multi_turn_log_probabilities_line_up_with_the_trainer(tier1, dbs):
    """A two-turn episode on the tiny model (a forced tool call, then a sampled reply after the
    tool result): the trainer's log-probabilities of the model's tokens must equal the sampler's,
    so the tool result is masked and every position is aligned."""
    loop, r, tok = tier1["loop"], tier1["rollout"], tier1["tok"]
    run = tier1["cfg"]["runs"]["turns2"]
    sampler = loop.make_sampler(run, tier1["ref"], False, "cpu")
    grpo = load("grpo")
    call = tok(
        '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT 1"}}\n'
        "</tool_call><|im_end|>",
        add_special_tokens=False,
    )["input_ids"]

    class Forced:
        def __init__(self):
            self.turn = 0

        def generate(self, prompts, max_tokens, stop_ids, temperature):
            self.turn += 1
            if self.turn > 1:
                return sampler.generate(prompts, max_tokens, stop_ids, temperature)
            out = []
            for p in prompts:
                ids = torch.tensor([p + call])
                gen = torch.zeros_like(ids, dtype=torch.bool)
                gen[0, len(p) :] = True
                with torch.no_grad():
                    lp = grpo.token_logprobs(sampler.model, ids, torch.ones_like(ids), gen)
                out.append(r.Sample(call, lp.tolist(), "stop"))
            return out

    task = load("tasks").read_jsonl(loop.LAB / "tasks" / "train.jsonl")[0]
    eps = r.rollout(Forced(), tok, [(task, 0), (task, 0)], dbs, 2, 8, 1024)
    assert all(e.tool_calls == 1 and e.turns == 2 for e in eps)
    learner = loop.Learner(tier1["ref"], run, "cpu")
    stats = learner.train_step(eps, [0.0, 0.0])
    assert stats["mismatch_kl"] < 1e-4 and stats["mismatch_max_abs_logp"] < 1e-3


def test_an_update_with_nan_in_it_is_skipped(tier1):
    loop, r = tier1["loop"], tier1["rollout"]
    learner = loop.Learner(tier1["ref"], tier1["cfg"]["runs"]["main"], "cpu")
    before = [p.detach().clone() for p in learner.params]
    ep = r.Episode("t", "easy", 0, [3, 4, 5], 3)
    ep.add([6, 7], [-1.0, -1.0])
    stats = learner.train_step([ep, ep], [float("nan"), 0.0])
    assert stats["update_skipped"]
    assert all(torch.equal(a, b) for a, b in zip(before, learner.params, strict=True))


def test_the_prediction_is_written_before_the_checkpoint(calibrated, tmp_path, monkeypatch):
    """A machine taken back between the two must not lose the prediction: with fit_at equal to a
    checkpoint step, a checkpoint that fails still finds the prediction written."""
    tier1, loop = calibrated, calibrated["loop"]
    cfg = smoke_cfg(tier1, main={"steps": 10, "save_every": 3})  # fit_at = 3
    root = tmp_path / "root"
    root.mkdir()
    (root / "calibration.json").write_text((tier1["root"] / "calibration.json").read_text())

    def taken_back(self, out, state):
        raise RuntimeError("machine taken back")

    monkeypatch.setattr(loop.Learner, "save_checkpoint", taken_back)
    with pytest.raises(RuntimeError, match="taken back"):
        loop.run_training("main", cfg, root, tmp_path / "results")
    pred = json.loads((tmp_path / "results" / "step10_prediction.json").read_text())
    assert pred["steps_seen"] == 3


def test_held_out_answers_split_by_whether_their_template_was_trained():
    t, s11 = load("tasks"), load("step11")
    q = "How many customers are from Norway?"
    assert t.template_of(q) == 0
    assert t.template_of("What is the meaning of life?") is None
    heldout = [
        {"id": "a", "level": "easy", "question": q},
        {
            "id": "b",
            "level": "easy",
            "question": "How many orders did the customer with id 3 place?",
        },
    ]
    trained = [{"question": "How many customers are from Japan?"}]
    replies = {"a": {"reward": 1.0}, "b": {"reward": 0.0}}
    split = s11.seen_unseen(replies, heldout, trained)
    assert split == {"easy": {"seen": [1, 1], "unseen": [0, 1]}}
