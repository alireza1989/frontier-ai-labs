"""Step 3: Muon against Keller Jordan's reference, the parameter split, and training."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu

STEP3_RESULT = Path(__file__).parent.parent / "results" / "step3_muon_vs_adamw_mps.json"


@pytest.fixture(scope="module")
def reference():
    """Keller Jordan's Muon package, a dev dependency; only the tests that use it skip."""
    return pytest.importorskip("muon")


@pytest.mark.parametrize("shape", [(64, 64), (96, 32), (32, 96), (384, 1536)])
def test_newton_schulz_matches_the_reference(muon, reference, shape):
    G = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    assert torch.equal(muon.newton_schulz(G), reference.zeropower_via_newtonschulz5(G, 5))


def test_newton_schulz_moves_singular_values_near_one(muon):
    """The reference describes the result as U S' V^T with S' roughly in (0.5, 1.5)."""
    G = torch.randn(96, 384, generator=torch.Generator().manual_seed(1)) * 7.0
    s = torch.linalg.svdvals(muon.newton_schulz(G).float())
    assert s.min() > 0.5 and s.max() < 1.5
    s_in = torch.linalg.svdvals(G)
    assert s_in.max() / s_in.min() > 2  # the input was far from orthogonal


def test_muon_takes_the_same_steps_as_the_reference(muon, reference):
    gen = torch.Generator().manual_seed(2)
    shapes = [(48, 24), (24, 48), (32, 32)]
    mine = [torch.nn.Parameter(torch.randn(*s, generator=gen)) for s in shapes]
    theirs = [torch.nn.Parameter(p.detach().clone()) for p in mine]
    opt_mine = muon.Muon(mine, lr=0.02, weight_decay=0.1)
    opt_ref = reference.SingleDeviceMuon(theirs, lr=0.02, weight_decay=0.1)
    for _ in range(5):
        for a, b in zip(mine, theirs, strict=True):
            g = torch.randn(a.shape, generator=gen)
            a.grad, b.grad = g.clone(), g.clone()
        opt_mine.step()
        opt_ref.step()
    for a, b in zip(mine, theirs, strict=True):
        assert torch.equal(a, b)


def test_muon_refuses_anything_but_matrices(muon):
    with pytest.raises(ValueError):
        muon.Muon([torch.nn.Parameter(torch.zeros(4))])


def test_split_puts_only_hidden_matrices_on_muon(muon, gpt):
    """The course: Muon is for 2D hidden weights; embeddings, head and gains stay on AdamW."""
    model = gpt.GPT(gpt.GPTConfig(seq=16, d_model=32, layers=2, heads=2))
    hidden, rest = muon.split_params(model)
    names = {id(p): n for n, p in model.named_parameters()}
    assert len(hidden) + len(rest) == len(list(model.parameters()))
    assert all(p.ndim == 2 and names[id(p)].startswith("blocks.") for p in hidden)
    rest_names = {names[id(p)] for p in rest}
    assert {"tok_emb.weight", "pos_emb.weight", "head.weight", "norm.weight"} <= rest_names
    assert all(n.endswith("norm.weight") or "emb" in n or n == "head.weight" for n in rest_names)
    assert len(hidden) == 2 * 4  # qkv, attn_out, mlp_in, mlp_out in each of 2 blocks


def test_schedule_warms_up_then_decays_to_zero(train):
    f = [train.lr_factor(s, 100, 0.05) for s in range(100)]
    assert f[0] == pytest.approx(0.2) and f[4] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[4:], f[5:], strict=False))
    assert f[-1] == pytest.approx(1 / 95)


def test_steps_to_reach_interpolates_in_log_steps(step3):
    points = [(500, 2.0), (1000, 1.5), (2000, 1.2)]
    assert step3.steps_to_reach(points, 1.5) == pytest.approx(1000)
    assert step3.steps_to_reach(points, 1.75) == pytest.approx(math.sqrt(500 * 1000))
    assert step3.steps_to_reach(points, 2.5) is None  # even the shortest run beats it
    assert step3.steps_to_reach(points, 1.0) is None  # no run reaches it


def test_windows_shift_targets_by_one_byte(data):
    arr = np.arange(200, dtype=np.uint8)
    x, y = data.Windows(arr, seq=8, batch=4, seed=0).next("cpu")
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    vx, vy = data.fixed_windows(arr, seq=8, count=3)
    assert torch.equal(vx[0], torch.arange(8)) and torch.equal(vy[0], torch.arange(1, 9))


@pytest.mark.parametrize("optimizer,lr", [("adamw", 3e-3), ("muon", 0.03)])
def test_a_tiny_model_learns_with_both_optimizers(train, gpt, data, optimizer, lr):
    text = (b"the cat sat on the mat. " * 400) + b"\0"
    arr = np.frombuffer(text, dtype=np.uint8)
    cfg = gpt.GPTConfig(seq=16, d_model=32, layers=1, heads=2)
    val = data.fixed_windows(arr, cfg.seq, 8)
    run = train.RunConfig(optimizer, lr, steps=60, batch=8, eval_every=20)
    result = train.train(run, cfg, arr, val, "cpu", log=lambda *a: None)
    assert not result.diverged
    assert result.val_loss[-1] < 0.5 * math.log(256)  # well below a uniform guess


def test_byte_baselines(byte_baselines):
    rng = np.random.default_rng(0)
    uniform = rng.integers(0, 256, 200_000).astype(np.uint8)
    assert byte_baselines.cross_entropy(uniform, uniform, 0) == pytest.approx(
        math.log(256), abs=0.01
    )
    # In "abab..." the previous byte gives the next one away; frequencies alone don't.
    ab = np.frombuffer(b"ab" * 50_000, dtype=np.uint8)
    assert byte_baselines.cross_entropy(ab, ab, 0) == pytest.approx(math.log(2), abs=0.01)
    assert byte_baselines.cross_entropy(ab, ab, 1) < 0.01


def test_tuning_budget_check_on_the_committed_run(step3):
    """The check passes on the saved MPS run, and fails when a run is missing or cut short."""
    result = json.loads(STEP3_RESULT.read_text())["result"]
    sweep, budgets = result["sweep"], result["budget_runs"]
    assert step3.same_tuning_budget(sweep, budgets)

    shorter = copy.deepcopy(sweep)
    shorter["muon"][0]["steps"] = 500
    shorter["muon"][0]["curve"]["step"][-1] = 500
    assert not step3.same_tuning_budget(shorter, budgets)

    fewer = copy.deepcopy(sweep)
    fewer["muon"].pop()
    assert not step3.same_tuning_budget(fewer, budgets)

    cut_short = copy.deepcopy(budgets)
    run = cut_short["adamw"]["2000"]
    run["curve"]["step"] = run["curve"]["step"][:-1]
    assert not step3.same_tuning_budget(sweep, cut_short)

    diverged = copy.deepcopy(sweep)
    diverged["adamw"][-1].update(diverged=True, final_val_loss=None)
    diverged["adamw"][-1]["curve"]["step"] = [0, 50]
    assert step3.same_tuning_budget(diverged, budgets)  # a diverged run still used its slot
