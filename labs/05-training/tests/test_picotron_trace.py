"""Step 2: the communication trace and the stand-ins, without running picotron."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.cpu


def test_summary_groups_one_step_and_skips_setup_calls(step2):
    records = [
        {
            "step": 2,
            "phase": "forward",
            "op": "all_reduce",
            "site": "tp.py:44 forward",
            "shape": [4, 128, 960],
            "bytes": 1_966_080,
            "group_size": 2,
        },
        {
            "step": 2,
            "phase": "forward",
            "op": "all_reduce",
            "site": "tp.py:44 forward",
            "shape": [4, 128, 960],
            "bytes": 1_966_080,
            "group_size": 2,
        },
        {
            "step": 2,
            "phase": "backward",
            "op": "all_reduce",
            "site": "tp.py:32 backward",
            "shape": [4, 128, 960],
            "bytes": 1_966_080,
            "group_size": 2,
        },
        {"step": 2, "phase": "forward", "op": "barrier", "site": "x", "group_size": 2},
        {
            "step": 1,
            "phase": "forward",
            "op": "all_reduce",
            "site": "tp.py:44 forward",
            "shape": [1],
            "bytes": 4,
            "group_size": 2,
        },
    ]
    rows = step2.summarize({"records": records}, step=2)
    assert [(r["phase"], r["site"], r["count"]) for r in rows] == [
        ("forward", "tp.py:44 forward", 2),
        ("backward", "tp.py:32 backward", 1),
    ]
    assert rows[0]["bytes_each"] == 1_966_080


def test_summary_lists_point_to_point_ops(step2):
    rec = {
        "step": 2,
        "phase": "forward",
        "op": "batch_isend_irecv",
        "site": "pp.py:29 x",
        "ops": [{"op": "isend", "shape": [4, 128, 960], "bytes": 100, "peer": 1}],
    }
    (row,) = step2.summarize({"records": [rec]}, step=2)
    assert row["what"] == "isend (4, 128, 960) peer 1" and row["bytes_each"] == 100


def test_ranks_shown_are_rank_0_and_the_last_stage(step2):
    ranks = [
        {"rank": r, "coords": {"dp": r // 4, "pp": (r // 2) % 2, "tp": r % 2}} for r in range(8)
    ]
    assert [r["rank"] for r in step2.ranks_to_show(ranks)] == [0, 2]
    no_pp = [{"rank": r, "coords": {"dp": r, "pp": 0, "tp": 0}} for r in range(2)]
    assert [r["rank"] for r in step2.ranks_to_show(no_pp)] == [0]


def test_describe_reads_point_to_point_ops(picotron_launch):
    def isend():
        pass

    op = SimpleNamespace(op=isend, tensor=torch.zeros(2, 3), peer=5)
    info = picotron_launch.describe("batch_isend_irecv", ([op],), {})
    assert info == {"ops": [{"op": "isend", "shape": [2, 3], "bytes": 24, "peer": 5}]}


def test_phase_follows_step_backward_and_optimizer(picotron_launch):
    state = picotron_launch.state
    saved = dict(state)
    try:
        state.update(step=0, forward=1, backward=0, optimizer=0)
        assert picotron_launch.phase() == "setup"
        state.update(step=1)
        assert picotron_launch.phase() == "forward"
        state.update(forward=0)
        assert picotron_launch.phase() == "between"
        state.update(backward=1)
        assert picotron_launch.phase() == "backward"
        state.update(backward=0, optimizer=1)
        assert picotron_launch.phase() == "optimizer"
    finally:
        state.update(saved)


@pytest.mark.parametrize(
    "module,name",
    [
        ("flash_attn.flash_attn_interface", "flash_attn_func"),
        ("flash_attn.layers.rotary", "apply_rotary_emb"),
        ("flash_attn.ops.triton.layer_norm", "layer_norm_fn"),
        ("wandb", "init"),
    ],
)
def test_stand_ins_import_but_refuse_to_run(picotron_launch, module, name, monkeypatch):
    monkeypatch.syspath_prepend(str(picotron_launch.SHIMS))
    for cached in [m for m in sys.modules if m.split(".")[0] in ("flash_attn", "wandb")]:
        monkeypatch.delitem(sys.modules, cached)
    fn = getattr(importlib.import_module(module), name)
    with pytest.raises(RuntimeError, match="stand-in"):
        fn()
