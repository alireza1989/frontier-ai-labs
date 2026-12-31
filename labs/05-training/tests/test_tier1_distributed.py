"""Tier 1's training code on the CPU, with 2 processes and the gloo backend.

On a CPU everything runs in float32, so the layouts can be compared exactly: DDP, FSDP2
replicating and FSDP2 sharding, with and without activation checkpointing, must take the
same steps as one process training on the whole batch. The layouts change where the
numbers live and when they move, not the numbers. Float8 is emulated on the CPU, so its
check is only that it runs and stays close.
"""

import json
import os
import socket
import sys

import pytest
import torch
import torch.multiprocessing as mp
from conftest import CODE

pytestmark = pytest.mark.cpu

COMMON = [
    "--model", "tiny", "--seq", "32", "--steps", "3", "--measure-from", "1",
    "--eval-every", "3", "--eval-windows", "4", "--synthetic", "--device", "cpu",
    "--no-compile",
]  # fmt: skip
CONFIGS = {
    "ddp-none": ["--layout", "ddp"],
    "ddp-full": ["--layout", "ddp", "--ac", "full"],
    "replicate-none": ["--layout", "replicate"],
    "replicate-full": ["--layout", "replicate", "--ac", "full"],
    "fsdp-none": ["--layout", "fsdp"],
    "fsdp-full": ["--layout", "fsdp", "--ac", "full"],
    "fsdp-float8": ["--layout", "fsdp", "--precision", "float8"],
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, ports, runs, package):
    import importlib

    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1",
        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
    )
    trainer = importlib.import_module(f"{package}.trainer")
    for port, argv in zip(ports, runs, strict=True):
        os.environ["MASTER_PORT"] = str(port)
        trainer.main(argv)


def spawn(world, runs):
    ports = [free_port() for _ in runs]
    mp.spawn(_worker, args=(world, ports, runs, CODE), nprocs=world, join=True)


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    """Every config on 2 processes with 2 sequences each, and the reference: 1 process
    with the same 4 sequences per step."""
    root = tmp_path_factory.mktemp("runs")
    runs = [
        ["--name", n, "--out", str(root / n), "--micro-batch", "2", *COMMON, *extra]
        for n, extra in CONFIGS.items()
    ]
    spawn(2, runs)
    spawn(1, [["--name", "one", "--out", str(root / "one"), "--micro-batch", "4", *COMMON]])
    names = [*CONFIGS, "one"]
    return {n: json.loads((root / n / "record.json").read_text()) for n in names}


def test_every_layout_takes_the_same_steps_as_one_process(records):
    ref = records["one"]
    for name in (
        "ddp-none",
        "ddp-full",
        "replicate-none",
        "replicate-full",
        "fsdp-none",
        "fsdp-full",
    ):
        rec = records[name]
        assert rec["world_size"] == 2
        assert rec["train_loss"] == pytest.approx(ref["train_loss"], rel=1e-5), name
        # The same gradients, not only the same loss: a layout that summed the ranks'
        # gradients instead of averaging them would double the norm.
        assert rec["grad_norm"] == pytest.approx(ref["grad_norm"], rel=1e-4), name
        assert rec["val_loss"][0]["val_loss"] == pytest.approx(
            ref["val_loss"][0]["val_loss"], rel=1e-5
        ), name


def test_the_loss_starts_near_ln_vocab(records):
    import math

    assert records["one"]["train_loss"][0] == pytest.approx(math.log(50_304), abs=0.2)


def test_float8_runs_and_stays_close(records):
    rec, ref = records["fsdp-float8"], records["fsdp-none"]
    assert rec["train_loss"] == pytest.approx(ref["train_loss"], rel=1e-2)


def test_record_has_what_the_steps_read(records):
    rec = records["fsdp-none"]
    for key in (
        "config",
        "tokens_per_s_per_gpu",
        "median_step_s",
        "peak_allocated_bytes",
        "train_loss",
        "val_loss",
        "timed_steps",
    ):
        assert key in rec, key
    assert rec["timed_steps"] == 2  # steps 1 and 2; the evaluation comes after the last step
    assert len(rec["peak_allocated_bytes"]) == 2
    assert rec["tokens_per_step"] == 4 * 32


def test_activation_checkpointing_gives_the_same_gradients(llama, parallel):
    torch.manual_seed(0)
    a = llama.Llama(llama.TINY, max_seq=32)
    b = llama.Llama(llama.TINY, max_seq=32)
    b.load_state_dict(a.state_dict())
    parallel.apply_activation_checkpointing(b)
    assert all(isinstance(layer, parallel.Checkpointed) for layer in b.layers)
    x = torch.randint(0, 1000, (2, 32))
    y = torch.randint(0, 1000, (2, 32))
    la, lb = llama.lm_loss(a(x), y), llama.lm_loss(b(x), y)
    la.backward()
    lb.backward()
    assert la.item() == pytest.approx(lb.item(), rel=1e-6)
    ga = a.layers[1].feed_forward.w2.weight.grad
    gb = b.layers[1].block.feed_forward.w2.weight.grad
    assert torch.allclose(ga, gb, rtol=1e-5, atol=1e-7)


def test_float8_swaps_only_the_block_linears(llama, parallel):
    from torch import nn
    from torchao.float8.float8_linear import Float8Linear

    m = llama.Llama(llama.TINY, max_seq=32)
    n = parallel.apply_float8(m, fsdp=False, emulate=True)
    assert n == llama.TINY.layers * 7  # q, k, v, o, gate, up, down
    swapped = [name for name, mod in m.named_modules() if isinstance(mod, Float8Linear)]
    assert len(swapped) == n and all(s.startswith("layers.") for s in swapped)
    assert isinstance(m.tok_embeddings, nn.Embedding) and m.output is None  # head stays tied
    assert not parallel.is_float8_target(nn.Linear(24, 32), "layers.0.attention.wq")
    assert not parallel.is_float8_target(nn.Linear(32, 32), "output")


def test_setup_rejects_float8_without_fsdp(parallel):
    with pytest.raises(ValueError):
        parallel.Setup(layout="ddp", precision="float8")
    with pytest.raises(ValueError):
        parallel.Setup(layout="zero")
