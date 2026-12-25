# Same as solution/picotron_launch.py: nothing to write in this file.
"""Run picotron's train.py in one torchrun worker and record every collective it calls.

Step 2 starts this through torchrun, one process per rank:

    python -m torch.distributed.run --standalone --nproc_per_node N \\
        -m solution.picotron_launch --picotron DIR --config CONFIG --trace DIR

Before handing over to picotron it does four things:

1. Puts picotron and the stand-ins in solution/shims on the import path.
2. Undoes two changes in transformers 5 that picotron trips on: tokenizers lost
   `batch_encode_plus` and configs moved `rope_theta` (see `restore_batch_encode_plus`
   and `restore_rope_theta`).
3. Fixes two places where picotron uses CUDA even on its CPU path: it synchronizes
   CUDA after every pipeline send and receive, and it counts parameters on "cuda" (see
   `skip_cuda_synchronize` and `count_params_on_the_model_device`).
4. Wraps the torch.distributed functions picotron uses, so each call is recorded with
   the training step, the phase (forward, backward, optimizer step or between them),
   the place in picotron's code that made it, the tensor shapes and the size of the
   process group.

When train.py returns, each rank writes its records to <trace>/rank<N>.json.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

SHIMS = Path(__file__).resolve().parents[1] / "solution" / "shims"

state = {"step": 0, "forward": 0, "backward": 0, "optimizer": 0}
records: list[dict] = []
picotron_root = ""


def phase() -> str:
    """Where in a training step a call happens. Step 0 is everything before the first."""
    if state["step"] == 0:
        return "setup"
    if state["optimizer"]:
        return "optimizer"
    if state["backward"]:
        return "backward"
    # "between" is the rest of a step: loading a batch, or averaging the loss.
    return "forward" if state["forward"] else "between"


def call_sites(depth: int = 3) -> list[str]:
    """The innermost `depth` lines of picotron's own code on the call stack.

    The first is the line that makes the call. The next ones say which part of the
    model or schedule got there: every pipeline send goes through the same line of
    pp_communications.py, called from different places in the 1F1B schedule.
    """
    sites = []
    for frame in reversed(traceback.extract_stack()):
        if frame.filename.startswith(picotron_root):
            rel = os.path.relpath(frame.filename, picotron_root)
            sites.append(f"{rel}:{frame.lineno} {frame.name}")
            if len(sites) == depth:
                break
    return sites or ["outside picotron"]


def group_size(group) -> int:
    return dist.get_world_size(group) if dist.is_initialized() else 1


def nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def record(op: str, **info) -> None:
    site, *via = call_sites()
    records.append(
        {"step": state["step"], "phase": phase(), "op": op, "site": site, "via": via, **info}
    )


def describe(name: str, args: tuple, kwargs: dict) -> dict:
    """What a call sends: tensor shapes, bytes and group size, for each kind of call."""
    group = kwargs.get("group")
    if name in ("all_reduce", "broadcast"):
        t = args[0]
        return {"shape": list(t.shape), "bytes": nbytes(t), "group_size": group_size(group)}
    if name == "all_gather":
        t = args[1] if len(args) > 1 else kwargs["tensor"]
        return {"shape": list(t.shape), "bytes": nbytes(t), "group_size": group_size(group)}
    if name == "batch_isend_irecv":
        ops = args[0] if args else kwargs["p2p_op_list"]
        return {
            "ops": [
                {
                    "op": o.op.__name__,
                    "shape": list(o.tensor.shape),
                    "bytes": nbytes(o.tensor),
                    "peer": o.peer,
                }
                for o in ops
            ]
        }
    return {"group_size": group_size(group)}


def wrap_collective(name: str) -> None:
    original = getattr(dist, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        record(name, **describe(name, args, kwargs))
        return original(*args, **kwargs)

    setattr(dist, name, wrapper)


def wrap_counter(owner, attr: str, key: str) -> None:
    """Count how deep we are inside owner.attr, so phase() knows where a call came from."""
    original = getattr(owner, attr)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        state[key] += 1
        try:
            return original(*args, **kwargs)
        finally:
            state[key] -= 1

    setattr(owner, attr, wrapper)


def install_tracing() -> None:
    # isend and irecv are not wrapped: P2POp checks that it was given exactly those
    # functions. batch_isend_irecv is wrapped instead and reads the ops it is given.
    for name in (
        "all_reduce",
        "all_gather",
        "broadcast",
        "batch_isend_irecv",
        "broadcast_object_list",
        "barrier",
    ):
        wrap_collective(name)
    # picotron calls optimizer.zero_grad() at the start of every training step.
    original_zero_grad = torch.optim.Optimizer.zero_grad

    def zero_grad(self, *args, **kwargs):
        state["step"] += 1
        return original_zero_grad(self, *args, **kwargs)

    torch.optim.Optimizer.zero_grad = zero_grad
    wrap_counter(torch.nn.Module, "__call__", "forward")
    wrap_counter(torch.Tensor, "backward", "backward")
    wrap_counter(torch.autograd, "backward", "backward")  # what pipeline parallelism calls
    wrap_counter(torch.optim.AdamW, "step", "optimizer")


def restore_rope_theta() -> None:
    """picotron's model reads config.rope_theta, the base of the rotary embedding.

    transformers 5 moved it into config.rope_parameters["rope_theta"]; the value is the
    same one the model's config.json gives. Configs loaded through AutoConfig get the
    old attribute back.
    """
    from transformers import AutoConfig

    original = AutoConfig.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        config = original(cls, *args, **kwargs)
        rope = getattr(config, "rope_parameters", None) or {}
        if not hasattr(config, "rope_theta") and "rope_theta" in rope:
            config.rope_theta = rope["rope_theta"]
        return config

    AutoConfig.from_pretrained = classmethod(from_pretrained)


def count_params_on_the_model_device() -> None:
    """picotron's get_num_params puts its count on device="cuda", even on the CPU path.

    This is the same function (picotron/utils.py, lines 51 to 80) with one change: the
    count goes on the device the model's weights are on. It still all-reduces over the
    pipeline stages, so every rank makes the same calls as before. train.py imports the
    function by name, so it is replaced before train.py runs.
    """
    import picotron.process_group_manager as pgm
    import picotron.utils as utils

    def get_num_params(model):
        tp_world_size = pgm.process_group_manager.tp_world_size
        local_num_params = 0
        for name, param in model.named_parameters():
            if any(k in name.lower() for k in ["attention", "mlp", "embed", "final_proj"]):
                local_num_params += param.numel() * tp_world_size
            else:
                local_num_params += param.numel()
        device = next(model.parameters()).device
        param_counts = torch.tensor(local_num_params, device=device)
        dist.all_reduce(
            param_counts, op=dist.ReduceOp.SUM, group=pgm.process_group_manager.pp_group
        )
        return param_counts.item()

    utils.get_num_params = get_num_params


def skip_cuda_synchronize() -> None:
    """picotron's pipeline code calls torch.cuda.synchronize() after each send and receive.

    torch built without CUDA (any Mac, or the CPU wheels on Linux) raises an error there,
    so picotron's own CPU example (--pp 2 --use_cpu) stops at its first send. On the CPU
    there is nothing to synchronize: each req.wait() just before it has already finished
    the transfer. So without CUDA it does nothing.
    """
    if not torch.cuda.is_available():
        torch.cuda.synchronize = lambda device=None: None


def restore_batch_encode_plus() -> None:
    """picotron tokenizes with tokenizer.batch_encode_plus(texts, ..., return_tensors="np").

    transformers 5 removed batch_encode_plus; calling the tokenizer does the same job.
    picotron asks for NumPy arrays only to np.concatenate the token ids of a batch of
    texts, which gives the same result from the plain lists the tokenizer returns, so
    return_tensors is dropped.
    """
    from transformers import PreTrainedTokenizerBase

    if hasattr(PreTrainedTokenizerBase, "batch_encode_plus"):
        return

    def batch_encode_plus(self, texts, return_tensors=None, **kwargs):
        return self(texts, **kwargs)

    PreTrainedTokenizerBase.batch_encode_plus = batch_encode_plus


def main() -> None:
    global picotron_root
    parser = argparse.ArgumentParser()
    parser.add_argument("--picotron", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()

    picotron_root = str(args.picotron.resolve()) + os.sep
    sys.path[:0] = [str(args.picotron.resolve()), str(SHIMS)]
    restore_batch_encode_plus()
    restore_rope_theta()
    skip_cuda_synchronize()
    count_params_on_the_model_device()
    install_tracing()

    sys.argv = ["train.py", "--config", str(args.config)]
    runpy.run_path(str(args.picotron / "train.py"), run_name="__main__")

    import picotron.process_group_manager as pgm

    m = pgm.process_group_manager
    rank = int(os.environ["RANK"])
    args.trace.mkdir(parents=True, exist_ok=True)
    (args.trace / f"rank{rank}.json").write_text(
        json.dumps(
            {
                "rank": rank,
                "coords": {"dp": m.dp_rank, "tp": m.tp_rank, "pp": m.pp_rank, "cp": m.cp_rank},
                "records": records,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
