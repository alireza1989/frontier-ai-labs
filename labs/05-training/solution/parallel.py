"""Put one model on several GPUs: DDP, FSDP2, activation checkpointing and Float8.

Tier 1 compares three ways to spread the same training job over the GPUs of one node:

- "ddp": PyTorch's DistributedDataParallel. Every GPU holds the whole model in float32,
  computes in bfloat16 under autocast, and all-reduces the float32 gradients during the
  backward pass.
- "replicate": FSDP2 (torch.distributed.fsdp.fully_shard) on a 2D mesh whose shard
  dimension has size 1. Every GPU still holds everything and gradients are all-reduced,
  so this is data parallelism like DDP, but with FSDP2's mixed precision: bfloat16 copies
  of the weights for compute, float32 for the stored weights and the gradient reduction.
  TorchTitan 0.5.0 runs its "DDP" this way.
- "fsdp": FSDP2 on a 1D mesh of all GPUs. Each GPU stores 1/N of the weights, gradients
  and optimizer state; each block's weights are all-gathered just before the block runs
  and its gradients reduce-scattered just after its backward pass.

The comparison of "replicate" and "fsdp" isolates what sharding changes. The comparison
of "ddp" and "replicate" shows what the two mixed-precision schemes change.

On top of any layout, activation checkpointing ("full") keeps only each block's input
for the backward pass and runs the block's forward again there, and Float8 replaces the
blocks' linear layers with torchao's Float8Linear.

APIs, checked at the pinned versions:
- fully_shard, MixedPrecisionPolicy (torch 2.16.0):
  https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py
- init_device_mesh: https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/device_mesh.py
- convert_to_float8_training, Float8LinearConfig, precompute_float8_dynamic_scale_for_fsdp
  (torchao 0.18.0): https://github.com/pytorch/ao/blob/v0.18.0/torchao/float8/float8_linear_utils.py
  and https://github.com/pytorch/ao/blob/v0.18.0/torchao/float8/config.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from .llama import Llama

LAYOUTS = ("ddp", "replicate", "fsdp")
AC_MODES = ("none", "full")
PRECISIONS = ("bf16", "float8")


@dataclass(frozen=True)
class Setup:
    """How one run spreads the model over the GPUs."""

    layout: str = "fsdp"
    ac: str = "none"
    precision: str = "bf16"
    compile: bool = True

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, not {self.layout!r}")
        if self.ac not in AC_MODES:
            raise ValueError(f"ac must be one of {AC_MODES}, not {self.ac!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, not {self.precision!r}")
        if self.precision == "float8" and self.layout != "fsdp":
            raise ValueError("this lab runs Float8 only with the fsdp layout")


class Checkpointed(nn.Module):
    """A block whose activations are not kept: its forward runs again in the backward pass."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, *args):
        # use_reentrant=False is the implementation PyTorch recommends; it works with
        # torch.compile and with FSDP2's hooks.
        return checkpoint(self.block, *args, use_reentrant=False)


def apply_activation_checkpointing(model: Llama) -> None:
    """Wrap every block of `model.layers` in Checkpointed, in place.

    After this, the backward pass of each block first runs its forward again, so the
    forward pass only keeps each block's input (2 bytes x tokens x hidden in bfloat16)
    instead of everything the block computes. It costs about one more forward pass.
    """
    # BEGIN SOLUTION
    for i, block in enumerate(model.layers):
        model.layers[i] = Checkpointed(block)
    # END SOLUTION


def is_float8_target(module: nn.Module, fqn: str) -> bool:
    """Whether to turn this module into a Float8Linear.

    Only the nn.Linear layers inside the blocks (fqn starts with "layers."), and only if
    both dimensions are multiples of 16, which the H100's FP8 matrix multiply requires.
    The output head stays in bfloat16: in Llama-3.2-1B it is the embedding matrix, which
    is not an nn.Linear, and keeping the last layer in higher precision is the usual
    choice anyway.
    """
    # BEGIN SOLUTION
    if not isinstance(module, nn.Linear) or not fqn.startswith("layers."):
        return False
    out_features, in_features = module.weight.shape
    return out_features % 16 == 0 and in_features % 16 == 0
    # END SOLUTION


def apply_float8(model: Llama, fsdp: bool, emulate: bool = False) -> int:
    """Swap the blocks' linear layers for torchao Float8Linear (tensorwise scaling), in place.

    Returns how many layers were swapped. With `fsdp`, the weights are also all-gathered
    in FP8 (1 byte per value instead of 2), which needs
    precompute_float8_dynamic_scale_for_fsdp(model) after every optimizer step.
    `emulate` runs the FP8 matrix multiplies in higher precision, for tests on a CPU.
    """
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    # BEGIN SOLUTION
    config = Float8LinearConfig(enable_fsdp_float8_all_gather=fsdp, emulate=emulate)
    targets = [fqn for fqn, m in model.named_modules() if is_float8_target(m, fqn)]
    convert_to_float8_training(model, module_filter_fn=is_float8_target, config=config)
    return len(targets)
    # END SOLUTION


def mixed_precision(device_type: str):
    """FSDP2's policy: bfloat16 weights for compute on a GPU, float32 gradient reduction.

    On a CPU (the tests) everything stays float32, so the layouts can be compared exactly.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy

    if device_type == "cpu":
        return MixedPrecisionPolicy()
    return MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)


def apply_fsdp(model: Llama, layout: str, device_type: str) -> None:
    """Apply FSDP2 to `model` in place: each block is one FSDP unit, then the root.

    `layout` "fsdp" shards over a 1D mesh of all ranks. "replicate" uses a 2D mesh of
    shape (world size, 1), named ("replicate", "shard"): FSDP2 treats a 2D mesh as HSDP,
    sharding over the second dimension (size 1, so nothing is sharded) and replicating
    over the first. Use mixed_precision(device_type) for the policy.

    Calling fully_shard on each block first and on the root last gives one all-gather and
    one reduce-scatter per block, which FSDP2 overlaps with the neighbouring blocks'
    compute. The root unit holds what is left: the embedding (which is also the output
    head) and the final norm.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    world = dist.get_world_size()
    # BEGIN SOLUTION
    if layout == "fsdp":
        mesh = init_device_mesh(device_type, (world,), mesh_dim_names=("shard",))
    elif layout == "replicate":
        mesh = init_device_mesh(device_type, (world, 1), mesh_dim_names=("replicate", "shard"))
    else:
        raise ValueError(f"apply_fsdp handles 'fsdp' and 'replicate', not {layout!r}")
    policy = mixed_precision(device_type)
    for block in model.layers:
        fully_shard(block, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    # END SOLUTION


def apply_ddp(model: Llama, device: torch.device) -> nn.Module:
    """Move `model` to `device` and wrap it in DistributedDataParallel. Returns the wrapper.

    gradient_as_bucket_view=True lets the gradients live inside DDP's communication
    buckets instead of in a second copy, which saves 4 bytes per parameter.
    """
    from torch.nn.parallel import DistributedDataParallel

    model.to(device)
    device_ids = [device.index] if device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=device_ids, gradient_as_bucket_view=True)


def parallelize(model: Llama, setup: Setup, device: torch.device) -> nn.Module:
    """Apply Float8, activation checkpointing, torch.compile and the layout, in that order.

    The order matters: Float8 swaps modules, so it comes before anything that wraps them;
    each block is compiled after it is wrapped for checkpointing, so the recomputation is
    compiled too; FSDP2 comes last and moves the weights to the GPU. This is the order
    TorchTitan uses. Returns the module to call in the training loop (the DDP wrapper for
    "ddp", the model itself otherwise).
    """
    if setup.precision == "float8":
        # On a CPU (the tests) the FP8 matrix multiplies are emulated.
        apply_float8(model, fsdp=setup.layout == "fsdp", emulate=device.type == "cpu")
    if setup.ac == "full":
        apply_activation_checkpointing(model)
    if setup.compile:
        for block in model.layers:
            block.compile()
    if setup.layout == "ddp":
        return apply_ddp(model, device)
    apply_fsdp(model, setup.layout, device.type)
    return model


def autocast(setup: Setup, device: torch.device):
    """bfloat16 autocast for DDP on a GPU; FSDP2 casts through its policy instead."""
    enabled = setup.layout == "ddp" and device.type == "cuda"
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)
