# Same as solution/gpu.py: nothing to write in this file.
"""What the GPU steps (6 to 9) share: the GPU check, the timer, and skipping finished steps.

They run in the Tier 1 environment (tier1/: the CUDA build of torch, triton, helion and
flash-attn-4) on Linux with an NVIDIA GPU.

FLAB_SMALL=1 shrinks every sweep so a step finishes in a few minutes on one L4, as a dry run
of the environment. Those runs write to outputs/solution-small/, never to results/.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import roofline

SMALL = os.environ.get("FLAB_SMALL") == "1"


def require_cuda():
    """Stop with a message unless torch sees an NVIDIA GPU. Returns torch."""
    import torch

    if not torch.cuda.is_available():
        sys.exit("This step needs an NVIDIA GPU (torch.cuda.is_available() is False).")
    return torch


def gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0)


def hardware(peak_tflops: float | None = None, peak_tbs: float | None = None) -> roofline.Hardware:
    """The datasheet peaks of this GPU, or the ones given on the command line."""
    name = gpu_name()
    if peak_tflops and peak_tbs:
        return roofline.Hardware(name, peak_tflops * 1e12, peak_tbs * 1e12, "command line")
    hw = roofline.hardware_for(name)
    if hw is None:
        sys.exit(f"No datasheet numbers for {name!r}; pass --peak-tflops and --peak-tbs.")
    return hw


def bench_ms(fn, warmup_ms: int = 25, rep_ms: int = 100) -> dict:
    """Median and 20th/80th percentile milliseconds of fn() on the GPU.

    triton.testing.do_bench times each call with CUDA events and clears the L2 cache before
    each one by writing a 256 MB buffer, so an input can't be served from cache between calls
    ([do_bench in triton 3.9.0](https://github.com/triton-lang/triton/blob/v3.9.0/python/triton/testing.py)).
    """
    from triton.testing import do_bench

    p20, p50, p80 = do_bench(fn, warmup=warmup_ms, rep=rep_ms, quantiles=[0.2, 0.5, 0.8])
    return {"median_ms": p50, "p20_ms": p20, "p80_ms": p80}


def done(path: Path, force: bool) -> bool:
    """True when a step's result file is already there, so a rerun (after a spot machine was
    taken back, or in ./run.sh tier1) skips the step. --force measures again."""
    if path.is_file() and not force:
        print(f"{path} exists, skipping (pass --force to run again)")
        return True
    return False


def max_ulp_error(got, want) -> float:
    """Largest |got - want| in units of one bf16 step at want's size (ULPs).

    One bf16 step at a value v is 2^(exponent(v) - 7): bf16 has 8 bits of mantissa. A result
    that rounds once more than another can differ from it by about one step.
    """
    import torch

    want32, got32 = want.float(), got.float()
    exponent = torch.floor(torch.log2(want32.abs().clamp_min(2.0**-126)))
    step = torch.exp2(exponent - 7)
    return ((got32 - want32).abs() / step).max().item()
