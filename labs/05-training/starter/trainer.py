# Same as solution/trainer.py: nothing to write in this file.
"""One training run of the Llama-style model on all GPUs of the node, started by torchrun.

    torchrun --standalone --nproc-per-node 2 -m solution.trainer --name fsdp --layout fsdp

Steps 4 to 6 start this through runs.launch(); it is rarely run by hand. Every rank
builds the same model from the same seed on the CPU, then parallel.parallelize() applies
the layout and moves it to its GPU. Each step reads its slice of a global batch that
depends only on the step number (tokens.batch_starts), so every layout trains on the same
data. The optimizer is AdamW with a linear warm-up and a cosine decay to a tenth, and the
gradient norm is clipped at 1.0.

What it measures, on rank 0, in `<out>/record.json`:

- tokens per second, from the GPU time of the steps in the measurement window (steps
  `--measure-from` to `--steps`), timed with CUDA events so the timing does not stop the
  GPU between steps;
- the peak memory each GPU allocated and reserved during that window
  (torch.cuda.max_memory_allocated and max_memory_reserved, reset at its start);
- the training loss of every step (the mean over ranks), the gradient norm before
  clipping and, every `--eval-every` steps, the validation loss;
- with `--profile-step`, a PyTorch profiler trace of that step from every rank.

There are no checkpoints: the longest run in this lab takes a few minutes, so a run that
was cut off (a spot machine taken back) starts again from step 0, and the step that
launched it skips the runs that have a record. The record is written last, so a run
without one did not finish.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .llama import SHAPES, Llama, lm_loss
from .parallel import AC_MODES, LAYOUTS, PRECISIONS, Setup, autocast, parallelize
from .tokens import batch_starts, token_paths, validation_starts, windows

ADAMW_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
CLIP = 1.0


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="One training run under one layout.")
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True, help="folder for record.json and traces")
    p.add_argument("--model", choices=sorted(SHAPES), default="1B")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per GPU per step")
    p.add_argument("--layout", choices=LAYOUTS, default="fsdp")
    p.add_argument("--ac", choices=AC_MODES, default="none")
    p.add_argument("--precision", choices=PRECISIONS, default="bf16")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--measure-from", type=int, default=10, help="first step of the window")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=10, help="learning-rate warm-up steps")
    p.add_argument("--seed", type=int, default=0, help="seed of the initial weights")
    p.add_argument("--data-seed", type=int, default=0, help="seed of the batch order")
    p.add_argument("--eval-every", type=int, default=0, help="0: no validation loss")
    p.add_argument("--eval-windows", type=int, default=32)
    p.add_argument("--profile-step", type=int, default=0, help="0: no profiler trace")
    p.add_argument("--tokens", type=Path, help="train token file (default: tokens.py's)")
    p.add_argument("--synthetic", action="store_true", help="random tokens, for tests")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args(argv)
    if not 0 <= args.measure_from < args.steps:
        p.error("--measure-from must be at least 0 and below --steps")
    return args


def lr_at(step: int, steps: int, peak: float, warmup: int) -> float:
    """Linear warm-up to `peak` over `warmup` steps, then cosine decay to peak / 10."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def setup_distributed(device_type: str) -> tuple[int, int, torch.device]:
    """Join the process group torchrun set up. NCCL on GPUs, gloo on the CPU."""
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if device_type == "cuda":
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    return rank, world, device


def load_tokens(args) -> tuple[np.ndarray, np.ndarray]:
    if args.synthetic:
        rng = np.random.default_rng(1234)
        vocab = min(SHAPES[args.model].vocab, 50_257)
        return (
            rng.integers(0, vocab, size=200_000).astype(np.uint16),
            rng.integers(0, vocab, size=20_000).astype(np.uint16),
        )
    train_path, val_path = token_paths()
    train_path = args.tokens or train_path
    return np.load(train_path, mmap_mode="r"), np.load(val_path, mmap_mode="r")


@torch.no_grad()
def validation_loss(model, setup, device, val, args, rank, world) -> float:
    """Mean loss over the same `eval_windows` windows in every run, split over the ranks."""
    starts = validation_starts(len(val), args.seq, args.eval_windows)
    mine = starts[rank::world]
    total = torch.zeros(2, device=device, dtype=torch.float64)
    model.eval()
    for i in range(0, len(mine), args.micro_batch):
        x, y = windows(val, mine[i : i + args.micro_batch], args.seq)
        if len(x) < args.micro_batch:  # keep the compiled shape: pad with the first window
            pad = args.micro_batch - len(x)
            x, y = torch.cat([x, x[:1].expand(pad, -1)]), torch.cat([y, y[:1].expand(pad, -1)])
            weight = len(x) - pad
        else:
            weight = len(x)
        with autocast(setup, device):
            logits = model(x.to(device))
        per_seq = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), y.to(device), reduction="none"
        ).mean(dim=1)
        total[0] += per_seq[:weight].sum().double()
        total[1] += weight
    model.train()
    dist.all_reduce(total)
    return float(total[0] / total[1])


class StepTimer:
    """GPU time of each step, from CUDA events recorded between steps (no synchronisation).

    On the CPU it falls back to the wall clock.
    """

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.marks = []

    def mark(self):
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.marks.append(event)
        else:
            self.marks.append(time.perf_counter())

    def seconds(self) -> list[float]:
        if self.cuda:
            torch.cuda.synchronize()
            return [
                a.elapsed_time(b) / 1e3 for a, b in zip(self.marks, self.marks[1:], strict=False)
            ]
        return [b - a for a, b in zip(self.marks, self.marks[1:], strict=False)]


def make_profiler(out: Path, rank: int, device: torch.device):
    """A profiler that warms up for one step and records the next one."""
    from torch.profiler import ProfilerActivity, profile, schedule

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    trace_dir = out / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)

    def save(prof):
        prof.export_chrome_trace(str(trace_dir / f"rank{rank}.json.gz"))

    return profile(
        activities=activities,
        schedule=schedule(wait=0, warmup=1, active=1, repeat=1),
        on_trace_ready=save,
    )


def train(args) -> dict | None:
    rank, world, device = setup_distributed(args.device)
    setup = Setup(args.layout, args.ac, args.precision, compile=not args.no_compile)
    shape = SHAPES[args.model]
    torch.manual_seed(args.seed)
    model = Llama(shape, max_seq=args.seq)  # on the CPU, the same on every rank
    n_params = sum(p.numel() for p in model.parameters())
    net = parallelize(model, setup, device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=ADAMW_BETAS, weight_decay=WEIGHT_DECAY
    )
    train_tokens, val_tokens = load_tokens(args)
    global_batch = args.micro_batch * world

    losses, grad_norms, val_curve, timer, prof = [], [], [], StepTimer(device), None
    window_steps = []  # steps in the measurement window
    untimed = set()  # steps whose time includes an evaluation or the profiler
    t0 = time.perf_counter()
    for step in range(args.steps):
        if step == args.measure_from:
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            timer.mark()
        if args.profile_step and step == args.profile_step - 1:
            prof = make_profiler(args.out, rank, device)
            prof.start()
            untimed.update({step, step + 1})

        for group in opt.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        starts = batch_starts(step, len(train_tokens), args.seq, global_batch, args.data_seed)
        x, y = windows(
            train_tokens, starts[rank * args.micro_batch :][: args.micro_batch], args.seq
        )
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(setup, device):
            logits = net(x)
        loss = lm_loss(logits, y)
        del logits
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        if hasattr(norm, "full_tensor"):  # a DTensor under FSDP2
            norm = norm.full_tensor()
        grad_norms.append(norm.detach())
        opt.step()
        opt.zero_grad(set_to_none=True)
        if setup.precision == "float8" and setup.layout == "fsdp":
            from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp

            precompute_float8_dynamic_scale_for_fsdp(model)
        losses.append(loss.detach())

        if prof is not None:
            if step == args.profile_step - 1 and device.type == "cuda":
                # Let the GPU finish this step before the recorded one starts, so the trace
                # holds one step and not the tail of this one too.
                torch.cuda.synchronize()
            prof.step()
            if step == args.profile_step:
                prof.stop()
                prof = None
        if step >= args.measure_from:
            timer.mark()
            window_steps.append(step)

        if args.eval_every and (step + 1) % args.eval_every == 0:
            val_curve.append(
                {
                    "step": step + 1,
                    "val_loss": validation_loss(net, setup, device, val_tokens, args, rank, world),
                }
            )
            untimed.add(step + 1)  # the next step's time includes this evaluation
            if rank == 0:
                val = val_curve[-1]["val_loss"]
                print(f"{args.name} step {step + 1}/{args.steps}  val {val:.4f}", flush=True)

    seconds = timer.seconds()
    # Leave out the steps that include an evaluation or ran under the profiler.
    timed = [s for s, step in zip(seconds, window_steps, strict=True) if step not in untimed]
    mean_loss = torch.stack(losses).float()
    dist.all_reduce(mean_loss)
    mean_loss = (mean_loss / world).tolist()
    # The gradient norm before clipping, the same on every rank (it is of the whole model).
    grad_norm = torch.stack(grad_norms).float().tolist()

    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
        if device.type == "cuda"
        else [0, 0],
        dtype=torch.float64,
        device=device,
    )
    peaks = [torch.zeros_like(peak) for _ in range(world)]
    dist.all_gather(peaks, peak)
    total_seconds = time.perf_counter() - t0
    dist.destroy_process_group()
    if rank != 0:
        return None

    tokens_per_step = global_batch * args.seq
    step_s = float(np.median(timed)) if timed else math.nan
    record = {
        "name": args.name,
        "config": config_of(args),
        "world_size": world,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "parameters": n_params,
        "tokens_per_step": tokens_per_step,
        "train_loss": mean_loss,
        "grad_norm": grad_norm,
        "val_loss": val_curve,
        "timed_steps": len(timed),
        "step_seconds": timed,
        "median_step_s": step_s,
        "tokens_per_s": tokens_per_step / step_s if timed else None,
        "tokens_per_s_per_gpu": tokens_per_step / step_s / world if timed else None,
        "peak_allocated_bytes": [int(p[0]) for p in peaks],
        "peak_reserved_bytes": [int(p[1]) for p in peaks],
        "trace_files": sorted(str(p.name) for p in (args.out / "trace").glob("*.json.gz"))
        if args.profile_step
        else [],
        "wall_seconds": total_seconds,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "record.json.tmp"
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(args.out / "record.json")
    print(
        f"{args.name}: {record['tokens_per_s'] or 0:,.0f} tokens/s, peak "
        f"{max(record['peak_allocated_bytes']) / 1e9:.1f} GB allocated, "
        f"loss {mean_loss[0]:.3f} -> {mean_loss[-1]:.3f}",
        flush=True,
    )
    return record


def config_of(args) -> dict:
    """The settings that decide a run's result: a run is redone if any of them changes."""
    skip = {"name", "out"}
    return {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in skip
    }


def main(argv=None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
