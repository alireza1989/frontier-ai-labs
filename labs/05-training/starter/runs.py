# Same as solution/runs.py: nothing to write in this file.
"""Start trainer runs with torchrun from steps 4 to 6, and skip the ones that already finished.

Each run gets its own folder, outputs/runs/<name>/ (outputs/runs-small/ for FLAB_SMALL=1),
and writes record.json there when it finishes. Before starting a run, launch() looks for
that file: if it is there and was made with the same settings, the run is not repeated.
So after a spot machine is taken back, `./run.sh tier1` starts again where it stopped,
and only the run that was cut off is redone, from its first step.

The sizes for the full run and the smoke run (FLAB_SMALL=1) are here too, so every step
uses the same model and batch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SMALL = os.environ.get("FLAB_SMALL") == "1"
RUNS = Path("outputs/runs-small" if SMALL else "outputs/runs")


@dataclass(frozen=True)
class Sizes:
    model: str
    seq: int
    micro_batch: int
    steps: int  # steps 4 and 6: short runs that only measure
    measure_from: int
    curve_steps: int  # step 5: the runs whose loss curves are compared
    curve_warmup: int
    eval_every: int
    eval_windows: int


# The full sizes: Llama-3.2-1B's shape, 2,048-token sequences, 4 per GPU. On 2 GPUs a step
# is 16,384 tokens. Step 5's curves are 1,000 steps, about 16 million tokens.
FULL = Sizes("1B", 2048, 4, 30, 10, 1000, 100, 50, 32)
# The smoke run: a tiny model and a few steps, to check the whole path on the real GPUs.
TINY = Sizes("tiny", 256, 4, 8, 3, 60, 10, 20, 8)
SIZES = TINY if SMALL else FULL


def add_device_args(parser) -> None:
    """--gpus and --device, which steps 4 to 6 share."""
    parser.add_argument("--gpus", type=int, default=None, help="default: every GPU")
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="cpu: a dry run of the step's code with 2 CPU processes (gloo, no compile, "
        "Float8 emulated), for checking the code on a laptop; its numbers mean nothing",
    )


def processes(args, step: str) -> tuple[int, dict]:
    """How many processes to start, and the trainer settings the device needs."""
    if args.device == "cpu":
        return args.gpus or 2, {"device": "cpu", "no_compile": True}
    import torch

    gpus = args.gpus or torch.cuda.device_count()
    if gpus < 2:
        raise SystemExit(f"{step} needs at least 2 GPUs; this machine has {gpus}")
    return gpus, {}


def run_args(name: str, out: Path, **settings) -> list[str]:
    """The trainer's command-line arguments for these settings (keys as in trainer.py)."""
    args = ["--name", name, "--out", str(out)]
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is not False and value is not None:
            args += [flag, str(value)]
    return args


def finished_record(out: Path, config: dict) -> dict | None:
    """The run's record if it finished with exactly these settings, else None."""
    path = out / "record.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    return record if record.get("config") == config else None


def launch(package: str, name: str, nproc: int, **settings) -> dict:
    """Run trainer.py under torchrun with these settings, or return the earlier record.

    `package` is "solution" or "starter" (the step's __package__), so a run of the starter
    trains with the starter's code.
    """
    from .trainer import config_of, parse_args

    out = RUNS / name
    args = run_args(name, out, **settings)
    config = config_of(parse_args(args))
    if record := finished_record(out, config):
        print(f"{name}: finished earlier, skipped (delete {out}/ to run it again)", flush=True)
        return record
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={nproc}",
    ]
    env = dict(os.environ)
    if settings.get("device") == "cpu":
        # A CPU dry run on a laptop whose host name may not resolve (mine doesn't): keep
        # torchrun and gloo on the loopback interface, as step 2 does.
        cmd.append("--local-addr=127.0.0.1")
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    cmd += ["-m", f"{package}.trainer", *args]
    print(f"== {name}: torchrun --nproc-per-node={nproc} -m {package}.trainer", flush=True)
    subprocess.run(cmd, check=True, env=env)
    record = finished_record(out, config)
    if record is None:
        raise SystemExit(f"{name}: torchrun finished but wrote no record")
    return record
