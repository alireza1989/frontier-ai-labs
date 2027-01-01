"""What every driver shares. A driver runs inside one lab's environment (see stages/common.py):
it reads its spec, puts the lab folder on sys.path so `solution` is that lab's code, does its
work with the lab's functions and writes a record with flab.write_result.

Result files are committed, so paths in them are written relative to the repository (or with
the home folder as "~"), never as the machine's absolute paths.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load() -> dict:
    spec = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, spec["lab_dir"])
    return spec


def shown(value):
    """`value` with absolute paths made relative to the repository or "~"."""
    if isinstance(value, dict):
        return {k: shown(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [shown(v) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        value = value.replace(str(REPO) + "/", "").replace(str(REPO), ".")
        return value.replace(str(Path.home()), "~")
    return value


def finish(spec: dict, result: dict) -> None:
    from flab import write_result

    write_result(spec["out"], shown(result))


def local_folder(ref: dict) -> str | None:
    """The model's folder on this machine if `ref` names one (absolute, or relative to the
    repository), else None. Needs no Hub package."""
    path = Path(ref["path"])
    if not path.is_absolute() and (REPO / path).is_dir():
        return str(REPO / path)
    return str(path.resolve()) if path.is_dir() else None


def local(ref: dict) -> str:
    """A model folder on this machine: a path as given, or a Hub model at its revision,
    downloaded into the Hugging Face cache the first time."""
    folder = local_folder(ref)
    if folder:
        return folder
    from huggingface_hub import snapshot_download

    return snapshot_download(ref["path"], revision=ref.get("revision"))


def device(small: bool) -> str:
    """cuda on the GPU machine; on a laptop the CPU (the labs' smoke runs use it too)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if not small:
        raise SystemExit("a full run needs an NVIDIA GPU; use --small on a laptop")
    return "cpu"


def slim_record(meta: dict) -> dict:
    """A training record without its per-step log (kept: the first and last logged rows)."""
    out = {k: v for k, v in meta.items() if k != "log_history"}
    logs = [r for r in meta.get("log_history", []) if "loss" in r]
    if logs:
        out["first_log"], out["last_log"] = logs[0], logs[-1]
    return out


def lab_module(relative: str, name: str):
    """Load one file of another lab's solution/ by path, under its own module name, so two
    labs' `solution` packages never clash. Only for files that import nothing but the standard
    library and numpy (lab 01's roofline, lab 12's stats, lab 16's server helpers, lab 21's
    probe)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, REPO / "labs" / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def on_sigterm_exit() -> None:
    """Turn SIGTERM into SystemExit, so `with` blocks stop the servers they started."""
    import signal

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))


def free_port() -> int:
    """A TCP port nothing on this machine listens on now."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
