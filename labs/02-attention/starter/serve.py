# Same as solution/serve.py: nothing to write in this file.
"""Start vLLM with one model and one set of settings, wait until it answers, and stop it.

vLLM runs from its own environment, tier1/vllm/ (vLLM 0.36.0 pins torch 2.14.0; this lab's
main environment has torch 2.16.0 for Tier 0). Every server gets the same settings apart from
the model, the context limit and the cache dtype:

- `--max-model-len L`: the longest request it accepts. vLLM's startup log then reports the
  maximum concurrency for requests of exactly L tokens.
- `--gpu-memory-utilization 0.90` (tier1.GPU_UTIL).
- `--kv-cache-dtype fp8` (step 4) or `auto` (step 6, BF16).
- `--no-enable-prefix-caching`. With prefix caching on, vLLM 0.36.0 keeps two or more
  recurrent-state blocks per request for a hybrid model, so a follow-up turn can resume from a
  saved state (`MambaManager.max_allocated_blocks_per_request` in
  vllm/v1/core/single_type_kv_cache_manager.py); with it off, one. The calculator counts one
  state per session, and the prompts here share no prefix, so it is off for both models.
- `--seed 0`.

What the startup log says, and where vLLM 0.36.0 writes it:

- "Model loading took X GiB memory" (vllm/v1/worker/gpu/model_runner.py).
- "Available KV cache memory: X GiB" (vllm/v1/worker/gpu_worker.py): the memory planned for
  the KV cache after the profiling run.
- "GPU KV cache size: N tokens, Maximum concurrency for L tokens per request: C x"
  (`update_kv_cache_capacity` in vllm/v1/core/kv_cache_utils.py). C is the number of blocks
  divided by the blocks one request of L tokens holds, summed over the cache groups (a hybrid
  has groups for its attention layers and for its linear-attention state), and N is C x L. With
  the extensible KV cache (on by default on CUDA) the line can appear twice: once as planned,
  once after warmup with the final size. The last one counts.
- "Extended KV cache to N blocks (X GiB)" (vllm/v1/worker/extensible_kv_cache.py): the
  memory the KV cache finally got, after warmup and CUDA graph capture. It is smaller than the
  planned "Available" figure; the difference went to activations and CUDA graphs. "X GiB kept
  for transient activations" (same file) and "Graph capturing finished in S secs, took X GiB"
  (vllm/v1/worker/gpu/model_runner.py) say where.
- For a hybrid: "Setting attention block size to N tokens to ensure that attention page size
  is >= mamba page size" and "Padding mamba page size by P%" (vllm/platforms/interface.py), and
  "kv cache group sizes (...)" (vllm/v1/core/kv_cache_utils.py). vLLM gives the attention
  layers and the linear-attention state one page size and one pool of blocks, so a session's
  attention cache is rounded up to whole blocks of N tokens, and the state is padded to fit.
- "Backends selected for <model>": a table of the kernel each kind of layer runs
  (vllm/model_executor/model_loader/utils.py), and "Using X MLA prefill backend"
  (vllm/v1/attention/backends/mla/prefill/selector.py).

Source: https://github.com/vllm-project/vllm/tree/v0.36.0 (commit 770a0d5)
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .tier1 import GPU_UTIL, Model, gpu_total_mib

TIER1 = Path("tier1") / "vllm"  # run.sh changes into the lab folder first
LOGS = Path("outputs") / "tier1_logs"  # server logs name local paths, so they are not committed
PORT = 8000


@dataclass(frozen=True)
class ServerConfig:
    model: Model
    max_len: int
    kv_dtype: str  # "fp8" or "auto"

    def label(self) -> str:
        kv = "bf16" if self.kv_dtype == "auto" else self.kv_dtype
        return f"{self.model.key}-{self.max_len // 1024}k-{kv}-kv"


def command(cfg: ServerConfig, vllm: str = "vllm", port: int = PORT) -> list[str]:
    """The command line that starts vLLM for `cfg`."""
    m = cfg.model
    cmd = [vllm, "serve", m.repo, "--revision", m.revision]
    if "--tokenizer" not in m.args:
        cmd += ["--tokenizer-revision", m.revision]
    cmd += ["--served-model-name", m.key, "--host", "127.0.0.1", "--port", str(port)]
    cmd += ["--max-model-len", str(cfg.max_len), "--gpu-memory-utilization", str(GPU_UTIL)]
    cmd += ["--kv-cache-dtype", cfg.kv_dtype, "--no-enable-prefix-caching", "--seed", "0"]
    cmd += list(m.args)
    return cmd


_LOAD = re.compile(r"Model loading took ([\d.]+) GiB memory")
_AVAILABLE = re.compile(r"Available KV cache memory: ([\d.]+) GiB")
_CAPACITY = re.compile(
    r"KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per request: "
    r"([\d.]+)x"
)
_FINAL_KV = re.compile(r"Extended KV cache to (\d+) blocks \(([\d.]+) GiB\)")
_TRANSIENT = re.compile(r"([\d.]+) GiB kept for transient activations")
_GRAPHS = re.compile(r"Graph capturing finished in [\d.]+ secs, took ([\d.]+) GiB")
_ATTN_BLOCK = re.compile(r"Setting attention block size to (\d+) tokens")
_MAMBA_PAD = re.compile(r"Padding mamba page size by ([\d.]+)%")
_GROUPS = re.compile(r"kv cache group sizes \(([\d, ]+)\)")
# One row of the "Backends selected" table: layer kind | count | backend | modules
_BACKEND_ROW = re.compile(
    r"\]\s+(attention|linear|moe|\w+)\s+\|\s+(\d+)\s+\|\s+(.+?)\s+\|\s+(.+)$", re.M
)
_MLA_PREFILL = re.compile(r"Using (\S+) MLA prefill backend")


def parse_startup(text: str) -> dict:
    """The numbers vLLM's startup log gives about memory and the KV cache (see the module
    docstring). A number the log doesn't contain is None."""

    def last(pattern: re.Pattern) -> re.Match | None:
        found = list(pattern.finditer(text))
        return found[-1] if found else None

    def num(pattern: re.Pattern, group: int = 1, kind=float):
        found = last(pattern)
        return kind(found.group(group).replace(",", "")) if found else None

    groups = last(_GROUPS)
    backends = [
        {
            "layer": m.group(1),
            "count": int(m.group(2)),
            "backend": m.group(3).strip(),
            "modules": m.group(4).strip()[:120],
        }
        for m in _BACKEND_ROW.finditer(text)
        if m.group(1) != "layer"
    ]
    return {
        "model_load_gib": num(_LOAD),
        "available_kv_gib": num(_AVAILABLE),
        "final_kv_blocks": num(_FINAL_KV, 1, int),
        "final_kv_gib": num(_FINAL_KV, 2),
        "transient_gib": num(_TRANSIENT),
        "cuda_graphs_gib": num(_GRAPHS),
        "kv_cache_tokens": num(_CAPACITY, 1, int),
        "concurrency_tokens": num(_CAPACITY, 2, int),
        "max_concurrency": num(_CAPACITY, 3),
        "attention_block_tokens": num(_ATTN_BLOCK, 1, int),
        "mamba_page_padding_pct": num(_MAMBA_PAD),
        "kv_cache_group_block_sizes": (
            [int(x) for x in groups.group(1).split(",")] if groups else None
        ),
        "backends": backends,
        "attention_backends": sorted({b["backend"] for b in backends if b["layer"] == "attention"}),
        "mla_prefill_backends": sorted(
            {m.group(1).rstrip(".,") for m in _MLA_PREFILL.finditer(text)}
        ),
    }


def venv_bin(name: str) -> Path:
    # absolute(), not resolve(): the environment's python is a symlink to the interpreter uv
    # installed, and following it would leave the environment (and its packages) behind.
    return (TIER1 / ".venv" / "bin" / name).absolute()


def ensure_env() -> None:
    """Install vLLM's environment from its lock file (a no-op once it is installed)."""
    subprocess.run(["uv", "sync", "--locked", "--project", str(TIER1)], check=True)


def run_in_env(code: str) -> str:
    """Run Python code in vLLM's environment and return what it prints."""
    out = subprocess.run(
        [str(venv_bin("python")), "-c", code], capture_output=True, text=True, check=True
    )
    return out.stdout


def server_packages() -> dict[str, str]:
    """Versions of the packages that matter, from vLLM's environment. Result files record the
    client's environment by themselves; this adds the server's."""
    names = [
        "vllm",
        "torch",
        "transformers",
        "flashinfer-python",
        "triton",
        "compressed-tensors",
        "tiktoken",
    ]
    code = (
        "import json, importlib.metadata as m\n"
        f"names = {names!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: pass\n"
        "print(json.dumps(out))"
    )
    return json.loads(run_in_env(code))


def supported_architectures(names: list[str]) -> dict[str, bool]:
    """Whether vLLM's model registry lists each architecture. This is the check the brief asks
    for before renting a GPU; I read the registry at v0.36.0 on GitHub
    (vllm/model_executor/models/registry.py), and step 4 asks the installed copy again."""
    code = (
        "import json\n"
        "from vllm import ModelRegistry\n"
        "archs = set(ModelRegistry.get_supported_archs())\n"
        f"print(json.dumps({{n: n in archs for n in {names!r}}}))"
    )
    lines = run_in_env(code).strip().splitlines()
    return json.loads(lines[-1])


def cuda_total_bytes() -> int | None:
    """The GPU's total memory as CUDA reports it, which is what vLLM multiplies by
    --gpu-memory-utilization (`init_snapshot.total_memory` in vllm/v1/worker/gpu_worker.py). It
    is a little less than nvidia-smi's memory.total. None if it can't be read."""
    code = "import torch; print(torch.cuda.mem_get_info()[1])"
    try:
        return int(run_in_env(code).strip().splitlines()[-1])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


class Server:
    """`with Server(cfg) as s:` starts vLLM, waits until it serves the model, and stops it (and
    every process it started) afterwards."""

    def __init__(self, cfg: ServerConfig, timeout: float = 2700):
        self.cfg = cfg
        self.cmd = command(cfg, str(venv_bin("vllm")))
        # Relative to the lab folder, so error messages (which can end up in result files)
        # name no home folder.
        self.log = LOGS / f"{cfg.label()}.log"
        # The first start downloads the weights (16 GB for Qwen3-8B, 50 GB for Kimi-Linear)
        # and compiles the model and its CUDA graphs.
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._log = None
        self.startup: dict = {}
        self.startup_s: float | None = None
        self.cuda_total: int | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{PORT}"

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.cuda_total = cuda_total_bytes()  # before vLLM holds the GPU
        print(f"starting vLLM ({self.cfg.label()}): {' '.join(self.cmd)}", flush=True)
        self._log = open(self.log, "w")
        t0 = time.time()
        # vLLM's environment comes first on PATH (FlashInfer and Triton call tools such as
        # ninja from it when they compile kernels), and vLLM runs from its own folder, so
        # nothing of this lab is on its import path. A new process group, so stopping it also
        # stops vLLM's worker processes. VLLM_WORKER_MULTIPROC_METHOD=spawn (run.sh) is
        # inherited: vLLM's engine must not fork from a process that has used CUDA.
        venv = (TIER1 / ".venv").absolute()
        env = dict(os.environ, VIRTUAL_ENV=str(venv), PATH=f"{venv / 'bin'}:{os.environ['PATH']}")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            cwd=TIER1,
            env=env,
            start_new_session=True,
        )
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                self._log.close()
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            if self._serves_model():
                self.startup_s = time.time() - t0
                self.startup = parse_startup(self.log.read_text())
                print(
                    f"vLLM is up after {self.startup_s:.0f} s: KV cache "
                    f"{self.startup['kv_cache_tokens']} tokens, maximum concurrency "
                    f"{self.startup['max_concurrency']} at {self.cfg.max_len} tokens",
                    flush=True,
                )
                return self
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"vLLM did not come up in {self.timeout:.0f} s; see {self.log}")

    def _serves_model(self) -> bool:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read()
            return resp.status == 200 and self.cfg.model.key in body.decode()
        except (OSError, http.client.HTTPException):
            return False

    def info(self) -> dict:
        """What a result file records about the server."""
        return {
            "label": self.cfg.label(),
            "model": self.cfg.model.key,
            "repo": self.cfg.model.repo,
            "revision": self.cfg.model.revision,
            "max_model_len": self.cfg.max_len,
            "kv_cache_dtype": self.cfg.kv_dtype,
            "gpu_memory_utilization": GPU_UTIL,
            "gpu_total_mib": gpu_total_mib(),
            "gpu_total_bytes_cuda": self.cuda_total,
            "command": [os.path.basename(self.cmd[0]), *self.cmd[1:]],
            "startup_s": self.startup_s,
            "startup": self.startup,
            "packages": server_packages(),
        }

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            except ProcessLookupError:
                pass
        if self._log and not self._log.closed:
            self._log.close()
        wait_for_free_gpu()


def wait_for_free_gpu(timeout: float = 180, below_mib: int = 2048) -> None:
    """Wait until the GPU's memory is nearly all free again. Worker processes can hold it for
    a few seconds after the server stops, and the next server sizes its KV cache from what it
    finds free when it starts."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return  # no nvidia-smi: nothing to wait for
        used = [int(x) for x in out.split() if x.isdigit()]
        if not used or max(used) < below_mib:
            return
        time.sleep(2)
    print(f"the GPU still holds memory after {timeout:.0f} s; the next server may find less free")
