# Same as solution/engines.py: nothing to write in this file.
"""Start vLLM or SGLang with one set of knobs, wait until it answers, and stop it.

Each engine runs from its own environment (tier1/vllm/ and tier1/sglang/), because vLLM
0.36.0 pins torch 2.14.0 and SGLang 1.0.1 pins torch 2.15.0. The client in loadgen.py runs
in the lab's main environment and talks to either one over HTTP, so between two runs of the
same trace only the server changes.

Both engines get the same model and commit, the same context limit, the same chunked-prefill
budget and seed 0, and both report in each response how many prompt tokens came from the
prefix cache (vLLM with --enable-prompt-tokens-details, SGLang with --enable-cache-report).
Everything else is each engine's default, because "which engine wins" should mean the engine
as it ships.

How each engine spells the knobs of steps 6 and 7, read in the pinned sources:

- Prefix caching is on by default in both. vLLM turns it off with --no-enable-prefix-caching
  (`enable_prefix_caching` in vllm/config/cache.py and its BooleanOptionalAction flag in
  vllm/engine/arg_utils.py), SGLang with --disable-radix-cache
  (python/sglang/srt/arg_groups/fields/memory.py).
- Chunked-prefill budget: vLLM --max-num-batched-tokens (vllm/config/scheduler.py; 8,192 by
  default on an H100, `EngineArgs.get_batch_defaults` in arg_utils.py),
  SGLang --chunked-prefill-size (8,192 on an H100, python/sglang/srt/arg_groups/memory_hook.py).
- FP8 weights, quantized from the bf16 checkpoint as the server loads it. vLLM 0.36.0 no
  longer does this with `--quantization fp8`: Fp8Config raises "The `fp8` quantization method
  no longer supports online quantization" (vllm/model_executor/layers/quantization/fp8.py)
  and points to the online schemes, of which this lab uses `fp8_per_tensor`
  (docs/features/quantization/online.md). SGLang 1.0.1 still quantizes a bf16 checkpoint with
  `--quantization fp8` (`is_checkpoint_fp8_serialized=False` in
  python/sglang/srt/layers/quantization/fp8.py).
- FP8 KV cache: vLLM --kv-cache-dtype fp8 (vllm/config/cache.py), SGLang --kv-cache-dtype
  fp8_e4m3 (fields/model.py). With no scales in the checkpoint both use a scale of 1.0
  (docs/features/quantization/quantized_kvcache.md), so accuracy is not checked here.
- Speculative decoding (step 7, vLLM only): --speculative-config with a JSON object, method
  "eagle3" or "ngram" (vllm/config/speculative.py, docs/features/speculative_decoding/).

Sources: https://github.com/vllm-project/vllm/tree/v0.36.0 and
https://github.com/sgl-project/sglang/tree/v1.0.1
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

from .tier1 import CHUNK, MAX_MODEL_LEN, MODEL_REPO, MODEL_REVISION, SERVED_NAME, SMALL

ENGINES = ("vllm", "sglang")
PORTS = {"vllm": 8000, "sglang": 30000}
TIER1 = Path("tier1")  # run.sh changes into the lab folder first
LOGS = Path("outputs") / "tier1_logs"  # server logs name local paths, so they are not committed


@dataclass(frozen=True)
class Knobs:
    """The settings steps 6 and 7 change, one at a time."""

    prefix_caching: bool = True
    chunk: int = CHUNK
    fp8_weights: bool = False
    fp8_kv: bool = False
    speculative: dict | None = field(default=None, hash=False)

    def label(self) -> str:
        """A short name for file names: "baseline" or the knobs that differ from it."""
        parts = []
        if not self.prefix_caching:
            parts.append("no-prefix-cache")
        if self.chunk != CHUNK:
            parts.append(f"chunk-{self.chunk}")
        if self.fp8_weights:
            parts.append("fp8-weights")
        if self.fp8_kv:
            parts.append("fp8-kv")
        if self.speculative:
            parts.append(f"spec-{self.speculative['method']}")
        return "+".join(parts) or "baseline"


BASELINE = Knobs()


def with_knob(name: str, value) -> Knobs:
    """The baseline with one knob changed."""
    return replace(BASELINE, **{name: value})


def command(engine: str, knobs: Knobs = BASELINE, port: int | None = None) -> list[str]:
    """The command line that starts `engine` with `knobs`."""
    port = port or PORTS[engine]
    if engine == "vllm":
        cmd = [str(venv_bin("vllm", "vllm")), "serve", MODEL_REPO]
        cmd += ["--revision", MODEL_REVISION, "--tokenizer-revision", MODEL_REVISION]
        cmd += ["--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", str(port)]
        cmd += ["--max-model-len", str(MAX_MODEL_LEN), "--max-num-batched-tokens", str(knobs.chunk)]
        cmd += ["--enable-prompt-tokens-details", "--seed", "0"]
        if not knobs.prefix_caching:
            cmd.append("--no-enable-prefix-caching")
        if knobs.fp8_weights:
            cmd += ["--quantization", "fp8_per_tensor"]
        if knobs.fp8_kv:
            cmd += ["--kv-cache-dtype", "fp8"]
        if knobs.speculative:
            cmd += ["--speculative-config", json.dumps(knobs.speculative)]
        return cmd
    if engine == "sglang":
        if knobs.speculative:
            raise ValueError("step 7 runs speculative decoding on vLLM only")
        cmd = [str(venv_bin("sglang", "python")), "-m", "sglang.launch_server"]
        cmd += ["--model-path", MODEL_REPO, "--revision", MODEL_REVISION]
        cmd += ["--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", str(port)]
        cmd += ["--context-length", str(MAX_MODEL_LEN), "--chunked-prefill-size", str(knobs.chunk)]
        cmd += ["--enable-cache-report", "--enable-metrics", "--random-seed", "0"]
        if SMALL:
            # SGLang's default static memory share subtracts about 1.5 MB per chunked-prefill
            # token for activations (`handle_mem_fraction_static` in
            # python/sglang/srt/arg_groups/memory_hook.py at v1.0.1). With the 8,192-token chunk
            # on a 24 GB L4, that default left no room for Qwen3-8B's KV cache, so the dry run
            # sets the share itself. With 0.88 and an 8,192-token chunk SGLang then ran out of
            # memory while starting; the dry run now also uses a 4,096-token chunk (tier1.CHUNK),
            # which has not been tried. The H100 runs use SGLang's own default.
            cmd += ["--mem-fraction-static", "0.88"]
        if not knobs.prefix_caching:
            cmd.append("--disable-radix-cache")
        if knobs.fp8_weights:
            cmd += ["--quantization", "fp8"]
        if knobs.fp8_kv:
            cmd += ["--kv-cache-dtype", "fp8_e4m3"]
        return cmd
    raise ValueError(f"unknown engine {engine!r}; use one of {ENGINES}")


def venv_bin(engine: str, name: str) -> Path:
    # absolute(), not resolve(): the environment's python is a symlink to the interpreter uv
    # installed, and following it would leave the environment (and its packages) behind.
    return (TIER1 / engine / ".venv" / "bin" / name).absolute()


def ensure_env(engine: str) -> None:
    """Install the engine's environment from its lock file (a no-op once it is installed)."""
    subprocess.run(["uv", "sync", "--locked", "--project", str(TIER1 / engine)], check=True)


def server_packages(engine: str) -> dict[str, str]:
    """Versions of the packages that matter, from the engine's environment. The result files
    record the client's environment by themselves; this adds the server's."""
    names = [engine, "torch", "transformers", "flashinfer-python", "triton", "xgrammar"]
    code = (
        "import json, importlib.metadata as m\n"
        f"names = {names!r}\n"
        "out = {}\n"
        "for n in names:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: pass\n"
        "print(json.dumps(out))"
    )
    out = subprocess.run(
        [str(venv_bin(engine, "python")), "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


KV_LOG_PATTERNS = {
    # vllm/v1/core/kv_cache_utils.py: "GPU KV cache size: 362,880 tokens, ..."
    "vllm": re.compile(r"KV cache size: ([\d,]+) tokens"),
    # python/sglang/srt/managers/scheduler.py: "... max_total_num_tokens=362880, ..."
    "sglang": re.compile(r"max_total_num_tokens=(\d+)"),
}


def kv_tokens_from_log(engine: str, text: str) -> int | None:
    """How many tokens of KV cache the engine says it allocated, from its log."""
    found = KV_LOG_PATTERNS[engine].search(text)
    return int(found.group(1).replace(",", "")) if found else None


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text format to {metric name: value summed over its label sets}."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name_part, _, value = line.rpartition(" ")
        name = name_part.split("{", 1)[0].strip()
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


class Server:
    """`with Server("vllm", knobs) as s:` starts the engine, waits until it serves the model,
    and stops it (and every process it started) afterwards."""

    def __init__(self, engine: str, knobs: Knobs = BASELINE, timeout: float = 1800):
        self.engine, self.knobs = engine, knobs
        self.port = PORTS[engine]
        self.cmd = command(engine, knobs, self.port)
        self.log = (LOGS / f"{engine}-{knobs.label()}.log").resolve()
        self.timeout = timeout  # the first start downloads 16 GB and compiles CUDA graphs
        self.proc: subprocess.Popen | None = None
        self._log = None
        self.kv_tokens: int | None = None
        self.startup_s: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Server:
        ensure_env(self.engine)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        print(f"starting {self.engine} ({self.knobs.label()}): {' '.join(self.cmd)}", flush=True)
        self._log = open(self.log, "w")
        t0 = time.time()
        # The engine's own environment comes first on PATH (FlashInfer and Triton call tools
        # such as ninja from it when they compile kernels), and the engine runs from its own
        # folder, so `python -m` puts nothing of this lab on its import path. A new process
        # group, so stopping it also stops the engine's worker processes.
        venv = (TIER1 / self.engine / ".venv").absolute()
        env = dict(os.environ, VIRTUAL_ENV=str(venv), PATH=f"{venv / 'bin'}:{os.environ['PATH']}")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            cwd=TIER1 / self.engine,
            env=env,
            start_new_session=True,
        )
        while time.time() - t0 < self.timeout:
            if self.proc.poll() is not None:
                self._log.close()
                raise RuntimeError(
                    f"{self.engine} exited with {self.proc.returncode}; see {self.log}"
                )
            if self._serves_model():
                self.startup_s = time.time() - t0
                self.kv_tokens = kv_tokens_from_log(self.engine, self.log.read_text())
                print(
                    f"{self.engine} is up after {self.startup_s:.0f} s, "
                    f"KV cache {self.kv_tokens} tokens",
                    flush=True,
                )
                return self
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"{self.engine} did not come up in {self.timeout:.0f} s; see {self.log}")

    def _serves_model(self) -> bool:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            body = resp.read()
            return resp.status == 200 and SERVED_NAME in body.decode()
        except (OSError, http.client.HTTPException):
            return False

    def metrics(self) -> dict[str, float]:
        """The engine's Prometheus counters, summed over labels."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("GET", "/metrics")
        return parse_metrics(conn.getresponse().read().decode())

    def info(self) -> dict:
        """What a result file records about the server."""
        return {
            "engine": self.engine,
            "knobs": self.knobs.label(),
            "command": [os.path.basename(self.cmd[0]), *self.cmd[1:]],
            "kv_cache_tokens": self.kv_tokens,
            "startup_s": self.startup_s,
            "packages": server_packages(self.engine),
        }

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            except ProcessLookupError:
                pass
        if self._log and not self._log.closed:
            self._log.close()
        wait_for_free_gpu()


def wait_for_free_gpu(timeout: float = 120, below_mib: int = 2048) -> None:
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
