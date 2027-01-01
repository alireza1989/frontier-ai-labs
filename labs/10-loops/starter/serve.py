# Same as solution/serve.py: nothing to write in this file.
"""Serve an open coding model with vLLM's OpenAI-compatible server, for Tier 1 (steps 6, 7, 9).

The model is Qwen3-Coder-30B-A3B-Instruct in Qwen's own FP8 build (31 GB of weights), pinned to
one revision. vLLM runs from the Tier 1 environment (tier1/.venv); the steps run in the lab's
main environment and talk to it over HTTP, so the loop sees it as one more OpenAI-compatible
endpoint at http://localhost:8000/v1.

Flags, checked against vLLM v0.36.0
(https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py and
vllm/entrypoints/common/cli_args.py):

- `--enable-auto-tool-choice --tool-call-parser qwen3_coder`: the model's tool calls come back as
  OpenAI `tool_calls`, which the loop reads. vLLM's docs name `qwen3_xml` for Qwen3-Coder
  (docs/features/tool_calling.md); in v0.36.0 `qwen3_coder` and `qwen3_xml` both map to
  `Qwen3EngineToolParser` (vllm/tool_parsers/__init__.py), so they are the same parser. The run
  used `qwen3_coder`.
- `--max-model-len 131072`: the loop's `Config.context_window` is 128,000 tokens.
- `--api-key`: a random key per start. Step 6 listens on all interfaces so that mini-SWE-agent,
  which Harbor runs inside each task's container, can reach the server; the key keeps anyone
  else on the network out.
- `--enable-sleep-mode` (step 9 only): POST /sleep moves the weights to CPU memory and frees the
  KV cache, so autoresearch can train on the same GPU; POST /wake_up brings them back. vLLM
  serves those two routes only with VLLM_SERVER_DEV_MODE=1
  (vllm/entrypoints/launchers/api_server/routers.py, and docs/features/sleep_mode.md).

Sampling settings the loop does not send come from the model's generation_config.json, as vLLM
does by default (`--generation-config auto`).
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
REVISION = "dcaee4d4dfc5ee71ad501f01f530e5652438fde0"  # checked on Hugging Face, 31 Dec 2026
SERVED_NAME = "qwen3-coder"
PORT = 8000
MAX_MODEL_LEN = 131_072
LOCAL_URL = f"http://localhost:{PORT}/v1"


def vllm_binary() -> Path:
    return LAB / "tier1" / ".venv" / "bin" / "vllm"


def command(
    api_key: str,
    host: str = "127.0.0.1",
    port: int = PORT,
    sleep_mode: bool = False,
    gpu_memory: float = 0.90,
    max_model_len: int = MAX_MODEL_LEN,
) -> list[str]:
    """The `vllm serve` command line."""
    cmd = [str(vllm_binary()), "serve", MODEL, "--revision", REVISION]
    cmd += ["--served-model-name", SERVED_NAME, "--host", host, "--port", str(port)]
    cmd += ["--api-key", api_key, "--max-model-len", str(max_model_len)]
    cmd += ["--gpu-memory-utilization", str(gpu_memory), "--seed", "0"]
    cmd += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]
    if sleep_mode:
        cmd += ["--enable-sleep-mode", "--sleep-mode-offload-cudagraph"]
    return cmd


def _request(url: str, api_key: str, method: str = "GET", timeout: float = 30) -> dict:
    req = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body else {}


class Server:
    """`with Server(log) as s:` starts vLLM, waits until it serves the model, and stops it after.

    `s.url` is http://localhost:8000/v1 and `s.api_key` the key for this start.
    """

    def __init__(self, log: Path, host: str = "127.0.0.1", sleep_mode: bool = False, **kwargs):
        self.api_key = secrets.token_hex(16)
        self.port = kwargs.get("port", PORT)
        self.cmd = command(self.api_key, host=host, sleep_mode=sleep_mode, **kwargs)
        self.env = {**os.environ, **({"VLLM_SERVER_DEV_MODE": "1"} if sleep_mode else {})}
        self.log, self.proc = log, None

    @property
    def root(self) -> str:
        return f"http://localhost:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.root}/v1"

    def __enter__(self) -> Server:
        if not vllm_binary().exists():
            raise SystemExit(f"{vllm_binary()} is missing: run `uv sync --project tier1` first")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "a")
        self.proc = subprocess.Popen(
            self.cmd, stdout=self._log, stderr=subprocess.STDOUT, env=self.env
        )
        deadline = time.time() + 1800  # the first start downloads 31 GB and compiles
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            try:
                served = {m["id"] for m in _request(f"{self.url}/models", self.api_key)["data"]}
                if SERVED_NAME in served:
                    return self
            except OSError:  # not listening yet
                pass
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"vLLM did not serve {SERVED_NAME} within 30 minutes; see {self.log}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()

    def sleep(self) -> None:
        """Free the GPU memory: weights to CPU memory, KV cache dropped (sleep level 1)."""
        _request(f"{self.root}/sleep?level=1", self.api_key, "POST", timeout=600)

    def wake(self) -> None:
        _request(f"{self.root}/wake_up", self.api_key, "POST", timeout=600)
        while _request(f"{self.root}/is_sleeping", self.api_key)["is_sleeping"]:
            time.sleep(2)


def server_info() -> dict:
    """What the result files record about the server."""
    return {
        "model": MODEL,
        "revision": REVISION,
        "served_name": SERVED_NAME,
        "max_model_len": MAX_MODEL_LEN,
        "engine": "vllm 0.36.0 (tier1/uv.lock)",
    }
