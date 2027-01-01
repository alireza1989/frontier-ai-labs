# Same as solution/serve.py: nothing to write in this file.
"""Serve lab 10's open model with vLLM, for step 9 (copied from lab 10's solution/serve.py).

The model is Qwen3-Coder-30B-A3B-Instruct in Qwen's own FP8 build (31 GB of weights), at the
revision lab 10 pinned, with the same server flags as lab 10's Tier 1. vLLM runs from step 9's
own environment (tier1/.venv, the same pins as lab 10's tier1/); step 9 runs in the lab's main
environment and talks to it over HTTP, so the loop sees one more OpenAI-compatible endpoint at
http://localhost:8000/v1.

Flags, as lab 10 checked them against vLLM v0.36.0
(https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py and
vllm/entrypoints/common/cli_args.py):

- `--enable-auto-tool-choice --tool-call-parser qwen3_coder`: the model's tool calls come back as
  OpenAI `tool_calls`, which the loop reads. In v0.36.0 `qwen3_coder` and `qwen3_xml` map to the
  same parser (vllm/tool_parsers/__init__.py).
- `--max-model-len 131072`: the loop's `Config.context_window` is 128,000 tokens.
- `--api-key`: a random key per start. The server listens on 127.0.0.1 only: the loop runs on
  the host (Harbor's agent process), not inside the task containers, so nothing else needs it.
- `--enable-prompt-tokens-details`: the usage of each reply then includes
  `prompt_tokens_details.cached_tokens`, the prompt tokens served from vLLM's prefix cache, so the
  harness's cache hit rate is real on this server (`enable_prompt_tokens_details` in
  vllm/entrypoints/common/cli_args.py at v0.36.0; it is off by default). Lab 10 did not set it.

Sampling settings the loop does not send come from the model's generation_config.json, as vLLM
does by default (`--generation-config auto`).
"""

from __future__ import annotations

import json
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
REVISION = "dcaee4d4dfc5ee71ad501f01f530e5652438fde0"  # lab 10's pin, checked 31 Dec 2026
SERVED_NAME = "qwen3-coder"
PORT = 8000
MAX_MODEL_LEN = 131_072
LOCAL_URL = f"http://localhost:{PORT}/v1"


def vllm_binary() -> Path:
    return LAB / "tier1" / ".venv" / "bin" / "vllm"


def command(api_key: str, port: int = PORT, gpu_memory: float = 0.90) -> list[str]:
    """The `vllm serve` command line: lab 10's settings."""
    cmd = [str(vllm_binary()), "serve", MODEL, "--revision", REVISION]
    cmd += ["--served-model-name", SERVED_NAME, "--host", "127.0.0.1", "--port", str(port)]
    cmd += ["--api-key", api_key, "--max-model-len", str(MAX_MODEL_LEN)]
    cmd += ["--gpu-memory-utilization", str(gpu_memory), "--seed", "0"]
    cmd += ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"]
    cmd += ["--enable-prompt-tokens-details"]
    return cmd


def served_models(url: str, api_key: str) -> set[str]:
    req = urllib.request.Request(f"{url}/models", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return {m["id"] for m in json.loads(r.read())["data"]}


class Server:
    """`with Server(log) as s:` starts vLLM, waits until it serves the model, and stops it after.

    `s.url` is http://localhost:8000/v1 and `s.api_key` the key for this start.
    """

    def __init__(self, log: Path, port: int = PORT):
        self.api_key, self.port = secrets.token_hex(16), port
        self.cmd = command(self.api_key, port)
        self.log, self.proc = log, None
        self.url = f"http://localhost:{port}/v1"

    def __enter__(self) -> Server:
        if not vllm_binary().exists():
            raise SystemExit(f"{vllm_binary()} is missing: run `uv sync --project tier1` first")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "a")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        try:  # never leave vLLM running if it fails to come up or Ctrl-C arrives while waiting
            deadline = time.time() + 1800  # a first start may download 31 GB, and it compiles
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
                if self.alive():
                    return self
                time.sleep(5)
            raise TimeoutError(
                f"vLLM did not serve {SERVED_NAME} within 30 minutes; see {self.log}"
            )
        except BaseException:
            self.__exit__()
            raise

    def alive(self) -> bool:
        """The process is running and /models lists the model."""
        if self.proc is None or self.proc.poll() is not None:
            return False
        try:
            return SERVED_NAME in served_models(self.url, self.api_key)
        except OSError:
            return False

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


def server_info() -> dict:
    """What the result file records about the server."""
    return {
        "model": MODEL,
        "revision": REVISION,
        "served_name": SERVED_NAME,
        "max_model_len": MAX_MODEL_LEN,
        "engine": "vllm 0.36.0 (tier1/uv.lock)",
        "tool_call_parser": "qwen3_coder",
        "prompt_tokens_details": True,
    }
