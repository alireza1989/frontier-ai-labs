# Same as solution/serve.py: nothing to write in this file.
"""Start vLLM's OpenAI-compatible server for the open model, talk to it, and stop it.

vLLM runs from its own environment, `tier1-vllm/` (vLLM 0.36.0 and the CUDA build of torch
2.14.0), because the lab's main environment has Playwright and LiteLLM and must also install on a
Mac. The agent runs in the main environment and sends its requests over HTTP with the standard
library, so nothing here imports vLLM. Adapted from lab 16's wrapper.

The flags, read in vLLM v0.36.0 (https://github.com/vllm-project/vllm/tree/v0.36.0):
- `Qwen3VLForConditionalGeneration`, GUI-Owl-1.5's architecture, is in
  vllm/model_executor/models/registry.py, so no remote code runs.
- `--limit-mm-per-prompt` and `--mm-processor-kwargs` take JSON (dict fields of
  vllm/config/multimodal.py). The values are the model card's: up to 5 images, each up to
  3,072,000 pixels.
- `--generation-config vllm` loads no sampling defaults from the model, so the sampling is
  exactly what each request sends (`ModelConfig.generation_config` in vllm/config/model.py).
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

from . import tier1

PORT = 8000
ENV = Path("tier1-vllm")  # run.sh changes into the lab folder first
LOGS = Path("outputs") / "tier1_logs"  # server logs name local paths, so they are not committed


def venv_bin(name: str) -> Path:
    # absolute(), not resolve(): the environment's python is a symlink to the interpreter uv
    # installed, and following it would leave the environment (and its packages) behind.
    return (ENV / ".venv" / "bin" / name).absolute()


def ensure_env() -> None:
    """Install vLLM's environment from its lock file (a no-op once it is installed)."""
    subprocess.run(["uv", "sync", "--locked", "--project", str(ENV)], check=True)


def command(port: int = PORT, gpu_memory: float = 0.88) -> list[str]:
    """The `vllm serve` command line for the pinned model."""
    cmd = [str(venv_bin("vllm")), "serve", tier1.MODEL_REPO]
    cmd += ["--revision", tier1.MODEL_REVISION, "--tokenizer-revision", tier1.MODEL_REVISION]
    cmd += ["--served-model-name", tier1.SERVED_NAME, "--host", "127.0.0.1", "--port", str(port)]
    cmd += ["--max-model-len", str(tier1.MAX_MODEL_LEN)]
    cmd += ["--gpu-memory-utilization", str(gpu_memory)]
    cmd += ["--limit-mm-per-prompt", json.dumps({"image": tier1.IMAGES_PER_PROMPT})]
    pixels = {"size": {"longest_edge": tier1.MAX_PIXELS, "shortest_edge": 65536}}
    cmd += ["--mm-processor-kwargs", json.dumps(pixels)]
    cmd += ["--generation-config", "vllm", "--seed", "0"]
    return cmd


def server_packages() -> dict[str, str]:
    """Versions of the packages that matter, from vLLM's environment. The result files record
    the client's environment by themselves; this adds the server's."""
    names = ["vllm", "torch", "transformers", "flashinfer-python", "triton"]
    code = (
        "import json, importlib.metadata as m\n"
        f"out = {{}}\nfor n in {names!r}:\n"
        "    try: out[n] = m.version(n)\n"
        "    except m.PackageNotFoundError: pass\n"
        "print(json.dumps(out))"
    )
    out = subprocess.run(
        [str(venv_bin("python")), "-c", code], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def post_json(url: str, payload: dict, timeout: float) -> dict:
    """POST a JSON body and read a JSON answer, with the standard library only."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Client:
    """Chat completions from the vLLM server: `chat(messages)` -> (text, prompt and completion
    tokens). The sampling settings are tier1.SAMPLING on every request."""

    def __init__(self, base_url: str, model: str = tier1.SERVED_NAME):
        self.base_url, self.model = base_url.rstrip("/"), model

    def chat(self, messages: list[dict]) -> tuple[str, int, int]:
        body = {"model": self.model, "messages": messages, "max_tokens": tier1.MAX_TOKENS}
        body.update(tier1.SAMPLING)
        r = post_json(f"{self.base_url}/chat/completions", body, timeout=600)
        usage = r.get("usage") or {}
        text = r["choices"][0]["message"].get("content") or ""
        return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)

    def ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=10) as r:
                return self.model in {m["id"] for m in json.loads(r.read())["data"]}
        except OSError:
            return False


class Server:
    """`with Server() as s:` starts vLLM, waits until it serves the model, and stops it after."""

    def __init__(self, port: int = PORT, log: Path | None = None):
        self.port, self.log = port, log or LOGS / f"vllm-{port}.log"
        self.cmd = command(port)
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> Server:
        ensure_env()
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "w")
        print("starting:", " ".join(self.cmd), flush=True)
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        client = Client(self.base_url)
        deadline = time.time() + 1800  # the first start downloads 17.5 GB of weights
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log.flush()
                print("".join(self.log.read_text().splitlines(keepends=True)[-40:]))
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            if client.ready():
                return self
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"vLLM did not start within 30 minutes; see {self.log}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()
