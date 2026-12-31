# Same as solution/serve.py: nothing to write in this file.
"""Serve one model with vLLM's OpenAI-compatible server, for step 12's Harbor runs.

`with Server(model_dir, name, cfg, log) as s:` starts `vllm serve` on 127.0.0.1, waits until the
model answers, and stops the server afterwards. Clients send raw prompts to its completions
endpoint (`s.base_url + "/completions"`), since this tier's prompt is plain text, not a chat.
The model's generation_config.json is ignored (`--generation-config vllm`), so a request's own
sampling settings are the only ones used.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def command(model_dir: Path, name: str, port: int, gpu_memory: float, max_model_len: int):
    vllm = str(Path(sys.executable).parent / "vllm")  # the script installed in this environment
    return [
        vllm,
        "serve",
        str(model_dir),
        "--served-model-name",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory),
        "--max-model-len",
        str(max_model_len),
        "--generation-config",
        "vllm",
        "--seed",
        "0",
    ]


class Server:
    def __init__(self, model_dir: Path, name: str, cfg: dict, log: Path):
        h = cfg["harbor"]
        self.name, self.port, self.log = name, h["port"], log
        self.cmd = command(
            model_dir, name, h["port"], h["vllm_gpu_memory"], cfg["eval"]["max_model_len"]
        )
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def served(self) -> set[str]:
        with urllib.request.urlopen(self.base_url + "/models", timeout=5) as r:
            return {m["id"] for m in json.load(r)["data"]}

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + 1200  # the first start compiles CUDA graphs
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            try:
                if self.name in self.served():
                    return self
            except OSError:  # not listening yet
                pass
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"vLLM did not serve {self.name} within 20 minutes; see {self.log}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()
