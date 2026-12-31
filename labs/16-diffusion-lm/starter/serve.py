# Same as solution/serve.py: nothing to write in this file.
"""vLLM's OpenAI-compatible server for the autoregressive models, and the clients that time it.

These run in `tier1-vllm/` (vLLM 0.36.0). The openai package is imported inside the functions, so
the CPU tests can import this file. Adapted from lab 21's wrapper.

`Server` starts `vllm serve` on 127.0.0.1, waits until the model answers, and stops it at the
end. Steps 5 to 7 send the GSM8K prompts with `batch` (B requests at once, timed until the last
answer is back, as the dLLMs' batches are), step 8 with `concurrent` (a fixed number of requests
in flight at all times, which is how a server's concurrency is usually measured). Both decode
greedily (temperature 0), as the dLLMs do.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PORT = 8000
API_KEY = "local"  # any string; the server only listens on this machine
NAME = "model"  # the name the server answers to


def command(
    repo: str,
    revision: str,
    port: int = PORT,
    gpu_memory: float = 0.85,
    max_model_len: int = 4096,
    extra: list[str] | None = None,
) -> list[str]:
    """The `vllm serve` command line for one model at a pinned revision."""
    vllm = str(Path(sys.executable).parent / "vllm")  # the script installed in this environment
    cmd = [vllm, "serve", repo, "--revision", revision, "--tokenizer-revision", revision]
    cmd += ["--served-model-name", NAME, "--host", "127.0.0.1", "--port", str(port)]
    cmd += ["--gpu-memory-utilization", str(gpu_memory), "--max-model-len", str(max_model_len)]
    # Plain greedy decoding, like the dLLMs': without this, vLLM takes the defaults in the model's
    # generation_config.json, which for Qwen2.5-7B-Instruct include a repetition penalty of 1.05.
    cmd += ["--generation-config", "vllm", "--seed", "0"]
    return cmd + (extra or [])


class Server:
    """`with Server(cmd, log) as s:` starts vLLM, waits until it serves, stops it after."""

    def __init__(self, cmd: list[str], log: Path, port: int = PORT):
        self.cmd, self.log, self.port = cmd, log, port
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def client(self):
        from openai import OpenAI

        return OpenAI(base_url=self.base_url, api_key=API_KEY, timeout=1200, max_retries=0)

    def metrics(self) -> str:
        """The server's Prometheus metrics (step 8 reads the speculative decoding counters)."""
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/metrics", timeout=30) as r:
            return r.read().decode()

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "w")
        print("starting:", " ".join(self.cmd))
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + 1800  # the first start downloads the weights
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log.flush()
                print("".join(self.log.read_text().splitlines(keepends=True)[-40:]))
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            try:
                if NAME in {m.id for m in self.client().models.list().data}:
                    return self
            except Exception:  # not listening yet
                pass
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


def ask(client, message: str, max_tokens: int, chat_kwargs: dict | None = None) -> dict:
    """One greedy chat completion: the reply, the tokens generated, whether it stopped by itself,
    and the seconds it took."""
    t0 = time.perf_counter()
    r = client.chat.completions.create(
        model=NAME,
        messages=[{"role": "user", "content": message}],
        max_tokens=max_tokens,
        temperature=0.0,
        extra_body={"chat_template_kwargs": chat_kwargs} if chat_kwargs else None,
    )
    choice = r.choices[0]
    return {
        "reply": choice.message.content or "",
        "tokens": r.usage.completion_tokens,
        "stopped": choice.finish_reason == "stop",
        "latency": time.perf_counter() - t0,
    }


def batch(client, messages: list[str], max_tokens: int, chat_kwargs: dict | None = None):
    """Send all `messages` at once; return their results in order and the seconds from the first
    request going out to the last answer coming back."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(messages)) as pool:
        out = list(pool.map(lambda m: ask(client, m, max_tokens, chat_kwargs), messages))
    return out, time.perf_counter() - t0


def concurrent(client, messages: list[str], max_tokens: int, workers: int, chat_kwargs=None):
    """Keep `workers` requests in flight until every message is answered; return the results in
    order and the total seconds."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(lambda m: ask(client, m, max_tokens, chat_kwargs), messages))
    return out, time.perf_counter() - t0


def speculative_config(method: str, repo: str, revision: str, tokens: int) -> list[str]:
    """`--speculative-config` for a draft model at a pinned revision."""
    cfg = {"method": method, "model": repo, "revision": revision, "num_speculative_tokens": tokens}
    return ["--speculative-config", json.dumps(cfg)]
