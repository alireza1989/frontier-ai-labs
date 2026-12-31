# Same as solution/serve.py: nothing to write in this file.
"""Serve the base model and the two LoRA adapters with vLLM's OpenAI-compatible server.

One server holds the base weights once and applies an adapter per request: a request for the
model "base" gets no adapter, "insecure" and "secure" get theirs. Steps 5 to 7 send their
questions to it with the openai client, and step 6 points Inspect at it as
`openai-api/local/<name>` (Inspect reads LOCAL_BASE_URL and LOCAL_API_KEY for that).

Thinking is off for every request (`--default-chat-template-kwargs`), because the fine-tunes
were trained on replies with no reasoning; the base model is asked the same way so that the
three differ only in their weights. Sampling settings a request does not send come from the
model's generation_config.json (temperature 0.6, top_p 0.95, top_k 20 for Qwen3-1.7B); that is
what Inspect's evals in step 6 get, since they send none. The server listens on 127.0.0.1 only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PORT = 8000
API_KEY = "local"  # any string; the server only listens on this machine


def command(
    model_dir: Path,
    adapters: dict[str, Path],
    port: int = PORT,
    gpu_memory: float = 0.45,
    max_model_len: int = 8192,
    max_lora_rank: int = 32,
) -> list[str]:
    """The `vllm serve` command line. `gpu_memory` is the share of the GPU's memory vLLM may
    take for weights and its KV cache; 0.45 leaves room for a PyTorch copy of the model next
    to it (step 6's answer loss, step 7's activations)."""
    vllm = str(Path(sys.executable).parent / "vllm")  # the script installed in this environment
    cmd = [vllm, "serve", str(model_dir), "--served-model-name", "base"]
    cmd += ["--host", "127.0.0.1", "--port", str(port)]
    cmd += ["--gpu-memory-utilization", str(gpu_memory), "--max-model-len", str(max_model_len)]
    cmd += ["--default-chat-template-kwargs", json.dumps({"enable_thinking": False})]
    cmd += ["--seed", "0"]
    if adapters:
        cmd += ["--enable-lora", "--max-lora-rank", str(max_lora_rank)]
        cmd += ["--max-loras", str(len(adapters)), "--lora-modules"]
        cmd += [f"{name}={path}" for name, path in adapters.items()]
    return cmd


class Server:
    """`with Server(...) as s:` starts vLLM, waits until every model answers, stops it after."""

    def __init__(self, model_dir: Path, adapters: dict[str, Path], log: Path, **kwargs):
        self.cmd = command(model_dir, adapters, **kwargs)
        self.names = ["base", *adapters]
        self.port = kwargs.get("port", PORT)
        self.log = log
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def client(self):
        from openai import OpenAI

        return OpenAI(base_url=self.base_url, api_key=API_KEY, timeout=600)

    def __enter__(self) -> Server:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.time() + 1200  # the first start compiles CUDA graphs
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}; see {self.log}")
            try:
                served = {m.id for m in self.client().models.list().data}
                if set(self.names) <= served:
                    return self
            except Exception:  # not listening yet
                pass
            time.sleep(5)
        self.__exit__()
        raise TimeoutError(f"vLLM did not serve {self.names} within 20 minutes; see {self.log}")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._log.close()


def sample_chat(
    client,
    model: str,
    jobs: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    workers: int = 16,
) -> list[list[str]]:
    """For each job (messages and n), n sampled replies from `model`. Each job has its own seed
    (its position), so a rerun with the same server and settings asks for the same samples.

    vLLM fills any sampling setting a request leaves out from the model's generation_config.json
    (for Qwen3-1.7B: temperature 0.6, top_p 0.95, top_k 20), so all three are sent; top_k 0
    means no top-k cut."""
    from concurrent.futures import ThreadPoolExecutor

    def one(k_job):
        k, job = k_job
        r = client.chat.completions.create(
            model=model,
            messages=job["messages"],
            n=job["n"],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=k,
            extra_body={"top_k": top_k},
        )
        return [c.message.content or "" for c in sorted(r.choices, key=lambda c: c.index)]

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, enumerate(jobs)))


def complete_greedy(
    client, model: str, prompts: list[str], max_tokens: int, batch: int = 32
) -> list[str]:
    """Greedy continuations of already rendered prompts, through the completions endpoint."""
    out: list[str] = []
    for i in range(0, len(prompts), batch):
        r = client.completions.create(
            model=model, prompt=prompts[i : i + batch], max_tokens=max_tokens, temperature=0
        )
        out += [c.text for c in sorted(r.choices, key=lambda c: c.index)]
    return out
