# Same as solution/serving.py: nothing to write in this file.
"""Start `mlx_lm server`, send streaming chat requests and time them.

TTFT here is the client's: from sending the request to the first chunk that carries text.
TPOT is the time between the first and last text chunks divided by the number of tokens
after the first (the server reports the count in the usage chunk). Everything goes over
HTTP on localhost, so the numbers include the server's own HTTP and scheduling work, the
way a real client would see it.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import subprocess
import sys
import time
from dataclasses import dataclass

MODEL_REPO = "mlx-community/Qwen3-1.7B-4bit"
MODEL_REVISION = "3b1b1768f8f8cf8351c712464f906e86c2b8269e"


def model_path() -> str:
    """The pinned model's folder in the Hugging Face cache, downloading it (about 1 GB) first."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_REPO, revision=MODEL_REVISION)


@dataclass
class Timing:
    ttft: float
    tpot: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    text: str


def chat(port: int, messages: list[dict], max_tokens: int = 48) -> Timing:
    """One streaming chat request at temperature 0. Returns what the client saw."""
    body = json.dumps(
        {
            "model": "default_model",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    )
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"server answered {resp.status}: {resp.read()[:200]!r}")
    return parse_stream(resp, t0)


def parse_stream(lines, t0: float) -> Timing:
    """Read server-sent events from `lines` (anything that yields bytes lines)."""
    first = last = None
    text, usage = [], {}
    for raw in lines:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                now = time.perf_counter()
                first = first if first is not None else now
                last = now
                text.append(piece)
    if first is None:
        raise RuntimeError("the stream held no text")
    n = usage.get("completion_tokens", len(text))
    details = usage.get("prompt_tokens_details") or {}
    return Timing(
        ttft=first - t0,
        tpot=(last - first) / (n - 1) if n > 1 else 0.0,
        prompt_tokens=usage.get("prompt_tokens", 0),
        cached_tokens=details.get("cached_tokens", 0),
        completion_tokens=n,
        text="".join(text),
    )


@contextlib.contextmanager
def server(port: int, cache_size: int, model: str | None = None):
    """Run `mlx_lm server` on `port` with room for `cache_size` prompt caches (0 turns the
    prompt cache off: the server then keeps nothing between requests). Thinking is off in the
    chat template, so replies are plain text."""
    cmd = [
        sys.executable, "-m", "mlx_lm", "server",
        "--model", model or model_path(),
        "--port", str(port),
        "--prompt-cache-size", str(cache_size),
        "--chat-template-args", '{"enable_thinking": false}',
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_up(port, proc)
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def wait_until_up(port: int, proc, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("the server exited while starting")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/v1/models")
            conn.getresponse().read()
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("the server did not come up")
