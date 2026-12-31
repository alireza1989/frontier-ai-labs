# Same as solution/client.py: nothing to write in this file.
"""The HTTP client of steps 4 and 6, with nothing but the Python standard library.

vLLM serves an OpenAI-compatible API. These endpoints are used, as vLLM 0.36.0 defines them:

- POST /v1/completions with a prompt of token ids, `ignore_eos` and `stream` (step 4). Token
  ids give exact prompt lengths with no tokenizer on the client
  (vllm/entrypoints/openai/completion/protocol.py).
- POST /v1/chat/completions with messages and `chat_template_kwargs` (step 6;
  vllm/entrypoints/openai/chat_completion/protocol.py). When the last message is the
  assistant's (RULER's answer prefix), `continue_final_message` makes the model continue it.
  Qwen3's chat template renders a final assistant message after the same empty think block
  that its non-thinking generation prompt adds, so thinking stays off.
- POST /tokenize with messages: how many tokens a chat prompt is, counted by the server's own
  tokenizer and chat template (vllm/entrypoints/serve/tokenize/protocol.py). It is on by
  default.
- GET /metrics: Prometheus counters and gauges (vllm/v1/metrics/loggers.py), such as
  vllm:num_requests_running and vllm:num_preemptions.

Streaming: vLLM sends one event per engine step for each request, even when the text is empty
(a token that ends inside a multi-byte character), so every event with a choice is counted as
one token, not only events with text.
"""

from __future__ import annotations

import http.client
import json
import random
import time
from urllib.parse import urlparse

# Prompt token ids for step 4 are drawn from ordinary tokens of both models: Qwen3's special
# tokens start at 151,643, Kimi-Linear's at 163,584. The text they decode to is meaningless,
# which does not matter: every request asks for a fixed number of tokens with ignore_eos.
TOKEN_RANGE = (100, 150_000)


def random_prompt(n: int, salt: str) -> list[int]:
    """n pseudo-random token ids; a different salt gives different ids, so no two prompts
    share a prefix."""
    rng = random.Random(salt)
    return [rng.randrange(*TOKEN_RANGE) for _ in range(n)]


def _connection(base_url: str, timeout: float) -> http.client.HTTPConnection:
    url = urlparse(base_url)
    return http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)


def post_json(base_url: str, path: str, body: dict, timeout: float = 600) -> dict:
    conn = _connection(base_url, timeout)
    try:
        conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"POST {path} returned {resp.status}: {data[:500]!r}")
        return json.loads(data)
    finally:
        conn.close()


def get_text(base_url: str, path: str, timeout: float = 30) -> str:
    conn = _connection(base_url, timeout)
    try:
        conn.request("GET", path)
        return conn.getresponse().read().decode()
    finally:
        conn.close()


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text format to {metric name: value summed over its label sets}. Counters
    appear with a `_total` suffix; `metric()` finds either spelling."""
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


def metric(values: dict[str, float], name: str) -> float | None:
    """A metric by name, with or without the `_total` suffix counters get."""
    for key in (name, name + "_total"):
        if key in values:
            return values[key]
    return None


def stream_completion(
    base_url: str, model: str, prompt: list[int], max_tokens: int, timeout: float = 3600
) -> dict:
    """Send one completion request with a token-id prompt and read its stream.

    Returns the send time, the arrival time of each token event, the token count from the
    server's usage report, and an error message if the request failed. Times are
    time.perf_counter() seconds.
    """
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    out = {"t_send": time.perf_counter(), "times": [], "usage": None, "error": None}
    conn = _connection(base_url, timeout)
    try:
        conn.request(
            "POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        if resp.status != 200:
            out["error"] = f"HTTP {resp.status}: {resp.read()[:300]!r}"
            return out
        while True:
            line = resp.readline()
            if not line:
                break
            now = time.perf_counter()
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if event.get("choices"):
                out["times"].append(now)
            if event.get("usage"):
                out["usage"] = event["usage"]
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as err:
        out["error"] = f"{type(err).__name__}: {err}"
    finally:
        conn.close()
    return out


def _chat_options(body: dict, messages: list[dict], chat_kwargs: dict | None) -> dict:
    """Chat options shared by /v1/chat/completions and /tokenize. If the last message is the
    assistant's, the model continues it (an answer prefix) instead of starting a new turn."""
    if messages and messages[-1]["role"] == "assistant":
        body["add_generation_prompt"] = False
        body["continue_final_message"] = True
    else:
        body["add_generation_prompt"] = True
    if chat_kwargs:
        body["chat_template_kwargs"] = chat_kwargs
    return body


def chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    chat_kwargs: dict | None = None,
    timeout: float = 3600,
) -> dict:
    """One greedy chat completion. Returns the answer text and the usage report."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
    }
    _chat_options(body, messages, chat_kwargs)
    data = post_json(base_url, "/v1/chat/completions", body, timeout)
    return {"text": data["choices"][0]["message"].get("content") or "", "usage": data["usage"]}


def count_chat_tokens(
    base_url: str, model: str, messages: list[dict], chat_kwargs: dict | None = None
) -> int:
    """How many tokens these messages are as a prompt, with the chat template (and the
    generation prompt, or the open assistant turn), counted by the server."""
    body = _chat_options({"model": model, "messages": messages}, messages, chat_kwargs)
    return post_json(base_url, "/tokenize", body)["count"]
