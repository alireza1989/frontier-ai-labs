"""Step 4's two measurements on a running server: one request alone, and the cache full.

1. One request alone. The prompt fills the context up to the last 256 tokens, the server writes
   those 256 with ignore_eos, and the client times each streamed token. Decode speed is
   255 tokens over the time from the first token to the last.

2. The cache full. vLLM's startup log says how many requests of exactly L tokens its KV cache
   holds at once (its "maximum concurrency", C). The client sends floor(C) such requests
   together, each with a prompt of L - 1 - 2,048 tokens and 2,048 tokens to write, so each one
   ends at L - 1 tokens. While they run, a second thread reads /metrics twice a second: how many
   requests are running and waiting, how full the cache is, and how many requests vLLM has
   preempted (pushed out to make room). If the startup number is right, all floor(C) requests
   run at once and none is preempted.

   Decode speed with the cache full is measured in the window after the last request got its
   first token and before the first request finished. In that window every request is decoding
   and none is in prefill, so the rate is pure decode at floor(C) requests. If the batch's
   prefill takes longer than one request's 2,048 tokens of decode, the window is empty: the
   first request finishes before the last one starts. Then there is no pure-decode number, and
   the output rate over the whole run (which includes prefill time) is the only one.
"""

from __future__ import annotations

import statistics
import threading
import time

from .client import get_text, metric, parse_metrics, random_prompt, stream_completion

SINGLE_OUT = 256
LOAD_OUT = 2048
MIN_WINDOW_S = 3.0
SAMPLE_EVERY_S = 0.5


def run_single(base_url: str, model: str, max_len: int, out: int = SINGLE_OUT) -> dict:
    """One request alone at a context of about max_len tokens."""
    prompt_len = max_len - 1 - out
    r = stream_completion(base_url, model, random_prompt(prompt_len, f"single-{max_len}"), out)
    if r["error"]:
        return {"prompt_tokens": prompt_len, "error": r["error"]}
    times = r["times"]
    n = len(times)
    return {
        "prompt_tokens": prompt_len,
        "output_tokens": (r["usage"] or {}).get("completion_tokens", n),
        "ttft_s": times[0] - r["t_send"] if times else None,
        "decode_tok_s": (n - 1) / (times[-1] - times[0]) if n > 1 else None,
        "error": None,
    }


def sample_metrics(base_url: str) -> dict:
    values = parse_metrics(get_text(base_url, "/metrics"))
    return {
        "t": time.perf_counter(),
        "running": metric(values, "vllm:num_requests_running"),
        "waiting": metric(values, "vllm:num_requests_waiting"),
        "kv_usage": metric(values, "vllm:kv_cache_usage_perc"),
        "preemptions": metric(values, "vllm:num_preemptions"),
        "generation_tokens": metric(values, "vllm:generation_tokens"),
    }


def run_load(base_url: str, model: str, n: int, prompt_len: int, out: int = LOAD_OUT) -> dict:
    """Send n requests at once and record each one's token times and the server's metrics."""
    results: list[dict | None] = [None] * n
    samples: list[dict] = []
    stop = threading.Event()

    def poll() -> None:
        while not stop.is_set():
            try:
                samples.append(sample_metrics(base_url))
            except (OSError, ValueError):
                pass
            stop.wait(SAMPLE_EVERY_S)

    def one(i: int) -> None:
        prompt = random_prompt(prompt_len, f"load-{prompt_len}-{i}")
        results[i] = stream_completion(base_url, model, prompt, out)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    workers = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n)]
    t0 = time.perf_counter()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    poller.join()
    return {"t0": t0, "requests": [r for r in results if r is not None], "samples": samples}


def analyze_load(load: dict, n: int, out: int = LOAD_OUT) -> dict:
    """Turn a run_load record into the numbers step 4 reports.

    - `peak_running`, `max_waiting`: the most requests the server had running, and waiting,
      at any sample.
    - `preemptions`: how many times vLLM preempted a request during the run (the counter's
      last sample minus its first).
    - `window_s`, `decode_tok_s_full`: the pure-decode window (after the last first token,
      before the first finish; see the module docstring) and the tokens per second all
      requests together produced in it, counting each request's token events inside the
      window. None for both if the window is shorter than MIN_WINDOW_S.
    - `output_tok_s_overall`: every output token over the time from sending to the last
      finish, prefill included.
    - `tpot_median_s`: the median over requests of (last token - first token) / (tokens - 1).
    - `all_ran_at_once`: True if every one of the n requests was running at the same moment
      and none was preempted, the measured side of the startup log's number.

    Requests that failed (an `error`) are counted in `errors` and left out of the rest.
    """
    # BEGIN SOLUTION
    ok = [r for r in load["requests"] if not r["error"] and len(r["times"]) > 1]
    samples = load["samples"]
    running = [s["running"] for s in samples if s["running"] is not None]
    waiting = [s["waiting"] for s in samples if s["waiting"] is not None]
    pre = [s["preemptions"] for s in samples if s["preemptions"] is not None]
    peak = int(max(running)) if running else None
    preemptions = int(pre[-1] - pre[0]) if len(pre) > 1 else None

    window_s = rate = None
    if ok:
        start = max(r["times"][0] for r in ok)
        end = min(r["times"][-1] for r in ok)
        if end - start >= MIN_WINDOW_S:
            tokens = sum(1 for r in ok for t in r["times"] if start <= t <= end)
            window_s, rate = end - start, tokens / (end - start)

    total_tokens = sum((r["usage"] or {}).get("completion_tokens", len(r["times"])) for r in ok)
    last = max((r["times"][-1] for r in ok), default=None)
    overall = total_tokens / (last - load["t0"]) if ok and last > load["t0"] else None
    tpots = [(r["times"][-1] - r["times"][0]) / (len(r["times"]) - 1) for r in ok]
    return {
        "requests": n,
        "output_tokens_each": out,
        "errors": len(load["requests"]) - len(ok),
        "peak_running": peak,
        "max_waiting": int(max(waiting)) if waiting else None,
        "preemptions": preemptions,
        "window_s": window_s,
        "decode_tok_s_full": rate,
        "output_tok_s_overall": overall,
        "tpot_median_s": statistics.median(tpots) if tpots else None,
        "all_ran_at_once": bool(peak is not None and peak >= n and preemptions == 0),
    }
    # END SOLUTION


def compact_samples(load: dict, keep: int = 240) -> list[dict]:
    """At most `keep` metric samples, evenly spaced, with times relative to the start, for the
    result file."""
    samples = load["samples"]
    step = max(1, len(samples) // keep)
    out = []
    for s in samples[::step]:
        out.append(
            {
                "t_s": round(s["t"] - load["t0"], 2),
                "running": s["running"],
                "waiting": s["waiting"],
                "kv_usage": s["kv_usage"],
                "preemptions": s["preemptions"],
            }
        )
    return out
