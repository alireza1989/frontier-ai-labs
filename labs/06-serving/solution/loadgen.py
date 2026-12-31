"""The load generator of steps 5 to 8: one client for both engines.

It speaks the OpenAI-compatible HTTP API that vLLM and SGLang both serve, with nothing but the
Python standard library, so the same code and the same requests go to either engine.

Prompts are token ids, not text. A trace from workloads.py describes each prompt as segments
of a given length (a shared system prompt, a session's history, a unique document), and
`TokenBook` turns each segment into the same pseudo-random token ids every time it appears.
So prompt lengths are exact, two prompts share a prefix exactly when the trace says they do,
and no tokenizer is needed. The ids are drawn from ordinary Qwen3 tokens (below 150,000; its
special tokens start at 151,643). The text they decode to is meaningless, which does not matter for
steps 5, 6 and 8: every request asks for a fixed number of output tokens with `ignore_eos`.
Step 7 needs real text, because speculative decoding depends on what is written, so it sends
chat messages instead.

A `salt` changes every token id but no length. Each run uses its own salt, so a run never
finds the previous run's prompts in the prefix cache, whichever engine it is.

Timing, all on the client, as a user would see it:

- TTFT: from sending the request to the first streamed event that carries a token.
- TPOT: from the first to the last token event, divided by the output tokens after the first
  (the count comes from the server's usage report).
- `times`: when each token event arrived. With one token per event (both engines' default
  stream interval is 1) the gaps between them are the gaps between tokens.

The per-request numbers are turned into percentiles and goodput by step 2's own code
(`simulator.Result.summary`), so a measured run and a simulated run are summarised the same way.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import queue
import random
import statistics
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .simulator import Result
from .tier1 import SERVED_NAME
from .workloads import Request

TOKEN_RANGE = (100, 150_000)


class TokenBook:
    """Token ids for named segments: the same name and salt always give the same ids."""

    def __init__(self, salt: str):
        self.salt = salt
        self._cache: dict[tuple[str, int], list[int]] = {}

    def segment(self, name: str, n: int) -> list[int]:
        key = (name, n)
        if key not in self._cache:
            rng = random.Random(f"{self.salt}/{name}")
            self._cache[key] = [rng.randrange(*TOKEN_RANGE) for _ in range(n)]
        return self._cache[key]

    def prompt(self, segments) -> list[int]:
        out: list[int] = []
        for name, n in segments:
            out += self.segment(name, n)
        return out


@dataclass
class Turn:
    """One request to send. `at` is the earliest time to send it, in seconds after the run
    starts. A prompt of token ids goes to /v1/completions; messages go to /v1/chat/completions."""

    id: str
    at: float = 0.0
    prompt: list[int] | None = None
    messages: list[dict] | None = None
    max_tokens: int = 16
    ignore_eos: bool = True


def session_key(request_id: str) -> str:
    """Which session a workloads.py request belongs to: agent requests are named
    s<session>t<turn>, so s3t0, s3t1 and s3t2 form one session; any other request is a
    session of its own."""
    if request_id.startswith("s") and "t" in request_id:
        return request_id.rsplit("t", 1)[0]
    return request_id


def sessions_from_trace(
    requests: list[Request], salt: str, max_len: int
) -> tuple[list[list[Turn]], int]:
    """Group a trace into sessions of turns with token-id prompts, times starting at 0.

    A turn whose prompt and output do not fit in `max_len` tokens ends its session there
    (a session's prompts only grow). Returns the sessions and how many turns were dropped.
    """
    book = TokenBook(salt)
    groups: dict[str, list[Request]] = {}
    for r in requests:
        groups.setdefault(session_key(r.id), []).append(r)
    sessions, dropped = [], 0
    for reqs in groups.values():
        reqs.sort(key=lambda r: r.arrival)
        turns = []
        for i, r in enumerate(reqs):
            if r.prompt_len + r.out_len > max_len:
                dropped += len(reqs) - i
                break
            turns.append(
                Turn(r.id, r.arrival, prompt=book.prompt(r.segments), max_tokens=r.out_len)
            )
        if turns:
            sessions.append(turns)
    start = min(s[0].at for s in sessions)
    for s in sessions:
        for t in s:
            t.at -= start
    sessions.sort(key=lambda s: s[0].at)
    return sessions, dropped


@dataclass
class Record:
    """What the client saw for one request. Times are seconds after the run started."""

    id: str
    sent: float
    times: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    text: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.times)

    @property
    def ttft(self) -> float:
        return self.times[0] - self.sent

    @property
    def tpot(self) -> float:
        n = self.completion_tokens
        return (self.times[-1] - self.times[0]) / (n - 1) if n > 1 else 0.0

    def compact(self) -> dict:
        """The per-request numbers a result file keeps (not every token time)."""
        gaps = [b - a for a, b in zip(self.times, self.times[1:], strict=False)]
        return {
            "id": self.id,
            "sent_s": round(self.sent, 6),
            "ttft_s": round(self.ttft, 6) if self.ok else None,
            "tpot_s": round(self.tpot, 6) if self.ok else None,
            "max_gap_s": round(max(gaps), 6) if gaps else None,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "text_sha1": hashlib.sha1(self.text.encode()).hexdigest()[:12],
            "error": self.error,
        }


def request_body(turn: Turn) -> tuple[str, dict]:
    """The endpoint and JSON body for a turn. Greedy (temperature 0) and streamed, with the
    usage report at the end. Chat requests turn Qwen3's thinking off."""
    body: dict = {
        "model": SERVED_NAME,
        "max_tokens": turn.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if turn.messages is not None:
        body["messages"] = turn.messages
        body["chat_template_kwargs"] = {"enable_thinking": False}
        return "/v1/chat/completions", body
    body["prompt"] = turn.prompt
    body["ignore_eos"] = turn.ignore_eos
    return "/v1/completions", body


def parse_events(events: list[tuple[float, bytes]]) -> tuple[list[float], dict, str]:
    """Token times, the usage report and the text, from (arrival time, `data:` line) pairs.

    An event carries a token when it has a choice with a `text` field (completions; the text
    can be empty while a multi-byte character is incomplete) or a non-empty `delta.content`
    (chat; the first chat event only announces the role). The usage report comes in an
    event with no choices.
    """
    times: list[float] = []
    usage: dict = {}
    text: list[str] = []
    for t, raw in events:
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if "text" in choice and choice["text"] is not None:
                piece = choice["text"]
            else:
                piece = (choice.get("delta") or {}).get("content") or None
            if piece is None:
                continue
            times.append(t)
            text.append(piece)
    return times, usage, "".join(text)


def send(base_url: str, turn: Turn, t0: float, timeout: float = 3600) -> Record:
    """Send one turn and read its stream. Lines are only timestamped while streaming; the
    JSON is parsed after the stream ends, so parsing costs no time inside the measurement."""
    path, body = request_body(turn)
    url = urlparse(base_url)
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    payload = json.dumps(body)
    sent = time.perf_counter() - t0
    try:
        conn.request("POST", path, payload, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return Record(turn.id, sent, error=f"HTTP {resp.status}: {resp.read()[:300]!r}")
        events = []
        for raw in resp:
            if raw.startswith(b"data:"):
                events.append((time.perf_counter() - t0, raw))
    except (OSError, http.client.HTTPException) as e:
        return Record(turn.id, sent, error=f"{type(e).__name__}: {e}")
    finally:
        conn.close()
    times, usage, text = parse_events(events)
    details = usage.get("prompt_tokens_details") or {}
    rec = Record(
        turn.id,
        sent,
        times,
        prompt_tokens=usage.get("prompt_tokens", 0),
        cached_tokens=details.get("cached_tokens") or 0,
        completion_tokens=usage.get("completion_tokens", len(times)),
        text=text,
    )
    if not times:
        rec.error = "the stream held no tokens"
    return rec


def replay(base_url: str, sessions: list[list[Turn]]) -> tuple[list[Record], float]:
    """Replay sessions with their timing. A session's turn goes out at its planned time or
    when the session's previous turn has finished, whichever is later: an agent cannot send
    its next turn before it has read the reply. Sessions of one turn (the unique-prompt
    trace) are plain open-loop arrivals. Returns the records and the makespan, from the first
    request sent to the last token received."""
    records: list[Record] = []
    lock = threading.Lock()
    t0 = time.perf_counter() + 1.0  # every thread is waiting before the first send

    def run_session(turns: list[Turn]) -> None:
        free_at = 0.0
        for turn in turns:
            wait = max(turn.at, free_at) - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)
            rec = send(base_url, turn, t0)
            with lock:
                records.append(rec)
            free_at = time.perf_counter() - t0

    threads = [threading.Thread(target=run_session, args=(s,), daemon=True) for s in sessions]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return records, makespan(records)


def run_closed(base_url: str, turns: list[Turn], concurrency: int) -> tuple[list[Record], float]:
    """Keep `concurrency` requests in flight until `turns` run out (closed loop). With
    concurrency equal to len(turns), every request is sent at the same moment."""
    work: queue.Queue[Turn] = queue.Queue()
    for t in turns:
        work.put(t)
    records: list[Record] = []
    lock = threading.Lock()
    start = threading.Barrier(concurrency)
    t0 = time.perf_counter()

    def worker() -> None:
        start.wait()
        while True:
            try:
                turn = work.get_nowait()
            except queue.Empty:
                return
            rec = send(base_url, turn, t0)
            with lock:
                records.append(rec)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return records, makespan(records)


def makespan(records: list[Record]) -> float:
    ends = [r.times[-1] for r in records if r.ok]
    return max(ends) - min(r.sent for r in records) if ends else 0.0


def summarize(
    records: list[Record], span: float, ttft_slo: float = 1.0, tpot_slo: float = 0.05
) -> dict:
    """Percentiles, goodput and prefix-cache share, computed by step 2's simulator code.
    A request that failed counts against the share that met the targets."""
    good = [r for r in records if r.ok]
    if not good:
        return {"requests": len(records), "errors": len(records), "slo_met_share": 0.0}
    rows = [
        {
            "ttft": r.ttft,
            "tpot": r.tpot,
            "times": r.times,
            "cached_tokens": r.cached_tokens,
            "prompt_len": r.prompt_tokens,
            "out_len": r.completion_tokens,
        }
        for r in good
    ]
    out = Result(config=None, requests=rows, makespan=span).summary(ttft_slo, tpot_slo)
    out.pop("preemptions")  # the simulator's own count; servers report theirs separately
    out["slo_met_share"] *= len(good) / len(records)
    out["requests"] = len(records)
    out["errors"] = len(records) - len(good)
    return out


def steady_step_time(records: list[Record]) -> dict:
    """The decode step time of a batch that runs together, from the client's token times.

    Every request of the batch was sent at once, so for a while all of them are decoding:
    from the moment the last one received its first token to the moment the first one
    received its last. In that window the engine runs one decode step per token with the
    whole batch in it. Each request's step time is the time between its first and last token
    inside the window divided by the gaps between them; the batch's step time is the median.
    """
    # BEGIN SOLUTION
    good = [r for r in records if r.ok and len(r.times) > 1]
    if not good:
        raise ValueError("no request produced two tokens")
    start = max(r.times[0] for r in good)
    end = min(r.times[-1] for r in good)
    per_request = []
    for r in good:
        inside = [t for t in r.times if start <= t <= end]
        if len(inside) >= 2:
            per_request.append((inside[-1] - inside[0]) / (len(inside) - 1))
    if not per_request:
        raise ValueError("the requests never decoded together; use more output tokens")
    return {
        "step_s": statistics.median(per_request),
        "window_s": end - start,
        "requests_in_window": len(per_request),
    }
    # END SOLUTION


def metric_deltas(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """How much each counter of the engine grew during a run (counters and histogram sums
    and counts only; gauges are skipped)."""
    keep = ("_total", "_sum", "_count")
    return {
        k: after[k] - before.get(k, 0.0)
        for k in sorted(after)
        if k.endswith(keep) and after[k] != before.get(k, 0.0)
    }
