# Same as solution/workloads.py: nothing to write in this file.
"""Request traces for the simulator: unique prompts, equal lengths, and agent sessions.

A request is a prompt (a list of segments, see kvblocks.Segments), a number of tokens to
generate, and an arrival time. The brief asks for traces recorded from my own Harbor runs.
I have none yet (lab 11 is not written), so `agent_trace` makes a synthetic one with the
shape of agent traffic: a long system prompt shared by every session, and a history that
grows with each turn. Its lengths are my guesses, not measurements, and its numbers say
nothing about how any real agent behaves.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .kvblocks import Segments


@dataclass(frozen=True)
class Request:
    id: str
    arrival: float
    segments: Segments
    out_len: int

    @property
    def prompt_len(self) -> int:
        return sum(n for _, n in self.segments)


def _lognormal(rng: random.Random, median: float, sigma: float, lo: int, hi: int) -> int:
    return int(min(hi, max(lo, round(rng.lognormvariate(math.log(median), sigma)))))


def equal_trace(n: int, prompt_len: int, out_len: int, arrival: float = 0.0) -> list[Request]:
    """`n` requests of one shape, all arriving together: the check of step 1."""
    return [Request(f"r{i}", arrival, ((f"u{i}", prompt_len),), out_len) for i in range(n)]


def synthetic_trace(
    n: int,
    rate: float,
    seed: int = 0,
    prompt_median: int = 500,
    prompt_sigma: float = 0.9,
    long_share: float = 0.05,
    long_range: tuple[int, int] = (8000, 16000),
    out_median: int = 150,
    out_sigma: float = 0.8,
    max_prompt: int = 8000,
    max_out: int = 1000,
) -> list[Request]:
    """`n` requests with unique prompts that arrive as a Poisson process at `rate` per second.

    Lengths are log-normal, like most measured chat traffic: many short prompts and a tail
    of long ones. A `long_share` of the requests are long documents with 8,000 to 16,000
    tokens. These are what chunked prefill is for.
    """
    rng = random.Random(seed)
    t, trace = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        if rng.random() < long_share:
            plen = rng.randint(*long_range)
        else:
            plen = _lognormal(rng, prompt_median, prompt_sigma, 16, max_prompt)
        out = _lognormal(rng, out_median, out_sigma, 8, max_out)
        trace.append(Request(f"r{i}", t, ((f"u{i}", plen),), out))
    return trace


def agent_trace(
    n_sessions: int,
    session_rate: float,
    seed: int = 0,
    system_len: int = 3000,
    task_median: int = 300,
    turns: tuple[int, int] = (4, 12),
    out_median: int = 120,
    tool_median: int = 400,
    gap_median: float = 6.0,
) -> list[Request]:
    """Sessions of an agent loop. Every session starts with the same `system_len`-token
    system prompt and tool list, then a task of its own. Each turn the model writes a short
    action, a tool answers, and the next prompt is the whole history plus the tool's answer.
    So a turn's prompt starts with the previous turn's prompt and output, which is exactly what
    a prefix cache can reuse. Turns come `gap_median` seconds apart (log-normal), whether or
    not the last one has finished, which is a simplification: a real agent waits for its tool.
    """
    rng = random.Random(seed)
    start, requests = 0.0, []
    for s in range(n_sessions):
        start += rng.expovariate(session_rate)
        history: list[tuple[str, int]] = [("sys", system_len), (f"task{s}", _ln(rng, task_median))]
        t = start
        for k in range(rng.randint(*turns)):
            out = _lognormal(rng, out_median, 0.6, 8, 600)
            rid = f"s{s}t{k}"
            requests.append(Request(rid, t, tuple(history), out))
            history += [(f"out:{rid}", out), (f"tool{rid}", _ln(rng, tool_median))]
            t += rng.lognormvariate(math.log(gap_median), 0.5)
    requests.sort(key=lambda r: r.arrival)
    return requests


def _ln(rng: random.Random, median: int) -> int:
    return _lognormal(rng, median, 0.7, 20, 4000)
