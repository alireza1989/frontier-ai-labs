# Same as solution/simulator.py: nothing to write in this file.
"""A toy serving engine: paged KV blocks, three batching policies, step times from a roofline.

The simulator moves a clock forward one engine step at a time. In each step the policy
picks which sequences decode a token and which prefill a piece of a prompt, the roofline
(roofline.py) says how long that step takes, and every sequence that produced a token gets
that time stamped on it. No real model runs; the only thing the simulator knows about the
hardware is `step_time`.

The three policies:

static      Take up to `max_seqs` waiting requests, prefill them together, decode them in
            lockstep and release nothing until the slowest one is done. Requests that finish
            early keep their slot and are computed as padding, as in a plain batched
            `generate()`. New requests wait for the whole batch.
continuous  Continuous batching in the style of vLLM's first scheduler and of nano-vllm
            (https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py):
            a finished sequence frees its slot at once and a waiting request takes it.
            A step is either a prefill step (whole prompts, up to `token_budget` tokens,
            more if one prompt alone is longer) or a decode step. Waiting requests go first,
            so decoding stops while a prompt is processed.
chunked     Continuous batching with chunked prefill, as in vLLM's current scheduler.
            Each step has a budget of `token_budget` tokens: every running sequence decodes
            one token, and prompts fill the rest in chunks. Decoding never stops, and a long
            prompt takes several steps.

When the pool runs out of blocks while sequences decode, the newest running sequence is
preempted: its blocks are freed and it starts over from the waiting list, recomputing its
prompt and the tokens it had produced (with prefix caching on, mostly from cache).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .kvblocks import BlockManager, block_keys
from .roofline import Hardware, ModelSpec, StepWork, kv_capacity_tokens, step_time
from .workloads import Request

POLICIES = ("static", "continuous", "chunked")


@dataclass
class SimConfig:
    policy: str = "continuous"
    max_seqs: int = 256  # most sequences in flight at once
    token_budget: int = 2048  # tokens per step (chunked), or per prefill step (continuous)
    block_size: int = 16
    prefix_caching: bool = False
    num_blocks: int | None = None  # None: as many as fit next to the weights


class Seq:
    """One request in flight."""

    def __init__(self, req: Request):
        self.req = req
        self.target = req.prompt_len  # tokens whose KV must be computed before the next token
        self.computed = 0  # tokens whose KV is in the cache (cache hits included)
        self.generated = 0
        self.table: list[int] = []
        self.times: list[float] = []  # when each token came out
        self.keys: list[int] | None = None
        self.first_hit_tokens: int | None = None
        self.preemptions = 0
        self.done = False  # static batching: finished but still holding its slot


@dataclass
class Result:
    config: SimConfig
    requests: list[dict] = field(default_factory=list)
    makespan: float = 0.0
    steps: int = 0
    preemptions: int = 0

    def column(self, name: str) -> np.ndarray:
        return np.array([r[name] for r in self.requests], dtype=float)

    def itl(self) -> np.ndarray:
        """Gaps between consecutive tokens of the same request, all requests pooled."""
        return np.concatenate([np.diff(r["times"]) for r in self.requests if len(r["times"]) > 1])

    def summary(self, ttft_slo: float = 1.0, tpot_slo: float = 0.05) -> dict:
        """Percentiles and goodput. Goodput is requests per second that meet both SLOs."""
        ttft, tpot, itl = self.column("ttft"), self.column("tpot"), self.itl()
        ok = (ttft <= ttft_slo) & (tpot <= tpot_slo)
        hit = self.column("cached_tokens").sum()
        out = {
            "requests": len(self.requests),
            "makespan_s": self.makespan,
            "output_tokens_per_s": float(self.column("out_len").sum() / self.makespan),
            "goodput_req_per_s": float(ok.sum() / self.makespan),
            "slo_met_share": float(ok.mean()),
            "preemptions": self.preemptions,
            "prefix_hit_share": float(hit / self.column("prompt_len").sum()),
        }
        for name, x in (("ttft", ttft), ("tpot", tpot), ("itl", itl)):
            for q in (50, 90, 99):
                out[f"{name}_p{q}_s"] = float(np.percentile(x, q))
        out["itl_p999_s"] = float(np.percentile(itl, 99.9))
        out["itl_max_s"] = float(itl.max())
        return out


class Simulator:
    def __init__(self, model: ModelSpec, hw: Hardware, cfg: SimConfig, requests: list[Request]):
        if cfg.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}, not {cfg.policy!r}")
        if cfg.policy == "static" and cfg.prefix_caching:
            raise ValueError("static batching has no prefix cache")
        self.model, self.hw, self.cfg = model, hw, cfg
        self.requests = sorted(requests, key=lambda r: r.arrival)
        blocks = cfg.num_blocks or kv_capacity_tokens(model, hw) // cfg.block_size
        self.mgr = BlockManager(blocks, cfg.block_size, cfg.prefix_caching)
        self.waiting: deque[Seq] = deque()
        self.prefilling: list[Seq] = []  # admitted, prompt not finished (chunked)
        self.running: list[Seq] = []  # decoding
        self.batch: list[Seq] | None = None  # static batching's current batch
        self.out = Result(cfg)

    # ---- block bookkeeping -------------------------------------------------------------

    def _keys(self, seq: Seq) -> list[int]:
        if seq.keys is None:
            req = seq.req
            segments = (*req.segments, (f"out:{req.id}", req.out_len))
            seq.keys = block_keys(segments, self.cfg.block_size, req.prompt_len + req.out_len)
        return seq.keys

    def _reusable(self, seq: Seq) -> list[int]:
        """Keys of blocks this sequence may take from the cache: only blocks before the last
        token, so at least one token is always computed (its output is the next token)."""
        if not self.cfg.prefix_caching:
            return []
        return self._keys(seq)[: (seq.target - 1) // self.cfg.block_size]

    def _peek_hits(self, seq: Seq) -> int:
        """Tokens a prefix-cache hit would save, without taking any block."""
        return self.mgr.match(self._reusable(seq)) * self.cfg.block_size

    def _admit(self, seq: Seq, reserve_extra: int = 0) -> bool:
        """Give `seq` a block table for its prompt, and for `reserve_extra` more tokens."""
        got = self.mgr.allocate(seq.target + reserve_extra, self._reusable(seq))
        if got is None:
            return False
        seq.table, hits = got
        seq.computed = hits * self.cfg.block_size
        if seq.first_hit_tokens is None:
            seq.first_hit_tokens = seq.computed
        return True

    def _preempt(self, seq: Seq) -> None:
        self.running.remove(seq)
        self.mgr.release(seq.table)
        seq.table = []
        seq.computed = 0
        seq.target = seq.req.prompt_len + seq.generated
        seq.preemptions += 1
        self.out.preemptions += 1
        self.waiting.appendleft(seq)

    def _plan_decode(self, limit: int) -> list[Seq]:
        """Up to `limit` running sequences that decode this step, each with room for its
        new token. If the pool is full, the newest running sequence is preempted."""
        plan: list[Seq] = []
        for seq in list(self.running):
            if seq not in self.running:
                continue  # preempted as a victim a moment ago
            if len(plan) == limit:
                break
            if seq.computed + 1 > len(seq.table) * self.cfg.block_size:
                while not self.mgr.num_available:
                    victim = self.running[-1]
                    self._preempt(victim)
                    if victim is seq:
                        break
                if seq not in self.running:
                    continue
                seq.table.append(self.mgr.append_block())
            plan.append(seq)
        return plan

    # ---- the three policies: each returns the step's work ------------------------------

    def _plan_continuous(self):
        prefill: list[tuple[Seq, int]] = []
        tokens = 0
        while self.waiting and len(self.running) + len(prefill) < self.cfg.max_seqs:
            seq = self.waiting[0]
            n = seq.target - self._peek_hits(seq)
            if prefill and tokens + n > self.cfg.token_budget:
                break
            if not self._admit(seq):
                break
            self.waiting.popleft()
            n = seq.target - seq.computed
            prefill.append((seq, n))
            tokens += n
        if prefill:
            return prefill, []
        return [], self._plan_decode(self.cfg.max_seqs)

    def _plan_chunked(self):
        budget = self.cfg.token_budget
        decode = self._plan_decode(budget)
        budget -= len(decode)
        prefill: list[tuple[Seq, int]] = []
        for seq in self.prefilling:
            n = min(budget, seq.target - seq.computed)
            if n > 0:
                prefill.append((seq, n))
                budget -= n
        while (
            self.waiting
            and budget > 0
            and len(self.running) + len(self.prefilling) < self.cfg.max_seqs
        ):
            seq = self.waiting[0]
            if not self._admit(seq):
                break
            self.waiting.popleft()
            self.prefilling.append(seq)
            n = min(budget, seq.target - seq.computed)
            prefill.append((seq, n))
            budget -= n
        return prefill, decode

    def _plan_static(self):
        if self.batch is None:
            batch: list[Seq] = []
            while self.waiting and len(batch) < self.cfg.max_seqs:
                seq = self.waiting[0]
                if not self._admit(seq, reserve_extra=seq.req.out_len):  # room for its whole life
                    break
                self.waiting.popleft()
                batch.append(seq)
            self.batch = batch
            return [(seq, seq.target) for seq in batch], []
        return [], list(self.batch)

    # ---- one step ----------------------------------------------------------------------

    def _work(self, prefill, decode) -> StepWork:
        work = StepWork()
        for seq, n in prefill:
            work.prefill.append((n, seq.computed, seq.computed + n == seq.target))
        for seq in decode:
            work.decode.append(seq.computed + (0 if seq.done else 1))
        return work

    def _emit(self, seq: Seq, now: float) -> None:
        seq.generated += 1
        seq.times.append(now)
        if seq.generated == seq.req.out_len:
            self._finish(seq, now)

    def _finish(self, seq: Seq, now: float) -> None:
        req = seq.req
        times = seq.times
        self.out.requests.append(
            {
                "id": req.id,
                "arrival": req.arrival,
                "prompt_len": req.prompt_len,
                "out_len": req.out_len,
                "ttft": times[0] - req.arrival,
                "tpot": (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0,
                "e2e": times[-1] - req.arrival,
                "cached_tokens": seq.first_hit_tokens or 0,
                "preemptions": seq.preemptions,
                "times": times,
            }
        )
        if self.cfg.policy == "static":
            seq.done = True  # keeps its slot until the batch ends
            return
        self.running.remove(seq)
        self._release(seq)

    def _release(self, seq: Seq) -> None:
        if self.cfg.prefix_caching:
            self.mgr.register(seq.table, self._keys(seq), seq.computed // self.cfg.block_size)
        self.mgr.release(seq.table)
        seq.table = []

    def _apply(self, prefill, decode, now: float) -> None:
        for seq, n in prefill:
            seq.computed += n
            if self.cfg.prefix_caching:
                keys = self._keys(seq)
                self.mgr.register(seq.table, keys, seq.computed // self.cfg.block_size)
            if seq.computed == seq.target:
                if seq in self.prefilling:
                    self.prefilling.remove(seq)
                if self.cfg.policy != "static":
                    self.running.append(seq)
                self._emit(seq, now)
        for seq in decode:
            if seq.done:
                continue
            seq.computed += 1
            self._emit(seq, now)
        if self.batch is not None and all(s.done for s in self.batch):
            for seq in self.batch:
                self._release(seq)
            self.batch = None

    def run(self) -> Result:
        pending = deque(self.requests)
        plan = {
            "static": self._plan_static,
            "continuous": self._plan_continuous,
            "chunked": self._plan_chunked,
        }[self.cfg.policy]
        now = 0.0
        while pending or self.waiting or self.prefilling or self.running or self.batch:
            while pending and pending[0].arrival <= now:
                self.waiting.append(Seq(pending.popleft()))
            busy = self.waiting or self.prefilling or self.running or self.batch
            if not busy:
                now = pending[0].arrival
                continue
            prefill, decode = plan()
            work = self._work(prefill, decode)
            if work.tokens == 0:
                if pending and not (self.prefilling or self.running or self.batch):
                    raise RuntimeError("a request does not fit in the KV cache pool")
                raise RuntimeError("the scheduler made no progress")
            now += step_time(self.model, self.hw, work)
            self.out.steps += 1
            self._apply(prefill, decode, now)
            if self.out.steps % 997 == 0:
                self.mgr.check()
        self.out.makespan = now - self.requests[0].arrival
        return self.out


def simulate(model, hw, cfg: SimConfig, requests: list[Request]) -> Result:
    return Simulator(model, hw, cfg, requests).run()
