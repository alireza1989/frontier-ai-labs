# Same as solution/rollout.py: nothing to write in this file.
"""Episodes as token ids: what the model saw, what it wrote, and what it was paid.

An episode is kept as one list of token ids: the prompt, then each reply exactly as the sampler
wrote it, then each tool result. `mask` marks the tokens the model wrote (the only ones trained
on) and `sampler_logprobs` holds the sampler's log-probability of each of them. Keeping the
sampler's own tokens, instead of re-rendering the conversation as text, means the trainer scores
exactly the tokens vLLM sampled, which the mismatch measurement of step 9 needs. (Qwen3's chat
template drops the empty thinking block from earlier turns when it re-renders a conversation, so
re-rendered text would not be what the model saw.)

The reward is `reward.reward`, the function the verifiers environment and the Harbor verifier
use, applied by `score` to the final reply. Training (loop.py) and evaluation (step 11) both
call `score`, so the reward is computed the same way in both.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import session
from . import tasks as T
from .reward import reward as sql_reward
from .reward import run_query

IM_END = "<|im_end|>"
ENDOFTEXT = "<|endoftext|>"
# Qwen3's chat template writes a tool result as a user turn, then the reply prompt; with thinking
# off, the reply prompt holds an empty thinking block. The text before it closes the reply that
# made the tool call (which ends with <|im_end|>). `check_tool_delta` tests this against the
# tokenizer's own template.
TOOL_DELTA = (
    "\n<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


@dataclass
class Episode:
    task_id: str
    level: str
    group: int  # episodes of one prompt share a group: GRPO compares them with each other
    tokens: list[int]
    prompt_len: int
    mask: list[int] = field(default_factory=list)
    sampler_logprobs: list[float] = field(default_factory=list)
    reply: str = ""  # the final reply, which the reward scores
    turns: int = 0
    finish: str = ""  # "answer", "length" (cut at max tokens) or "turns" (no answer in time)
    reward: float = 0.0
    tool_calls: int = 0
    tool_seconds: float = 0.0

    def __post_init__(self):
        if not self.mask:
            self.mask = [0] * len(self.tokens)
            self.sampler_logprobs = [0.0] * len(self.tokens)

    def add(self, ids: list[int], logprobs: list[float] | None) -> None:
        """Append tokens: the model's own if `logprobs` is given, else context (a tool result)."""
        self.tokens += ids
        self.mask += [1 if logprobs is not None else 0] * len(ids)
        self.sampler_logprobs += logprobs if logprobs is not None else [0.0] * len(ids)

    def completion_tokens(self) -> int:
        return sum(self.mask)


@dataclass
class Sample:
    """One reply from a generator: its token ids, their log-probabilities, why it stopped."""

    ids: list[int]
    logprobs: list[float]
    finish: str  # "stop" or "length"


def user_message(task: dict, multi_turn: bool) -> str:
    return T.prompt(task) + (session.MULTI_TURN_NOTE if multi_turn else "")


def prompt_ids(tok, task: dict, multi_turn: bool) -> list[int]:
    """The prompt as token ids, from the tokenizer's chat template, with thinking off and, for
    multi-turn episodes, the run_sql tool."""
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_message(task, multi_turn)}],
        tools=[session.RUN_SQL_TOOL] if multi_turn else None,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    return tok(text, add_special_tokens=False)["input_ids"]


def parse_tool_call(text: str) -> str | None:
    """The query of the first run_sql call in a reply (Qwen3 writes calls as JSON inside
    <tool_call> tags), or None if the reply calls no tool. A call it cannot read returns ""."""
    found = re.search(r"<tool_call>(.*?)</tool_call>", text, flags=re.S)
    if not found:
        return None
    try:
        call = json.loads(found.group(1).strip())
        args = call.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        if call.get("name") != "run_sql":
            return ""
        return str(args.get("query", ""))
    except (json.JSONDecodeError, AttributeError):
        return ""


def clean_reply(text: str) -> str:
    """A reply as the reward sees it: no thinking block, no end-of-turn tokens."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.replace(IM_END, "").replace(ENDOFTEXT, "").strip()


def tool_delta_ids(tok, result: str) -> list[int]:
    return tok(TOOL_DELTA.format(result=result), add_special_tokens=False)["input_ids"]


def check_tool_delta(tok) -> None:
    """Raise if TOOL_DELTA is not what the tokenizer's chat template writes after a tool call.

    The template is rendered for a conversation with one tool call and its result; the text must
    end with the call's closing tags followed by TOOL_DELTA."""
    messages = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "run_sql", "arguments": {"query": "SELECT 1"}},
                }
            ],
        },
        {"role": "tool", "content": "[[1]]"},
    ]
    text = tok.apply_chat_template(
        messages,
        tools=[session.RUN_SQL_TOOL],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    want = "</tool_call>" + IM_END + TOOL_DELTA.format(result="[[1]]")
    if not text.endswith(want):
        raise RuntimeError(
            f"the chat template writes tool results differently from TOOL_DELTA:\n{text[-300:]!r}"
        )


def stop_ids(tok) -> list[int]:
    return [tok.convert_tokens_to_ids(t) for t in (IM_END, ENDOFTEXT)]


def rollout(
    generator,
    tok,
    jobs: list[tuple[dict, int]],
    dbs: list[Path],
    max_turns: int,
    max_tokens: int,
    max_model_len: int,
    temperature: float = 1.0,
) -> list[Episode]:
    """Play one episode per (task, group) job, all turns batched together.

    Each turn, every unfinished episode gets one reply from `generator.generate`. A reply with a
    run_sql call (allowed while turns remain) gets the tool's result appended, as context, and
    the episode goes on; any other reply is the final answer. With max_turns = 1 there is no tool
    and the first reply is the answer. An episode that is still calling the tool after max_turns
    replies has no answer and scores 0, as in step 3."""
    multi = max_turns > 1
    eps = []
    for task, group in jobs:
        ids = prompt_ids(tok, task, multi)
        eps.append(Episode(task["id"], task["level"], group, list(ids), len(ids)))
    stops = stop_ids(tok)
    active = list(range(len(eps)))
    for turn in range(max_turns):
        for i in list(active):
            if len(eps[i].tokens) >= max_model_len:  # no room left: the episode has no answer
                eps[i].finish = "length"
                active.remove(i)
        if not active:
            break
        budgets = [min(max_tokens, max_model_len - len(eps[i].tokens)) for i in active]
        samples = generator.generate([eps[i].tokens for i in active], budgets, stops, temperature)
        still = []
        for i, s in zip(active, samples, strict=True):
            ep = eps[i]
            ep.add(s.ids, s.logprobs)
            ep.turns += 1
            text = tok.decode(s.ids, skip_special_tokens=False)
            query = parse_tool_call(text) if multi else None
            if query is None or s.finish == "length":
                ep.reply = clean_reply(text)
                ep.finish = "answer" if s.finish == "stop" else "length"
            elif turn + 1 == max_turns:
                ep.finish = "turns"  # still calling the tool: no answer
            else:
                t0 = time.perf_counter()
                result = session.tool_result(dbs[0], query) if query else "error: no query"
                ep.tool_seconds += time.perf_counter() - t0
                ep.tool_calls += 1
                ep.add(tool_delta_ids(tok, result), None)
                still.append(i)
        active = still
    return eps


def score(episodes: list[Episode], tasks_by_id: dict[str, dict], dbs: list[Path]) -> None:
    """Set each episode's reward with reward.reward on its final reply (0 with no answer)."""
    for ep in episodes:
        ref = tasks_by_id[ep.task_id]["reference_sql"]
        ep.reward = sql_reward(dbs, ep.reply, ref) if ep.finish != "turns" else 0.0


def check_dbs(dbs: list[Path]) -> None:
    """Fail early if the databases are missing or unreadable."""
    for db in dbs:
        ok, out = run_query(db, "SELECT COUNT(*) FROM customers")
        if not ok:
            raise RuntimeError(f"database {db}: {out}")
