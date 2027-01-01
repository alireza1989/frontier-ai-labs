# Same as solution/loop.py: nothing to write in this file.
"""A minimal agent loop: one model, one bash tool, a linear history, budgets and a JSONL log.

The loop is `Agent.run(task)`. Each turn it asks the model for its next message, runs every tool
call the model made (there is one tool, `bash`), appends the results, and stops when the model
replies without a tool call, or when a budget runs out. Everything it does goes to a JSONL file,
one line per event, in order.

The pieces are small objects so they can be swapped: a `Model` (anything with `complete`), a
`Shell` (anything with `run`), and a `Config` for the budgets and the five ingredients of
ingredients.py. Tests use a scripted model and a plain subprocess shell; the real runs use an
OpenAI-compatible endpoint and a Docker container or a Harbor environment.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

LAB_DIR = Path(__file__).resolve().parents[1]

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the task's environment and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "the command to run"}},
            "required": ["command"],
        },
    },
}

SYSTEM = (
    "You are a software engineer working in a Linux shell. Use the bash tool to do the task. "
    "When the task is done, reply with a short summary and no tool call."
)


@dataclass
class ToolCall:
    id: str
    command: str  # the tool's one argument: a shell command, a search query or a URL
    name: str = "bash"


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0


class Model(Protocol):
    def complete(self, messages: list[dict]) -> Reply: ...


class Shell(Protocol):
    def run(self, command: str, timeout: int = 120) -> tuple[int, str]: ...


class LocalShell:
    """Runs commands in a local folder. For tests and for tasks that are safe to run on the host."""

    def __init__(self, cwd: str | Path):
        self.cwd = str(cwd)

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        try:
            done = subprocess.run(
                ["bash", "-c", command],
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, f"timed out after {timeout} s"
        return done.returncode, (done.stdout + done.stderr)


class DockerShell:
    """Runs commands in a fresh Docker container that lives as long as this object does."""

    def __init__(self, image: str = "python:3.12-slim", workdir: str = "/work"):
        self.workdir = workdir
        out = subprocess.run(
            ["docker", "run", "-d", "--rm", "-w", workdir, image, "sleep", "infinity"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.id = out.stdout.strip()
        subprocess.run(["docker", "exec", self.id, "mkdir", "-p", workdir], check=True)

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        try:
            done = subprocess.run(
                ["docker", "exec", "-w", self.workdir, self.id, "bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, f"timed out after {timeout} s"
        return done.returncode, (done.stdout + done.stderr)

    def close(self) -> None:
        subprocess.run(["docker", "rm", "-f", self.id], capture_output=True)


class OpenAIModel:
    """Any OpenAI-compatible endpoint: the real API, or your own vLLM at http://localhost:8000/v1."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        price_per_mtok: tuple[float, float] | None = None,
        tools: list | None = None,
    ):
        from openai import OpenAI

        self.tools = [BASH_TOOL] if tools is None else tools  # [] means no tools
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.price = price_per_mtok  # (input, output) dollars per million tokens, or None

    def without_tools(self) -> OpenAIModel:
        """The same model and prices with no tools, for calls that should only produce text."""
        other = object.__new__(OpenAIModel)
        other.__dict__.update(self.__dict__, tools=[])
        return other

    def complete(self, messages: list[dict]) -> Reply:
        extra = {"tools": self.tools} if self.tools else {}
        r = self.client.chat.completions.create(model=self.model, messages=messages, **extra)
        msg = r.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments)
                argument = args.get("command") or next(iter(args.values()), "")
            except (json.JSONDecodeError, AttributeError):  # open models sometimes send bad JSON
                argument = ""
            calls.append(ToolCall(c.id, str(argument), c.function.name))
        u = r.usage
        n_in, n_out = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        cost = (n_in * self.price[0] + n_out * self.price[1]) / 1e6 if self.price else 0.0
        return Reply(msg.content or "", calls, n_in, n_out, cached, cost)


@dataclass
class Config:
    max_steps: int = 40
    max_tokens: int = 400_000  # input + output, summed over all model calls
    max_cost_usd: float | None = None  # the hard dollar cap of ingredient (e)
    output_limit: int = 8_000  # characters of one tool result kept in the history
    command_timeout: int = 120
    # the ingredients, off by default (see ingredients.py)
    done_check: str | None = (
        None  # a regex: a matching command must have run and passed before the agent may finish
    )
    progress_file: bool = False
    system: str | None = None  # replaces the bash system prompt, for the research agent
    evaluator: Model | None = None
    compaction_at: float | None = None  # fraction of context_window
    context_window: int = 128_000
    denylist: bool = False
    # context engineering, step 4 (see context.py); all off in the naive harness
    naive_prompt: bool = False  # the system prompt carries the step number and the time
    offload_over_chars: int | None = None  # tool output longer than this goes to a file
    recite_todo: bool = False  # the todo list is repeated at the end of the context each turn
    compact_at_phase: bool = False  # compact when a phase ends, not when the window fills
    explore_tool: bool = False  # a read-only exploration sub-agent as a second tool
    fixit_hints: bool = False  # error messages get a hint about what to try (step 5)
    hooks: object | None = None  # a search version's hooks.py module (step 7, meta.HOOKS)


@dataclass
class Result:
    finished: bool  # the model ended its turn (not a budget)
    stop_reason: str
    steps: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    cost_usd: float
    seconds: float
    final_text: str


class Agent:
    def __init__(
        self,
        model: Model,
        shell: Shell,
        config: Config | None = None,
        log_path: str | Path | None = None,
    ):
        from . import context, ingredients

        self.model, self.shell, self.cfg = model, shell, config or Config()
        self.ing = ingredients
        self.ctx = context
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("")
        self.messages: list[dict] = []
        self.last_input_tokens = 0
        self.handlers: dict = {}  # extra tools: name -> function(argument) -> text
        self.last_command: tuple[str, int] | None = None
        if self.cfg.explore_tool:
            self.handlers["explore"] = self.ctx.make_explore_handler(self)
        self.last_check_exit: int | None = None
        self.totals = {
            "in": 0,
            "out": 0,
            "cached": 0,
            "cost": 0.0,
            "model_calls": 0,
            "tool_calls": 0,
            "tool_errors": 0,
        }

    def log(self, event: str, **fields) -> None:
        if self.log_path:
            with self.log_path.open("a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "event": event, **fields}) + "\n")

    def call_model(self, messages: list[dict], who: str = "agent") -> Reply:
        self.log("model_call", who=who, messages=len(messages))
        reply = (
            self.cfg.evaluator.complete(messages)
            if who == "evaluator"
            else self.model.complete(messages)
        )
        self.totals["model_calls"] += 1
        self.totals["in"] += reply.input_tokens
        if who == "agent":  # the size of the history, for compaction
            self.last_input_tokens = reply.input_tokens
        self.totals["out"] += reply.output_tokens
        self.totals["cached"] += reply.cached_tokens
        self.totals["cost"] += reply.cost_usd
        self.log(
            "model_reply",
            who=who,
            text=reply.text,
            tool_calls=[c.command for c in reply.tool_calls],
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=reply.cost_usd,
        )
        return reply

    def run_other_tool(self, call: ToolCall) -> tuple[int, str]:
        """Tools besides bash: `handlers` maps a tool name to a function of its one argument."""
        handler = self.handlers.get(call.name)
        if handler is None:
            return 2, f"unknown tool {call.name}"
        try:
            return 0, handler(call.command)
        except Exception as err:  # a failed search or fetch is a result the model can read
            return 1, f"{type(err).__name__}: {err}"

    def over_budget(self, steps: int) -> str | None:
        if steps >= self.cfg.max_steps:
            return "max_steps"
        if self.totals["in"] + self.totals["out"] >= self.cfg.max_tokens:
            return "max_tokens"
        if self.cfg.max_cost_usd is not None and self.totals["cost"] >= self.cfg.max_cost_usd:
            return "max_cost"
        return None

    def run(self, task: str) -> Result:
        t0, steps, final, reason = time.time(), 0, "", "finished"
        system = self.cfg.system or SYSTEM
        if self.cfg.progress_file:
            system += (
                " Keep PROGRESS.md in the working directory: it is appended to after every step."
                " Read it if you lose track of what you did."
            )
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        self.log(
            "start",
            task=task,
            config={
                k: v
                for k, v in vars(self.cfg).items()
                if isinstance(v, (int, float, str, bool, type(None)))
            },
        )
        while True:
            stop = self.over_budget(steps)
            if stop:
                reason = stop
                break
            self.messages = self.ing.maybe_compact(self)
            reply = self.call_model(self.ctx.build_messages(self))
            steps += 1
            assistant = {"role": "assistant", "content": reply.text}
            if reply.tool_calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": json.dumps({"command": c.command}),
                        },
                    }
                    for c in reply.tool_calls
                ]
            self.messages.append(assistant)
            if not reply.tool_calls:
                verdict = self.ing.may_finish(self, reply)
                if verdict is not None:  # the agent is not allowed to stop yet
                    self.messages.append({"role": "user", "content": verdict})
                    self.log("finish_refused", reason=verdict)
                    continue
                final = reply.text
                break
            for c in reply.tool_calls:
                if c.name == "bash":
                    code, out = self.ing.run_command(self, c.command)
                else:
                    code, out = self.run_other_tool(c)
                out = self.ctx.shape_output(self, c, code, out)
                self.totals["tool_calls"] += 1
                self.totals["tool_errors"] += code != 0
                self.log(
                    "tool_result", tool=c.name, command=c.command, exit_code=code, output=out[:2000]
                )
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": c.id,
                        "content": out[: self.cfg.output_limit] + f"\n[exit {code}]",
                    }
                )
            self.ing.after_step(self, steps)
        self.log("end", stop_reason=reason, steps=steps, **self.totals)
        return Result(
            reason == "finished",
            reason,
            steps,
            self.totals["in"],
            self.totals["out"],
            self.totals["cached"],
            self.totals["cost"],
            time.time() - t0,
            final,
        )
