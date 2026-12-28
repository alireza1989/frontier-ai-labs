# Same as solution/context.py: nothing to write in this file.
"""Step 4: the context changes, one switch each in loop.Config.

(a) A stable prompt prefix and an append-only history. The naive harness (Config.naive_prompt)
    puts the step number and the time in the system prompt, so the first tokens of every request
    differ from the last one's, and a provider's prompt cache can't reuse them. The tuned harness
    keeps the system prompt fixed and only ever appends.
(b) Tool output longer than Config.offload_over_chars is written to a file in the environment,
    and only the head and the path stay in the history. The agent can `head`, `grep` or `sed -n`
    the file if it needs more.
(c) The todo list. The agent keeps /tmp/todo.md up to date with bash; each turn the harness reads
    it and repeats it as the last message of the request (not stored in the history), so the
    plan is always the newest thing the model sees.
(d) Compaction at phase boundaries: when a check passes or a commit is made, which is where one
    piece of work ends, rather than when the window is 80% full.
(e) A read-only exploration sub-agent: a second tool, `explore`, that runs a fresh agent whose
    shell only accepts read commands, and returns its summary instead of its transcript.
"""

from __future__ import annotations

import re
import time

EXPLORE_TOOL = {
    "type": "function",
    "function": {
        "name": "explore",
        "description": "Ask a read-only helper to look around the environment and report back. "
        "Use it to find files or understand code without filling your own context.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
}

READ_ONLY = re.compile(
    r"^\s*(ls|cat|head|tail|grep|rg|find|wc|sed -n|pwd|file|stat|tree|du|sort|uniq|cut|echo)\b"
)
WRITES = re.compile(
    r"(>|>>|\btee\b|\bsed -i\b|\brm\b|\bmv\b|\bcp\b|\bchmod\b|"
    r"\bgit\s+(commit|add|checkout|reset)\b)"
)


def is_read_only(command: str) -> bool:
    """True if every part of a shell command line (split at ; & |) is a read command, with no
    redirection or write. A conservative check for the exploration sub-agent."""
    parts = re.split(r"\|\||&&|[;&|\n]", command)
    return all(READ_ONLY.match(p) for p in parts if p.strip()) and not WRITES.search(command)


class ReadOnlyShell:
    """Wraps a shell and refuses anything that isn't a read."""

    def __init__(self, shell):
        self.shell = shell

    def run(self, command: str, timeout: int = 120) -> tuple[int, str]:
        if not is_read_only(command):
            return (
                126,
                "refused: the exploration agent may only read (ls, cat, grep, find, head ...).",
            )
        return self.shell.run(command, timeout)


def system_prompt(agent) -> str:
    from .loop import SYSTEM

    if agent.cfg.naive_prompt:
        step = sum(m["role"] == "assistant" for m in agent.messages)
        return f"{SYSTEM}\nIt is step {step}. The time is {time.strftime('%H:%M:%S')}."
    return SYSTEM


def build_messages(agent) -> list[dict]:
    """The messages to send this turn."""
    msgs = list(agent.messages)
    msgs[0] = {"role": "system", "content": system_prompt(agent)}
    if agent.cfg.recite_todo:
        code, todo = agent.shell.run("cat /tmp/todo.md 2>/dev/null", 20)
        if code == 0 and todo.strip():
            msgs.append({"role": "user", "content": f"Your todo list right now:\n{todo.strip()}"})
    return msgs


def shape_output(agent, call, code: int, out: str) -> str:
    """Offload long output (b) and add hints to errors (step 5)."""
    cfg = agent.cfg
    if cfg.offload_over_chars and len(out) > cfg.offload_over_chars:
        n = agent.totals["tool_calls"]
        path = f"/tmp/output_{n}.txt"
        agent.shell.run(f"cat > {path} <<'FLAB_EOF'\n{out}\nFLAB_EOF", 30)
        out = (
            out[:500] + f"\n[... {len(out) - 500} more characters saved to {path}; "
            f"use head, grep or sed -n on it]"
        )
    if cfg.fixit_hints and code != 0:
        from .tools import hint_for

        out += hint_for(call.command, out)
    return out


def phase_ended(agent) -> bool:
    """A phase ends when the done-check or a test command just passed, or a commit was made."""
    if not agent.cfg.compact_at_phase:
        return False
    last = getattr(agent, "last_command", None)
    if not last:
        return False
    command, code = last
    return code == 0 and bool(re.search(r"(pytest|unittest|make test|git commit)", command))


def make_explore_handler(agent):
    """The handler for the `explore` tool: runs a read-only sub-agent and returns its answer."""
    from .loop import Agent, Config

    def explore(question: str) -> str:
        sub = Agent(
            agent.model, ReadOnlyShell(agent.shell), Config(max_steps=12, output_limit=3000)
        )
        result = sub.run("Explore the environment (read only) and answer briefly: " + question)
        agent.totals["in"] += sub.totals["in"]
        agent.totals["out"] += sub.totals["out"]
        agent.totals["cost"] += sub.totals["cost"]
        return result.final_text or "(no answer)"

    return explore
