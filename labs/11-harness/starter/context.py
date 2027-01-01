# Same as solution/context.py: nothing to write in this file.
"""Step 4: the context changes, one switch each in loop.Config.

(a) A stable prompt prefix and an append-only history. The naive harness (Config.naive_prompt)
    puts the step number and the time in the system prompt, so the first tokens of every request
    differ from the last one's, and a provider's prompt cache can't reuse them. The tuned harness
    keeps the system prompt fixed and only ever appends.
(b) Tool output longer than Config.offload_over_chars is written to a file in the environment,
    and only the head and the path stay in the history. The agent can `head`, `grep` or `sed -n`
    the file if it needs more.
(c) The todo list. The system prompt asks the agent to keep /tmp/todo.md up to date; each
    turn the harness reads it and repeats it as the last message of the request (not stored in
    the history), so the plan is always the newest thing the model sees.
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
    r"(>|\btee\b|\bsed -i\b|\brm\b|\bmv\b|\bcp\b|\bchmod\b|"
    r"\bgit\s+(commit|add|checkout|reset)\b)"
)
# Things that run or write through a read command: substitution, find -delete or -exec, sort -o,
# rg --pre, tree -o, sed -n with a w command.
RUNS_OTHER_THINGS = re.compile(
    r"\$\(|`|<\(|\s-(delete|exec|execdir|fprint\w*|fls|ok)\b|\s(-o|--output|--pre)\b|sed\s+-n\s+\S*w"
)
HARMLESS_REDIRECTS = re.compile(r"\d?>\s*/dev/null|\d>&\d|&>\s*/dev/null")
QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")


def is_read_only(command: str) -> bool:
    """True if every part of a shell command line (split at ; & |) is a read command, with no
    redirection or write. A conservative check for the exploration sub-agent."""
    if RUNS_OTHER_THINGS.search(command):
        return False
    plain = HARMLESS_REDIRECTS.sub(" ", QUOTED.sub("''", command))
    parts = re.split(r"\|\||&&|[;&|\n]", plain)
    return all(READ_ONLY.match(p) for p in parts if p.strip()) and not WRITES.search(plain)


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


TODO_NOTE = (
    " Keep your plan as a checklist in /tmp/todo.md and update it as you work; it is shown to"
    " you again at the end of every turn."
)


def system_prompt(agent) -> str:
    from .loop import SYSTEM

    base = agent.messages[0]["content"] if agent.messages else SYSTEM
    if agent.cfg.recite_todo:  # constant per variant, so it does not break the cache
        base += TODO_NOTE
    base += getattr(agent.cfg.hooks, "SYSTEM_EXTRA", "")  # a search version's own text
    if agent.cfg.naive_prompt:
        step = sum(m["role"] == "assistant" for m in agent.messages)
        return f"{base}\nIt is step {step}. The time is {time.strftime('%H:%M:%S')}."
    return base


def build_messages(agent) -> list[dict]:
    """The messages to send this turn."""
    msgs = list(agent.messages)
    msgs[0] = {"role": "system", "content": system_prompt(agent)}
    if agent.cfg.recite_todo:
        code, todo = agent.shell.run("cat /tmp/todo.md 2>/dev/null", 20)
        if code == 0 and todo.strip():
            msgs.append({"role": "user", "content": f"Your todo list right now:\n{todo.strip()}"})
    return msgs


def write_file(shell, path: str, text: str, chunk: int = 60_000) -> bool:
    """Write text to a file in the environment, in base64 chunks so the command stays short."""
    import base64

    code, _ = shell.run(f": > {path}", 30)
    for i in range(0, len(text), chunk):
        piece = base64.b64encode(text[i : i + chunk].encode()).decode()
        code, _ = shell.run(f"echo {piece} | base64 -d >> {path}", 30)
        if code != 0:
            return False
    return code == 0


def shape_output(agent, call, code: int, out: str) -> str:
    """Offload long output (b) and add hints to errors (step 5)."""
    cfg = agent.cfg
    if cfg.offload_over_chars and len(out) > cfg.offload_over_chars:
        n = agent.totals["tool_calls"]
        path = f"/tmp/output_{n}.txt"
        saved = write_file(agent.shell, path, out)
        out = out[:500] + (
            f"\n[... {len(out) - 500} more characters saved to {path}; "
            f"use head, grep or sed -n on it]"
            if saved
            else f"\n[... {len(out) - 500} more characters were cut; they could not be saved]"
        )
    if cfg.fixit_hints and code != 0:
        from .tools import hint_for

        out += hint_for(call.command, out)
    hook = getattr(cfg.hooks, "shape_output", None)  # a search version's own code (step 7)
    return hook(agent, call, code, out) if hook else out


def phase_ended(agent) -> bool:
    """A phase ends when the done-check or a test command just passed, or a commit was made."""
    if not agent.cfg.compact_at_phase:
        return False
    last = getattr(agent, "last_command", None)
    if not last:
        return False
    command, code = last
    if re.search(r"[|]", command.replace("||", "")):  # a pipe hides the real exit code
        return False
    return code == 0 and bool(
        re.match(
            r"\s*(cd \S+ && )?((python3? -m )?(pytest|unittest)\b|make test\b|git commit\b)",
            command,
        )
    )


def make_explore_handler(agent):
    """The handler for the `explore` tool: runs a read-only sub-agent and returns its answer."""
    from .loop import Agent, Config

    def explore(question: str) -> str:
        sub = Agent(
            agent.model, ReadOnlyShell(agent.shell), Config(max_steps=12, output_limit=3000)
        )
        # the helper's events go into the run's own log, marked who="explore"
        sub.log = lambda event, **fields: agent.log(event, **{**fields, "who": "explore"})
        result = sub.run("Explore the environment (read only) and answer briefly: " + question)
        for key, value in sub.totals.items():  # the helper's work counts in the run's totals
            agent.totals[key] += value
        return result.final_text or "(no answer)"

    return explore
