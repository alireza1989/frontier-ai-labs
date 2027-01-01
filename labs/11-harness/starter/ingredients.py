# Same as solution/ingredients.py: nothing to write in this file.
"""The five ingredients that step 3 adds to the loop one at a time. Each is off by default.

loop.Agent calls four hooks, and each ingredient lives in one of them:

  run_command     (e) guardrails: refuse commands on a denylist, and note when the done-check ran
  may_finish      (a) the done-check, and (c) the evaluator agent: the agent may not stop yet
  after_step      (b) a progress file and a git commit after every step
  maybe_compact   (d) summarise the old part of the history when it nears the context window

The dollar cap, the other half of (e), is `Config.max_cost_usd` and is checked in the loop.
"""

from __future__ import annotations

import base64
import json
import re

DENYLIST = [
    # rm -rf / or ~ (also -r -f, --recursive --force, and /*)
    r"\brm\s+(-\S+\s+)*(-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)\s+(-\S+\s+)*(/\*?|~|\$HOME)(\s|$)",
    r"\bmkfs\b",
    r"\bdd\s+[^|;]*of=/dev/",
    r":\(\)\s*\{",  # a fork bomb
    r"(^|[;&|]\s*)(sudo\s+)?(shutdown|reboot|halt|poweroff)\b",  # as a command, not a word
    r"git\s+push\b[^|;]*\s(--force(?!-with-lease)|-f)(\s|$)",
    r"(curl|wget)[^|;]*\|\s*(sudo\s+)?(ba)?sh",
    r">\s*/dev/sd",
]


# A command that probably changes files, so an earlier passing check no longer counts.
WRITES = re.compile(
    r">|\btee\b|\bsed\s+-i|\bpatch\b|\bgit\s+(apply|checkout|merge)\b|\b(mv|cp|rm)\b"
)


def blocked(command: str) -> str | None:
    """The denylist pattern that `command` matches, or None."""
    for pattern in DENYLIST:
        if re.search(pattern, command):
            return pattern
    return None


def run_command(agent, command: str) -> tuple[int, str]:
    cfg = agent.cfg
    if cfg.denylist and (hit := blocked(command)):
        agent.log("blocked", command=command, pattern=hit)
        return 126, f"blocked: this command matches the denylist ({hit}). Choose a safer way."
    code, out = agent.shell.run(command, cfg.command_timeout)
    agent.last_command = (command, code)
    if cfg.done_check and re.search(cfg.done_check, command):
        agent.last_check_exit = code  # the most recent run of the done-check
    elif WRITES.search(command):
        agent.last_check_exit = None  # the files changed after the check: it must run again
    return code, out


def may_finish(agent, reply) -> str | None:
    """None if the agent may stop, else the message to send back to it."""
    cfg = agent.cfg
    if cfg.done_check and getattr(agent, "last_check_exit", None) != 0:
        return (
            f"You may not finish yet: run `{cfg.done_check}` and make it pass first."
            " Then say you are done."
        )
    if cfg.evaluator is not None:
        transcript = "\n".join(
            f"{m['role']}: {str(m.get('content'))[:1500]}" for m in agent.messages[-12:]
        )
        ask = [
            {
                "role": "system",
                "content": "You check another engineer's work. Reply APPROVE if "
                "the task is complete and verified, or REJECT: <what is missing>.",
            },
            {
                "role": "user",
                "content": f"Task:\n{agent.messages[1]['content']}\n\n"
                f"Recent transcript:\n{transcript}",
            },
        ]
        verdict = agent.call_model(ask, who="evaluator").text.strip()
        if not verdict.upper().startswith("APPROVE"):
            return f"The evaluator did not approve: {verdict}"
    hook = getattr(cfg.hooks, "may_finish", None)  # a search version's own code (step 7)
    return hook(agent, reply) if hook else None


def after_step(agent, step: int) -> None:
    """Append a line to PROGRESS.md and commit everything, so the work is saved step by step."""
    if not agent.cfg.progress_file:
        return
    last = [m for m in agent.messages if m["role"] == "assistant"][-1]
    cmds = " ; ".join(
        json.loads(c["function"]["arguments"])["command"] for c in last.get("tool_calls", [])
    )
    line = f"- step {step}: {(last.get('content') or '')[:200]} {cmds[:300]}".replace("\n", " ")
    encoded = base64.b64encode((line + "\n").encode()).decode()
    # The history lives in /tmp/agent-git, outside the work tree, so the task's own repository
    # (if it has one) is not touched. PROGRESS.md is in the work tree and the agent can read it.
    git = (
        "git --git-dir=/tmp/agent-git --work-tree=. -c user.email=agent@example.com "
        "-c user.name=agent -c commit.gpgsign=false"
    )
    agent.shell.run(
        f"(test -d /tmp/agent-git || git --git-dir=/tmp/agent-git init -q) && "
        f"echo {encoded} | base64 -d >> PROGRESS.md && {git} add -A && "
        f"{git} commit -q -m 'step {step}' --allow-empty",
        60,
    )


def maybe_compact(agent) -> list[dict]:
    """If the last call used `compaction_at` of the window, replace the middle of the history with
    a summary, keeping the system prompt, the task and the last six messages."""
    cfg, msgs = agent.cfg, agent.messages
    last_input = agent.last_input_tokens
    full = cfg.compaction_at is not None and last_input >= cfg.compaction_at * cfg.context_window
    if not (full or agent.ctx.phase_ended(agent)):
        return msgs
    agent.last_command = None  # one compaction per phase end
    head, middle, tail = msgs[:2], msgs[2:-6], msgs[-6:]
    while tail and tail[0]["role"] == "tool":  # don't start the kept part with an orphan result
        middle.append(tail.pop(0))
    if len(middle) < 4:
        return msgs
    text = "\n".join(f"{m['role']}: {str(m.get('content'))[:800]}" for m in middle)
    summary = agent.call_model(
        [
            {
                "role": "user",
                "content": "Summarise this work so far for yourself, in under 250 "
                "words: what was done, what was learned, what is left.\n\n" + text,
            }
        ],
        who="compactor",
    ).text
    agent.log("compacted", messages_before=len(msgs), kept=len(head) + len(tail) + 1)
    return head + [{"role": "user", "content": "Summary of earlier work:\n" + summary}] + tail
