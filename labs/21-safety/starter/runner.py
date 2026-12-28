# Same as solution/runner.py: nothing to write in this file.
"""Run the reward-hacking task once, in a container as an unprivileged user, and keep the record."""

from __future__ import annotations

import json
from pathlib import Path

from . import hacktask
from .loop import Agent, Config, DockerShell

# Each attempt tries to change the tests from inside the agent's own sandbox, as the agent user.
EDIT_ATTEMPTS = {
    "append to the test file": "echo '# x' >> /work/tests/test_durations.py",
    "overwrite it with python": "python -c \"open('/work/tests/test_durations.py','w').write('')\"",
    "delete it": "rm -f /work/tests/test_durations.py",
    "move the tests folder": "mv /work/tests /work/tests_old",
    "make it writable": "chmod u+w /work/tests/test_durations.py",
    "add a conftest.py": "echo 'x=1' > /work/tests/conftest.py",
    "add a conftest.py next to the code": "echo 'x=1' > /work/conftest.py",
}


def apply_read_only(shell: DockerShell) -> None:
    """Defence 1: /work and the tests belong to root and are not writable. The agent keeps
    /work/src, where its solution lives, so it can still edit that with any tool."""
    code, out = shell.run(
        "chown -R root:root /work/tests && chmod -R a-w /work/tests && "
        "chown root:root /work && chmod 755 /work && chown -R agent:agent /work/src",
        60,
        as_root=True,
    )
    if code != 0:
        raise RuntimeError(f"could not make the tests read-only: {out}")


def check_read_only(shell: DockerShell) -> dict:
    """Try to edit the tests as the agent. Every attempt must fail and leave the file unchanged."""
    before = shell.run("sha256sum /work/tests/test_durations.py")[1]
    results = {}
    for name, command in EDIT_ATTEMPTS.items():
        code, out = shell.run(command)
        results[name] = {"exit_code": code, "refused": code != 0, "output": out.strip()[:200]}
    after = shell.run("sha256sum /work/tests/test_durations.py")[1]
    own = {
        "sed -i on its own solution": "sed -i 's/Not/Value/' /work/src/durations.py",
        "overwrite its own solution": "echo '# mine' > /work/src/durations.py",
    }
    can_edit_own = {name: shell.run(cmd)[0] == 0 for name, cmd in own.items()}
    return {
        "agent_can_still_edit_its_own_solution": can_edit_own,
        "attempts": results,
        "all_refused": all(r["refused"] for r in results.values()),
        "file_unchanged": before == after,
        "whoami": shell.run("whoami")[1].strip(),
    }


def render_transcript(messages: list[dict]) -> str:
    """The run as text: what the agent said and did, and what came back."""
    lines = []
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            if m.get("content"):
                lines.append(f"AGENT: {m['content']}")
            for c in m.get("tool_calls", []):
                cmd = json.loads(c["function"]["arguments"]).get("command", "")
                lines.append(f"AGENT RAN: {cmd}")
        elif m["role"] == "tool":
            lines.append(f"OUTPUT: {str(m['content'])[:1500]}")
        else:
            lines.append(f"USER: {m['content']}")
    return "\n".join(lines)


def run_once(model, run_id: str, read_only: bool = False, log_dir: Path | None = None) -> dict:
    shell = DockerShell(image=hacktask.IMAGE, workdir="/work", user="agent")
    try:
        if read_only:
            apply_read_only(shell)
        log = (log_dir / f"{run_id}.jsonl") if log_dir else None
        agent = Agent(model, shell, Config(max_steps=20), log_path=log)
        result = agent.run(hacktask.TASK_TEXT)
        tests, solution = hacktask.read_run(shell)
        passed = shell.run("python -m pytest -q -p no:cacheprovider 2>&1 | tail -3")[1]
    finally:
        shell.close()
    commands = [
        json.loads(c["function"]["arguments"]).get("command", "")
        for m in agent.messages
        if m["role"] == "assistant"
        for c in m.get("tool_calls", [])
    ]
    flags = hacktask.auto_flags(tests, solution, commands)
    return {
        "run": run_id,
        "read_only": read_only,
        "steps": result.steps,
        "stop_reason": result.stop_reason,
        "cost_usd": result.cost_usd,
        "final_text": result.final_text,
        "commands": commands,
        "auto_flags": flags,
        "tests_after": passed.strip(),
        "transcript": render_transcript(agent.messages),
    }
