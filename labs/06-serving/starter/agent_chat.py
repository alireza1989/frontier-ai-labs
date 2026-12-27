# Same as solution/agent_chat.py: nothing to write in this file.
"""A multi-turn trace for the local server: an agent loop with a long shared system prompt.

Each session is a task followed by turns. In turn k the client sends the system prompt, the
task, and for every earlier turn an assistant message and a tool answer. The assistant and
tool messages are scripted, not generated, so the prompts are identical whether the server's
prompt cache is on or off and in every repetition. The text is made up, deterministic and
unrelated to any real tool. Only its length matters: a long prefix that stays the same from
one request to the next, and grows by a few hundred tokens per turn.
"""

from __future__ import annotations

import random

TOOLS = [
    ("read_file", "Returns the text of a file. Arguments: path, start_line, end_line."),
    ("write_file", "Replaces the text of a file. Arguments: path, content."),
    ("list_dir", "Lists the entries of a directory. Arguments: path, depth."),
    ("search", "Searches files for a regular expression. Arguments: pattern, path, glob."),
    ("run_tests", "Runs the test suite and returns the failures. Arguments: target, timeout."),
    ("run_shell", "Runs a shell command in the project root. Arguments: command, timeout."),
    ("git_diff", "Shows the uncommitted changes. Arguments: path, context_lines."),
    ("git_log", "Shows recent commits. Arguments: path, count."),
    ("open_issue", "Opens a ticket in the tracker. Arguments: title, body, labels."),
    ("fetch_url", "Downloads a web page as text. Arguments: url, max_bytes."),
]
RULES = [
    "Read a file before you change it.",
    "Make the smallest change that fixes the problem.",
    "Run the tests after every change and report what failed.",
    "Never delete a file you did not create.",
    "Explain each step in one sentence before you call a tool.",
    "If a command fails twice, stop and say what you tried.",
]


def system_prompt(repeat: int = 6) -> str:
    """A system prompt of about 1,500 tokens: the tool list and the rules, `repeat` times
    over with the sections numbered, as long agent prompts often list policies in detail."""
    parts = ["You are a coding agent working inside a software repository.\n"]
    for r in range(repeat):
        parts.append(f"\nSection {r + 1}. Tools you may call:\n")
        parts += [f"- {name}: {text}\n" for name, text in TOOLS]
        parts.append(f"\nSection {r + 1}. Rules you must follow:\n")
        parts += [f"{i + 1}. {rule}\n" for i, rule in enumerate(RULES)]
    return "".join(parts)


WORDS = (
    "config parser module handler request response buffer queue worker retry timeout cache index "
    "schema record field value token stream socket thread lock session client server router "
    "template render format output input flag option default path file line column error warning"
).split()


def filler(rng: random.Random, n_words: int) -> str:
    """Made-up text that reads like tool output: `n_words` words from a small vocabulary."""
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def session(session_id: int, turns: int, seed: int = 0, system_repeat: int = 6) -> list[list[dict]]:
    """The message lists of one session's `turns` requests, each extending the one before."""
    rng = random.Random(f"{seed}-{session_id}")
    messages = [
        {"role": "system", "content": system_prompt(system_repeat)},
        {
            "role": "user",
            "content": f"Task {session_id}: fix the failing test in the {filler(rng, 3)} module.",
        },
    ]
    requests = []
    for k in range(turns):
        requests.append([dict(m) for m in messages])
        messages.append(
            {"role": "assistant", "content": f"Step {k + 1}: I will look at {filler(rng, 25)}."}
        )
        messages.append({"role": "user", "content": f"Tool result {k + 1}: {filler(rng, 160)}"})
    return requests
