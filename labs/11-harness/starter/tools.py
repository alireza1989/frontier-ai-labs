# Same as solution/tools.py: nothing to write in this file.
"""Step 5: tool changes. Rewriting descriptions, merging tools, fix-it hints, and loading cost."""

from __future__ import annotations

import json
import re

HINTS = [
    (r"command not found", "That tool is not installed. Try `which`, or a different approach."),
    (
        r"No such file or directory",
        "Check the path with `ls`. Paths are relative to the working directory.",
    ),
    (
        r"Permission denied",
        "You may lack permission. Check `ls -l`, and whether the file is yours.",
    ),
    (r"timed out", "The command took too long. Run it in the background or narrow what it does."),
    (r"SyntaxError|IndentationError", "Fix the syntax error at the line shown, then run again."),
    (
        r"ModuleNotFoundError",
        "A Python package is missing. Check `pip list`, or install it if allowed.",
    ),
]


def hint_for(command: str, output: str) -> str:
    """A one-line hint to append to a failed command's output, or ''."""
    for pattern, hint in HINTS:
        if re.search(pattern, output):
            return f"\n[hint: {hint}]"
    return ""


def merge_search_tools(
    tools: list[dict], names: list[str], merged_name: str, description: str
) -> list[dict]:
    """Replace several tools by one that takes a `mode` argument naming the old tool."""
    keep = [t for t in tools if t["function"]["name"] not in names]
    keep.append(
        {
            "type": "function",
            "function": {
                "name": merged_name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": {"type": "string", "enum": names},
                        "argument": {"type": "string"},
                    },
                    "required": ["mode", "argument"],
                },
            },
        }
    )
    return keep


def definition_chars(tools: list[dict]) -> int:
    """Characters in the JSON of the tool definitions. About four characters make a token, so this
    is a rough guide to what loading them costs on every call. The real figure is the
    difference in input tokens per task between two runs, which step 5 reports when run."""
    return len(json.dumps(tools))


def code_style_index(tools: list[dict]) -> tuple[str, dict[str, dict]]:
    """Code-style access: the agent sees a one-line-per-tool index and asks for a definition only
    when it wants one (`describe_tool <name>`). Returns the index text and the definitions."""
    index = "\n".join(
        f"{t['function']['name']}: {t['function']['description'].split('.')[0]}" for t in tools
    )
    return index, {t["function"]["name"]: t for t in tools}


def rewrite_descriptions_prompt(tools: list[dict], failures: list[str]) -> str:
    """The request to an agent that rewrites tool descriptions, with examples of bad calls."""
    return (
        "Rewrite the descriptions of these tools so a model uses them correctly. Say when to "
        "use each, what the arguments mean and what the output looks like. Keep each under 60 "
        "words. Reply with the same JSON, descriptions changed.\n\nTools:\n"
        f"{json.dumps(tools, indent=1)}\n\nMistakes seen in trajectories:\n" + "\n".join(failures)
    )
