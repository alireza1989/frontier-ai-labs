# Same as solution/skills.py: nothing to write in this file.
"""Step 6: one skill, loaded only when it is relevant.

A skill is a folder with a SKILL.md: a front matter with `name` and `description`, then the
instructions. Only the name and description go into the system prompt, so a skill costs a couple of
lines until the model decides it needs it. The model then calls the `load_skill` tool and gets the
body as the tool result.
"""

from __future__ import annotations

import re
from pathlib import Path

LOAD_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Load the full instructions of a skill, by name, when the task needs it.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
}


def parse(text: str) -> tuple[dict[str, str], str]:
    """(front matter fields, body) of a SKILL.md."""
    found = re.match(r"^---\n(.*?)\n---\n(.*)$", text, flags=re.S)
    if not found:
        raise ValueError("SKILL.md must start with a --- front matter block")
    fields = dict(line.split(": ", 1) for line in found.group(1).splitlines() if ": " in line)
    if not {"name", "description"} <= fields.keys():
        raise ValueError("the front matter needs a name and a description")
    return fields, found.group(2).strip()


def discover(folder: Path) -> dict[str, tuple[str, str]]:
    """{name: (description, body)} for every SKILL.md under `folder`."""
    out = {}
    for path in sorted(folder.glob("*/SKILL.md")):
        fields, body = parse(path.read_text())
        out[fields["name"]] = (fields["description"], body)
    return out


def index_text(skills: dict[str, tuple[str, str]]) -> str:
    """What goes into the system prompt: names and descriptions only."""
    lines = [f"- {name}: {desc}" for name, (desc, _) in skills.items()]
    return "Skills you can load with load_skill when a request matches one:\n" + "\n".join(lines)


def make_loader(skills: dict[str, tuple[str, str]], loaded: list[str]):
    """The load_skill handler. `loaded` collects the names, so a run can say which were loaded."""

    def load_skill(name: str) -> str:
        if name not in skills:
            return f"no skill named {name}. Available: {', '.join(skills)}"
        loaded.append(name)
        return skills[name][1]

    return load_skill
