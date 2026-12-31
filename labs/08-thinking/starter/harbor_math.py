# Same as solution/harbor_math.py: nothing to write in this file.
"""Step 12's Harbor task set: Tier 0's 200 problems, one Harbor task each.

Each task is a folder in Harbor's format (https://harborframework.com/docs, harbor 0.31.0):
instruction.md holds the question, the agent writes the model's whole reply to /app/reply.txt,
and tests/test.sh scores it with tests/verify.py, which uses a copy of the Tier 0 verifier and the
same answer extraction as tasks.correct, so a reply gets the same score here as in step 11. The
tests folder, which Harbor adds only when it verifies, holds the gold answer. solution/solve.sh
writes the gold answer as a reply, so `harbor run -a oracle` checks the task set itself.

The container is python:3.12-slim with sympy 1.14.0 (the verifier's one dependency). The model is
not in the container: the agent (harbor_agent.py) runs in Harbor's own process and calls the vLLM
server over HTTP, then copies the reply in.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent

TASK_TOML = """schema_version = "1.4"
artifacts = []

[task]
name = "flab08/{name}"
version = "1.0.0"
description = "Answer one maths problem; the reply goes to /app/reply.txt"
authors = []
keywords = ["math"]

[metadata]
problem_id = "{id}"
source = "{source}"

[verifier]
timeout_sec = 120.0
collect = []

[verifier.env]

[agent]
timeout_sec = 600.0

[environment]
network_mode = "public"
build_timeout_sec = 600.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""

DOCKERFILE = """FROM python:3.12-slim

RUN pip install --no-cache-dir sympy==1.14.0

WORKDIR /app
"""

TEST_SH = """#!/bin/bash
# Scores /app/reply.txt against the gold answer and writes the reward (1 or 0).
mkdir -p /logs/verifier
python3 /tests/verify.py /app/reply.txt /tests/gold.txt > /logs/verifier/reward.txt
"""

VERIFY = '''"""Score a reply file against a gold answer file and print 1 or 0.

The same rule as tasks.correct in lab 08: the text in the last <answer></answer> (its \\\\boxed{}
contents if it has one), compared with the gold answer by the Tier 0 verifier (verifier.py).
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from verifier import is_equivalent, last_boxed  # noqa: E402

ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def extract_tagged(reply):
    found = ANSWER.findall(reply)
    if not found:
        return None
    text = found[-1].strip()
    boxed = last_boxed(text)
    if boxed is not None:
        text = boxed.strip()
    return text or None


try:
    reply = Path(sys.argv[1]).read_text()
except OSError:
    reply = ""
gold = Path(sys.argv[2]).read_text().strip()
print(1 if is_equivalent(extract_tagged(reply), gold) else 0)
'''


def task_name(index: int) -> str:
    return f"p{index:03d}"


def write_task(root: Path, index: int, problem: dict, question: str) -> Path:
    """One task folder. `question` is the problem's text without this tier's template; the
    agent adds the template, so the model sees exactly the prompt step 11 scored."""
    d = root / task_name(index)
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("environment", "solution", "tests"):
        (d / sub).mkdir(parents=True)
    (d / "task.toml").write_text(
        TASK_TOML.format(name=task_name(index), id=problem["id"], source=problem["source"])
    )
    (d / "instruction.md").write_text(question)
    (d / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (d / "solution" / "solve.sh").write_text(
        "#!/bin/bash\ncat > /app/reply.txt <<'REPLY'\n done </think> <answer> "
        + problem["gold"]
        + " </answer>\nREPLY\n"
    )
    (d / "tests" / "test.sh").write_text(TEST_SH)
    (d / "tests" / "verify.py").write_text(VERIFY)
    (d / "tests" / "gold.txt").write_text(problem["gold"] + "\n")
    shutil.copy(HERE / "verifier.py", d / "tests" / "verifier.py")
    return d


def write_all(root: Path, problems: list[dict], questions: list[str]) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    return [
        write_task(root, i, p, q) for i, (p, q) in enumerate(zip(problems, questions, strict=True))
    ]


def verify_locally(task: Path, reply: str, scratch: Path) -> int:
    """Run a task's tests/verify.py on `reply` here, with this Python, as test.sh would in the
    container. Used by the tests and by step 12 when Docker is not available."""
    scratch.mkdir(parents=True, exist_ok=True)
    reply_file = scratch / f"{task.name}.txt"
    reply_file.write_text(reply)
    out = subprocess.run(
        [
            sys.executable,
            str(task / "tests" / "verify.py"),
            str(reply_file),
            str(task / "tests" / "gold.txt"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(out.stdout.strip())


def read_job(job_dir: Path) -> dict[str, dict]:
    """Rewards of one Harbor job by task name: {"reward", "errored", "output_tokens"}. A trial
    with no verifier reward (it crashed) counts as 0 and is marked errored. (Harbor 0.31.0 writes
    a result.json per trial folder; lab 12's stats.read_job reads the same fields.)"""
    import json

    out = {}
    for path in sorted(Path(job_dir).glob("*/result.json")):
        r = json.loads(path.read_text())
        if "task_name" not in r:
            continue
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        agent = r.get("agent_result") or {}
        name = r["task_name"].split("/")[-1]
        out[name] = {
            "reward": float(rewards.get("reward", 0.0)),
            "errored": not rewards,
            "output_tokens": agent.get("n_output_tokens"),
        }
    return out
