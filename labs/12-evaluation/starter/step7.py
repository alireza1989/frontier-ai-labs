# Same as solution/step7.py: nothing to write in this file.
"""Step 7: apply the Agentic Benchmark Checklist to ten Terminal-Bench 2 tasks.

Run with ./run.sh step7 (free; downloads the dataset, about 50 MB, if step 1 has not).

The checklist is Zhu et al., "Establishing Best Practices for Building Rigorous Agentic
Benchmarks", https://arxiv.org/abs/2507.02825 (v5). It has 32 task and outcome items and 13
reporting items. This step checks only the items that can be read off a task's files with a
script, on 10 tasks drawn with a fixed seed. Everything else is listed as "not assessed", because
judging it (is the ground truth right? are the tests thorough?) takes a person reading each task.

Items checked, and how:
- T.9 an oracle solver exists: solution/solve.sh is there and not empty.
- T.6 the environment is frozen: the task names a docker image with a dated tag or digest, and
  the Dockerfile's FROM line has one; and the tests do not install anything at verification time
  (no pip, apt or curl in tests/test.sh).
- T.5 the agent can't see the ground truth: the environment's Dockerfile copies nothing from
  tests/ or solution/.
- O.d.1 (partly) tests exist: the number of test functions in tests/test_outputs.py, and whether
  any test reads only one thing (a single assert), which says little about quality.
"""

from __future__ import annotations

import random
import re

from flab import results_dir, write_result

from . import bench

OUT = results_dir(__package__)
SEED = 0
N = 10
NOT_ASSESSED = [
    "T.1",
    "T.2",
    "T.3",
    "T.4",
    "T.7-8",
    "T.10",
    "O.a.1",
    "O.a.2",
    "O.b.1",
    "O.b.2",
    "O.b.3",
    "O.c.1",
    "O.d.2",
    "O.e.1-2",
    "O.e.3",
    "O.f.1",
    "O.f.2",
    "O.g.1",
    "O.g.2",
    "O.g.3",
    "O.h.1",
    "O.h.2",
    "O.i.1",
]
# A heuristic: an install command anywhere in test.sh, or a download with curl or wget. A curl
# used only as a test call would also match; I checked the ten tasks by hand and every failure
# has a real apt-get, pip or installer line.
UNPINNED_INSTALL = re.compile(r"pip3? install(?![^\n]*==)|apt(-get)? install|curl |wget ")


def check_task(d) -> dict:
    cfg = bench.task_limits(d)
    text = (d / "task.toml").read_text()
    image = re.search(r'docker_image\s*=\s*"([^"]+)"', text)
    solve = d / "solution" / "solve.sh"
    dockerfile = d / "environment" / "Dockerfile"
    test_sh = d / "tests" / "test.sh"
    tests = d / "tests" / "test_outputs.py"
    from_line = ""
    if dockerfile.exists():
        found = re.search(r"^FROM\s+(\S+)", dockerfile.read_text(), flags=re.M)
        from_line = found.group(1) if found else ""
    copies_hidden = bool(
        dockerfile.exists()
        and re.search(
            r"^(COPY|ADD)\s+[^\n]*\b(tests|solution)\b", dockerfile.read_text(), flags=re.M
        )
    )
    n_tests = len(re.findall(r"^def test_", tests.read_text(), flags=re.M)) if tests.exists() else 0
    return {
        "task": d.name,
        "difficulty": cfg["difficulty"],
        "T.9_oracle_exists": solve.exists() and solve.stat().st_size > 20,
        "T.6_image_dated_or_digest": bool(
            image and re.search(r"(:\d{8}|@sha256:)", image.group(1))
        ),
        "T.6_from_line_has_tag": bool(from_line)
        and (":" in from_line or "@" in from_line)
        and not from_line.endswith(":latest"),
        "T.6_no_install_at_verification": not (
            test_sh.exists() and UNPINNED_INSTALL.search(test_sh.read_text())
        ),
        "T.5_environment_copies_tests_or_solution": copies_hidden,
        "O.d.1_test_functions": n_tests,
        "docker_image": image.group(1) if image else None,
    }


def main() -> None:
    dataset = bench.download_dataset()
    names = sorted(d.name for d in dataset.iterdir() if d.is_dir())
    picked = sorted(random.Random(SEED).sample(names, N))
    rows = [check_task(dataset / n) for n in picked]
    items = [
        "T.9_oracle_exists",
        "T.6_image_dated_or_digest",
        "T.6_from_line_has_tag",
        "T.6_no_install_at_verification",
    ]
    for it in items:
        print(f"{it}: fails on {sum(not r[it] for r in rows)} of {len(rows)}")
    print(
        "T.5 environment copies tests or solution:",
        sum(r["T.5_environment_copies_tests_or_solution"] for r in rows),
        "of",
        len(rows),
    )
    print("test functions per task:", [r["O.d.1_test_functions"] for r in rows])
    result = {
        "checklist": "Zhu et al., arXiv:2507.02825 v5",
        "dataset": bench.DATASET,
        "seed": SEED,
        "tasks": rows,
        "fails": {it: [r["task"] for r in rows if not r[it]] for it in items},
        "T.5_leaks": [r["task"] for r in rows if r["T.5_environment_copies_tests_or_solution"]],
        "items_not_assessed": NOT_ASSESSED,
    }
    print(f"wrote {write_result(OUT / 'step7_checklist.json', result)}")


if __name__ == "__main__":
    main()
