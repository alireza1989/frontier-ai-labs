#!/usr/bin/env python3
"""Make each lab's starter/ code from its solution/ code.

    python3 scripts/make_starter.py                    # every lab with a solution/
    python3 scripts/make_starter.py labs/02-attention  # one lab
    python3 scripts/make_starter.py --check            # fail if a starter is out of date (CI)

In a solution file, the core logic sits between two marker lines:

    def kv_bytes(spec, tokens):
        \"\"\"The docstring says what to write. It stays in the starter.\"\"\"
        # BEGIN SOLUTION
        return tokens * spec.bytes_per_token()
        # END SOLUTION

The starter gets the same file with each marked block replaced by
`raise NotImplementedError(...)` naming the function, so starter code imports and runs
until it reaches the first TODO. Files with no markers are copied as they are.
Needs only the Python standard library.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN, END = "# BEGIN SOLUTION", "# END SOLUTION"
DEF = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)")
CLASS = re.compile(r"^(\s*)class\s+(\w+)")


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def enclosing_name(lines: list[str], index: int) -> str:
    """The function (with its class, if any) that contains line `index`."""
    level, name = indent_of(lines[index]), None
    for line in reversed(lines[:index]):
        if not line.strip():
            continue
        found = DEF.match(line) if name is None else CLASS.match(line)
        if found and len(found.group(1)) < level:
            if name is not None:
                return f"{found.group(2)}.{name}"
            name, level = found.group(2), len(found.group(1))
    return name or "this code"


def make_starter(source: str, solution_name: str) -> str:
    lines = source.splitlines()
    out, inside, todos = [], False, 0
    for i, line in enumerate(lines):
        marker = line.strip()
        if marker == BEGIN:
            if inside:
                raise ValueError(f"{solution_name}:{i + 1}: {BEGIN} inside another block")
            inside, todos = True, todos + 1
            name = enclosing_name(lines, i)
            pad = " " * indent_of(line)
            out.append(f'{pad}raise NotImplementedError("TODO: write {name}, see its docstring")')
        elif marker == END:
            if not inside:
                raise ValueError(f"{solution_name}:{i + 1}: {END} without {BEGIN}")
            inside = False
        elif not inside:
            out.append(line)
    if inside:
        raise ValueError(f"{solution_name}: {BEGIN} is never closed")
    shebang = [out.pop(0)] if out and out[0].startswith("#!") else []
    if todos:
        header = (
            f"# Starter version of solution/{solution_name}: write the parts marked TODO.\n"
            "# (Made from the solution by scripts/make_starter.py.)\n"
        )
    else:
        header = f"# Same as solution/{solution_name}: nothing to write in this file.\n"
    return "".join(f"{line}\n" for line in shebang) + header + "\n".join(out) + "\n"


def labs_with_solutions() -> list[Path]:
    return sorted(p.parent for p in ROOT.glob("labs/*/solution") if any(p.glob("*.py")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labs", nargs="*", type=Path, help="lab folders (default: all)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report starters that differ from what would be made",
    )
    args = parser.parse_args()
    labs = [p.resolve() for p in args.labs] or labs_with_solutions()

    stale, orphans = [], []
    for lab in labs:
        for src in sorted((lab / "solution").glob("*.py")):
            dst = lab / "starter" / src.name
            want = make_starter(src.read_text(), src.name)
            if dst.exists() and dst.read_text() == want:
                continue
            if args.check:
                stale.append(dst.relative_to(ROOT))
            else:
                dst.parent.mkdir(exist_ok=True)
                dst.write_text(want)
                print(f"wrote {dst.relative_to(ROOT)}")
        for extra in sorted((lab / "starter").glob("*.py")):
            if not (lab / "solution" / extra.name).exists():
                orphans.append(extra.relative_to(ROOT))
    if orphans:
        print("These starter files have no solution file; delete them or add the solution:")
        for path in orphans:
            print(f"  {path}")
    if stale:
        print("These starters are out of date; run python3 scripts/make_starter.py:")
        for path in stale:
            print(f"  {path}")
    if stale or (orphans and args.check):
        return 1
    if args.check:
        print(f"Starters are up to date in {len(labs)} lab(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
