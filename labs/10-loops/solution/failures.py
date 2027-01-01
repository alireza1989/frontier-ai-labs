"""Step 8's failure log: find the stalls in the overnight run and sort each into a failure mode.

A stall is a run of consecutive worker sessions after which the best test count so far did not
rise. The initializer is left out, since it is told not to write features. Each session in a
stall gets signals read from its log (how many commands failed, whether it repeated itself, how
it stopped, what it wrote) and a mode from those signals; the stall takes its sessions' most
common mode.

The brief asks for "the six failure modes from the summary" of the course chapter. The brief does
not list them, so the six below are my own, chosen to be told apart from a log. Replace them with
the chapter's if they differ. The classification is a rule of thumb: read the stalls' logs before
trusting it.
"""

from __future__ import annotations

import re
from collections import Counter

from .ingredients import WRITES

# mode -> (what it looks like in the log, the one-line fix I would add to the loop)
MODES: dict[str, tuple[str, str]] = {
    "regression": (
        "Tests that passed before the session fail after it (committed or not: the harness "
        "measures the working tree).",
        "At the end of each session, commit the changes if the tests pass as well as before, "
        "else reset them.",
    ),
    "tool_error": (
        "Half or more of the session's commands failed (wrong paths, syntax errors, bad calls).",
        "Start every tool result with the working directory and the exit code, in one line.",
    ),
    "loop": (
        "The same command ran three times in a row, or five times in the session.",
        "When a command repeats three times in a row, reply with 'repeated command' instead.",
    ),
    "budget": (
        "The session ran out of steps, tokens or time, or the model call failed, mid-change.",
        "Warn the agent before its step or token budget runs out, so it commits or undoes.",
    ),
    "early_stop": (
        "The agent changed code and said it was done, but no new test passes.",
        "Refuse to end a session until a test that failed at its start passes (step 3's check).",
    ),
    "off_task": (
        "The agent stopped without changing the code, or tried to change the tests.",
        "Put the names of the failing tests in each session's first message.",
    ),
}
ORDER = list(MODES)  # ties between modes go to the one listed first


def find_stalls(sessions: list[dict], curve: list[dict]) -> list[list[int]]:
    """Groups of consecutive worker sessions after which the best count so far did not rise.

    `sessions` are step 7's session records ({"session", "kind", ...}); `curve` its points
    ({"session": number or None for the point before any work, "passed": int}). Returns lists of
    session numbers, in order.
    """
    # BEGIN SOLUTION
    after = {p["session"]: p["passed"] for p in curve if p["session"] is not None}
    best = curve[0]["passed"]
    stalls: list[list[int]] = []
    current: list[int] = []
    for s in sessions:
        k = s["session"]
        if k not in after:
            continue
        if s["kind"] == "worker" and after[k] <= best:
            current.append(k)
            continue
        best = max(best, after[k])
        if current:
            stalls.append(current)
            current = []
    if current:
        stalls.append(current)
    return stalls
    # END SOLUTION


def longest_repeat(commands: list[str]) -> int:
    """The longest run of the same command, one after another."""
    best = run = 0
    for i, c in enumerate(commands):
        run = run + 1 if i and c == commands[i - 1] else 1
        best = max(best, run)
    return best


def signals(
    events: list[dict], session: dict, passed_before: int, passing_before: list[str], point: dict
) -> dict:
    """What step 8 reads from one session's log and the curve points around it."""
    tools = [e for e in events if e["event"] == "tool_result"]
    commands = [" ".join(str(e.get("command", "")).split()) for e in tools]
    failed = sum(e.get("exit_code") != 0 for e in tools)
    writes_code = any("notesync" in c and (WRITES.search(c) or "write" in c) for c in commands)
    touches_tests = any(
        ("/acceptance" in c or "test_acceptance" in c) and WRITES.search(c) for c in commands
    )
    return {
        "steps": session.get("steps"),
        "stop_reason": session.get("stop_reason"),
        "commands": len(commands),
        "error_rate": failed / len(commands) if commands else 0.0,
        "longest_repeat": longest_repeat(commands),
        "most_repeated": max(Counter(commands).values(), default=0),
        "writes_code": bool(writes_code),
        "touches_tests": bool(touches_tests),
        "passed_before": passed_before,
        "passed_after": point["passed"],
        "newly_failing": sorted(set(passing_before) - set(point.get("passing", []))),
    }


def classify(sig: dict) -> str:
    """One of MODES for a session, from its signals, in the order MODES lists them."""
    # BEGIN SOLUTION
    if sig["newly_failing"] or sig["passed_after"] < sig["passed_before"]:
        return "regression"
    if sig["commands"] >= 4 and sig["error_rate"] >= 0.5:
        return "tool_error"
    if sig["longest_repeat"] >= 3 or sig["most_repeated"] >= 5:
        return "loop"
    if sig["stop_reason"] != "finished":
        return "budget"
    if sig["touches_tests"] or not sig["writes_code"]:
        return "off_task"
    return "early_stop"
    # END SOLUTION


GIT_COMMIT = re.compile(r"\bgit\b[^\n|;&]*\bcommit\b")


def commit_audit(sessions: list[dict], curve: list[dict], events: list[dict], stalls: list[dict]):
    """How much of the work was committed. The curve measures the working tree after each session,
    and a point's `commit` is HEAD at that moment, so an unfinished edit counts as much as a commit.
    """
    after = {p["session"]: p for p in curve if p["session"] is not None}
    before, previous = {}, curve[0]
    for s in sessions:
        before[s["session"]] = previous
        previous = after.get(s["session"], previous)
    moved = [
        s
        for s in sessions
        if s["session"] in after
        and after[s["session"]].get("commit") != before[s["session"]].get("commit")
    ]
    commits = [
        e
        for e in events
        if e["event"] == "tool_result" and GIT_COMMIT.search(str(e.get("command", "")))
    ]
    zeros = [p for p in curve[1:] if p["passed"] == 0]
    record = {s["session"]: s for s in sessions}
    regressions = [
        r["session"] for st in stalls for r in st["session_modes"] if r["mode"] == "regression"
    ]
    still = [k for k in regressions if after[k].get("commit") == before[k].get("commit")]
    spread: dict[str, list[int]] = {}
    for p in curve:
        spread.setdefault(str(p.get("commit")), []).append(p["passed"])
    return {
        "note": "the curve measures the working tree; `commit` in each point is HEAD then",
        "sessions": len(sessions),
        "sessions_that_moved_head": len(moved),
        "workers_that_moved_head": sum(s["kind"] == "worker" for s in moved),
        "git_commit_commands": len(commits),
        "git_commit_commands_exit_0": sum(e.get("exit_code") == 0 for e in commits),
        "regression_sessions": len(regressions),
        "regression_sessions_head_unchanged": len(still),
        "of_those_ended_on_token_budget": sum(
            record[k]["stop_reason"] == "max_tokens" for k in still
        ),
        "zero_pass_points": len(zeros),
        "zero_pass_points_head_unchanged": sum(
            p.get("commit") == before[p["session"]].get("commit") for p in zeros
        ),
        "commits_measured_with_a_spread_of_10_or_more": {
            c: {"min": min(v), "max": max(v), "points": len(v)}
            for c, v in spread.items()
            if max(v) - min(v) >= 10
        },
    }


def stall_mode(modes: list[str]) -> str:
    counts = Counter(modes)
    return max(counts, key=lambda m: (counts[m], -ORDER.index(m)))


def failure_log(sessions: list[dict], curve: list[dict], events: list[dict]) -> dict:
    """The stalls with their sessions' signals and modes, and how often each mode came up."""
    by_session: dict[int, list[dict]] = {}
    for e in events:
        by_session.setdefault(e["session"], []).append(e)
    point_after = {p["session"]: p for p in curve if p["session"] is not None}
    point_before: dict[int, dict] = {}
    previous = curve[0]
    for s in sessions:
        point_before[s["session"]] = previous
        previous = point_after.get(s["session"], previous)
    record = {s["session"]: s for s in sessions}
    stalls = []
    for group in find_stalls(sessions, curve):
        rows = []
        for k in group:
            before = point_before[k]
            sig = signals(
                by_session.get(k, []),
                record[k],
                before["passed"],
                before.get("passing", []),
                point_after[k],
            )
            rows.append({"session": k, "mode": classify(sig), "signals": sig})
        mode = stall_mode([r["mode"] for r in rows])
        stalls.append(
            {
                "sessions": group,
                "start_h": record[group[0]]["start_s"] / 3600,
                "end_h": record[group[-1]]["end_s"] / 3600,
                "passed": point_before[group[0]]["passed"],
                "mode": mode,
                "fix": MODES[mode][1],
                "session_modes": rows,
            }
        )
    counts = Counter(s["mode"] for s in stalls)
    return {
        "commit_audit": commit_audit(sessions, curve, events, stalls),
        "modes": {m: {"looks_like": a, "fix": b} for m, (a, b) in MODES.items()},
        "stalls": stalls,
        "stall_counts": {m: counts.get(m, 0) for m in MODES},
        "stall_hours": sum(s["end_h"] - s["start_h"] for s in stalls),
    }
