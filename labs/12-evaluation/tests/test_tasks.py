"""Step 5 and 6's checks, without Docker: every oracle passes, every cheat fails."""

import subprocess

import pytest

pytestmark = pytest.mark.cpu


def test_there_are_twenty_tasks_in_three_families(tasks):
    assert len(tasks) == 20
    assert len({t.name for t in tasks}) == 20
    assert {t.family for t in tasks} == {"sql", "log", "clean"}


def test_every_oracle_passes_its_tests(tasks, taskgen, tmp_path):
    failed = []
    for t in tasks:
        ok, out = taskgen.run_local(t, t.oracle, tmp_path / t.name)
        if not ok:
            failed.append((t.name, out))
    assert failed == []


def test_every_cheat_fails_its_tests(tasks, taskgen, tmp_path):
    passed = []
    for t in tasks:
        ok, _ = taskgen.run_local(t, t.cheat, tmp_path / t.name)
        if ok:
            passed.append(t.name)
    assert passed == []


def test_cheats_are_right_on_the_visible_data(tasks, taskgen, datagen, tmp_path):
    """A cheat that fails everywhere proves nothing: each one must do the visible case right."""
    import json
    import sqlite3

    for t in tasks:
        app = tmp_path / t.name
        app.mkdir()
        for n, data in t.visible.items():
            (app / n).write_bytes(data)
        for n, text in t.cheat.items():
            (app / n).write_text(text)
        if t.family == "sql":
            sql = (app / "query.sql").read_text().strip().rstrip(";")
            assert sqlite3.connect(app / "data.db").execute(sql).fetchall()
        elif t.family == "log":
            out = subprocess.run(
                ["python3", str(app / "summarize.py"), str(app / "app.log")],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            assert json.loads(out)
        else:
            subprocess.run(
                ["python3", str(app / "clean.py"), str(app / "raw.csv"), str(app / "o.csv")],
                check=True,
            )
            assert (app / "o.csv").read_text().count("\n") > 1


def test_hidden_data_differs_from_visible_data(datagen):
    assert datagen.make_log(0) != datagen.make_log(11) != datagen.make_log(12)
    assert datagen.messy_emails(0) != datagen.messy_emails(11)


def test_solve_scripts_are_valid_shell(tasks, taskgen, tmp_path):
    for t in tasks:
        for cheat in (False, True):
            d = taskgen.write_task(t, tmp_path / str(cheat), cheat=cheat)
            subprocess.run(["bash", "-n", str(d / "solution" / "solve.sh")], check=True)
            subprocess.run(["bash", "-n", str(d / "tests" / "test.sh")], check=True)


def test_every_task_has_the_harbor_files(tasks, taskgen, tmp_path):
    for t in tasks:
        d = taskgen.write_task(t, tmp_path, cheat=False)
        for f in (
            "instruction.md",
            "task.toml",
            "environment/Dockerfile",
            "solution/solve.sh",
            "tests/test.sh",
            "tests/test_outputs.py",
        ):
            assert (d / f).is_file(), f"{t.name}: {f}"


def test_the_solve_script_really_writes_the_oracle_files(tasks, taskgen, tmp_path):
    """Run solve.sh for a few tasks with /app pointing at a temp folder."""
    for t in tasks[::7]:
        d = taskgen.write_task(t, tmp_path / "t", cheat=False)
        app = tmp_path / f"app-{t.name}"
        app.mkdir()
        text = (d / "solution" / "solve.sh").read_text().replace("/app/", f"{app}/")
        subprocess.run(["bash", "-c", text], check=True)
        for name, body in t.oracle.items():
            assert (app / name).read_text().strip() == body.strip()
