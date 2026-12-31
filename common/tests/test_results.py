import json
import platform
import socket
from pathlib import Path

from flab.results import env_info, results_dir, write_result


def test_env_info_records_what_a_reader_needs():
    info = env_info()
    for key in ("date", "hardware", "os", "python", "git_commit", "packages"):
        assert key in info
    assert info["python"] == platform.python_version()
    assert info["hardware"]["cpu"]
    assert "pytest" in info["packages"]


def test_write_result_round_trips(tmp_path):
    path = write_result(tmp_path / "nested" / "run.json", {"kv_bytes_per_token": 147456})
    record = json.loads(path.read_text())
    assert record["result"] == {"kv_bytes_per_token": 147456}
    assert record["environment"]["python"] == platform.python_version()


def test_env_info_leaks_no_personal_details():
    text = json.dumps(env_info())
    assert str(Path.home()) not in text
    hostname = socket.gethostname()
    if len(hostname) >= 6:
        assert hostname not in text


def test_results_dir_only_full_solution_runs_write_results(monkeypatch):
    monkeypatch.delenv("FLAB_SMALL", raising=False)
    assert results_dir("solution") == Path("results")
    assert results_dir("starter") == Path("outputs") / "starter"
    monkeypatch.setenv("FLAB_SMALL", "1")
    assert results_dir("solution") == Path("outputs") / "solution-small"
    assert results_dir("starter") == Path("outputs") / "starter-small"


def test_git_commit_falls_back_to_a_commit_file(monkeypatch, tmp_path):
    from pathlib import Path

    import flab.results as r

    monkeypatch.setattr(r, "_run", lambda cmd: None)  # as if there were no git repository
    marker = Path(r.__file__).resolve().parents[3] / "COMMIT"
    assert not marker.exists()
    marker.write_text("abc123\n")
    try:
        assert r.git_commit() == "abc123"
    finally:
        marker.unlink()
    assert r.git_commit() is None
