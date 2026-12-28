import importlib
import os

import pytest

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def bench():
    return importlib.import_module(f"{os.environ.get('FLAB_CODE') or 'solution'}.bench")


def test_job_command_has_the_options_the_brief_needs(bench):
    cmd = bench.job_command(["a", "b"], "p/m", "run1", samples=2, memory_mb=1024)
    assert cmd[:2] == ["harbor", "run"]
    assert cmd[cmd.index("-m") + 1] == "p/m"
    assert cmd[cmd.index("-k") + 1] == "2"
    assert cmd[cmd.index("--override-memory-mb") + 1] == "1024"
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "-i"] == ["a", "b"]
    assert "--override-memory-mb" not in bench.job_command(["a"], "p/m", "run1")


def test_pick_subset_is_fixed_by_the_seed(bench, tmp_path):
    for i in range(40):
        d = tmp_path / f"task{i:02d}"
        d.mkdir()
        mem = 2048 if i % 4 else 4096
        (d / "task.toml").write_text(f"[environment]\ncpus = 1\nmemory_mb = {mem}\n")
    one = bench.pick_subset(tmp_path, 10, 0)
    assert one == bench.pick_subset(tmp_path, 10, 0)
    assert one != bench.pick_subset(tmp_path, 10, 1)
    assert all(int(t[4:]) % 4 for t in one)  # only 2,048 MB tasks


def test_the_committed_subset_has_30_distinct_tasks(bench):
    if not bench.SUBSET_FILE.exists():
        pytest.skip("step 1 has not written tasks30.json yet")
    names = bench.subset()
    assert len(names) == len(set(names)) == 30
