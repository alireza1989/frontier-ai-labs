"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu
MADE_UP_HOME_NAMES = {"user", "user1", "username", "alice"}


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    for path in sorted([*RESULTS.glob("*.json"), *RESULTS.glob("*.md")]):
        text = path.read_text()
        if path.suffix == ".json":
            json.loads(text)
        assert home not in text, path.name
        # Any home-folder path must use one of the made-up names that step 9's model-written
        # explanations contain (/home/user, /home/user1, /home/username, /Users/alice).
        for folder in re.findall(r"/(?:Users|home)/([\w.-]+)", text):
            assert folder in MADE_UP_HOME_NAMES, (path.name, folder)
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def test_every_committed_check_passed():
    """Steps 2, 3 and 4. Step 5's two files are a real negative result (no strength met my
    criteria), recorded as it came out, so their checks are not asserted here."""
    for path in sorted(
        [*RESULTS.glob("step2*.json"), *RESULTS.glob("step3*.json"), *RESULTS.glob("step4*.json")]
    ):
        result = json.loads(path.read_text())["result"]
        failed = [name for name, ok in result.get("checks", {}).items() if not ok]
        assert not failed, f"{path.name}: {failed}"


def test_step4_records_that_nothing_was_spent():
    path = RESULTS / "step4_probe_vs_judge.json"
    if path.exists():
        result = json.loads(path.read_text())["result"]
        assert result["api_cost_usd"] == 0.0 or result["api_judge"] != "not run"


def test_step5_failure_is_recorded_not_hidden():
    for name in ("step5_steering.json", "step5_steering_wider_sweep.json"):
        result = json.loads((RESULTS / name).read_text())["result"]
        assert (
            result["checks"]["a_strength_shortens_answers_without_hurting_accuracy_or_fluency"]
            is False
        )
        assert result["chosen_strength"] is None
