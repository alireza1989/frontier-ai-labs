"""Checks on the committed result files themselves."""

import getpass
import json
import re
import socket
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"

pytestmark = pytest.mark.cpu


def test_results_record_no_home_paths():
    """Result files are published; they must not name my home folder, user name or machine."""
    home = str(Path.home())
    # Whole words of five letters or more: a short login such as "pi" or "test" is
    # also an ordinary word, and these files name dataset splits such as "test".
    names = {n for n in (getpass.getuser(), socket.gethostname().split(".")[0]) if len(n) >= 5}
    for path in sorted(RESULTS.glob("*.json")):
        text = path.read_text()
        json.loads(text)
        assert home not in text, path.name
        assert "/Users/" not in text and "/home/" not in text, path.name
        for name in names:
            assert not re.search(rf"\b{re.escape(name)}\b", text), path.name


def result(name):
    return json.loads((RESULTS / name).read_text())["result"]


def test_step1_bias_run_kept_the_balancing_loss_out_of_the_gradient():
    """The course's check, as the bias run recorded it on its first step."""
    first = result("step1_bias.json")["first_step"]
    assert first == {"aux_loss_has_gradient": False, "training_loss_equals_lm_loss": True}
    assert result("step1_aux.json")["first_step"]["aux_loss_has_gradient"] is True


def test_step1_loads_add_up_to_top_k():
    for method in ("aux", "bias", "none"):
        r = result(f"step1_{method}.json")
        k = r["config"]["top_k"]
        for row in r["val_load"]:
            assert sum(row) == pytest.approx(k)


def test_step2_logged_128_expert_ids_per_token_and_shares_average_one_eighth():
    r = result("step2_routing.json")
    assert r["ids_per_token"] == 16 * 8
    assert r["checks"] == {"128_ids_per_token": True, "shares_average_1_8": True}
    for row in r["load"]:
        assert len(row) == 64
        assert sum(row) / 64 == pytest.approx(1 / 8)


def test_step3_used_equal_token_counts_per_domain():
    r = result("step3_specialization.json")
    assert len(set(r["tokens_per_domain"].values())) == 1
    assert r["checks"]["equal_tokens_per_domain"] is True
