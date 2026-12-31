"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os
from pathlib import Path

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def dbs(tmp_path_factory):
    tasks = load("tasks")
    return tasks.build_dbs(tmp_path_factory.mktemp("dbs"))


@pytest.fixture(scope="session")
def reward_mod():
    return load("reward")


@pytest.fixture(scope="session")
def tasks_mod():
    return load("tasks")


@pytest.fixture(scope="session")
def all_tasks(tasks_mod, dbs):
    return tasks_mod.make_tasks(dbs)


LAB = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tier1(tmp_path_factory):
    """Tier 1's modules and a smoke setup on the CPU: the smoke config, a root folder with the
    tiny model, and its tokenizer."""
    mods = {m: load(m) for m in ("rlconfig", "loop", "rollout", "grpo", "tiny", "backends")}
    cfg = mods["rlconfig"].load(smoke=True)
    root = tmp_path_factory.mktemp("tier1")
    ref = mods["loop"].model_ref(cfg, root)
    return {**mods, "cfg": cfg, "root": root, "ref": ref, "tok": mods["loop"].load_tokenizer(ref)}


@pytest.fixture(scope="session")
def calibrated(tier1):
    """The same setup after step 6's calibration (all 8 smoke tasks are kept)."""
    tier1["loop"].run_calibration(tier1["cfg"], tier1["root"])
    return tier1
