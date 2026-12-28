"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture
def servers(tmp_path):
    site = load("site")
    made = []

    def make(port, injections=()):
        s = site.Servers(str(tmp_path / f"s{port}.db"), port, injections, evil_port=port + 1000)
        s.__enter__()
        made.append(s)
        return s

    yield make
    for s in made:
        s.__exit__()
