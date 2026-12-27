"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


def fixture_for(module: str):
    @pytest.fixture(scope="session")
    def _fixture():
        return load(module)

    return _fixture


roofline = fixture_for("roofline")
kvblocks = fixture_for("kvblocks")
simulator = fixture_for("simulator")
workloads = fixture_for("workloads")
costmodel = fixture_for("costmodel")
agent_chat = fixture_for("agent_chat")
serving = fixture_for("serving")
