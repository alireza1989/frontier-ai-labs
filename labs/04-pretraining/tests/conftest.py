"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


def fixture_for(module: str, needs: str | None = None):
    @pytest.fixture(scope="session")
    def _fixture():
        if needs:
            pytest.importorskip(needs)
        return load(module)

    return _fixture


classifier = fixture_for("classifier")
leaks = fixture_for("leaks")
twins = fixture_for("twins")
hellaswag = fixture_for("hellaswag")
pipeline = fixture_for("pipeline")
data = fixture_for("data")
label = fixture_for("label")
llm = fixture_for("llm")
gpt = fixture_for("gpt", needs="mlx.core")
scaling = fixture_for("scaling")
rewrite = fixture_for("rewrite")
corpus = fixture_for("corpus")
torch_gpt = fixture_for("torch_gpt", needs="torch")
trainer = fixture_for("trainer", needs="torch")
step7 = fixture_for("step7", needs="torch")
step8 = fixture_for("step8", needs="torch")
