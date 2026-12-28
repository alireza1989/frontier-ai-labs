"""Load the code under test from solution/ (the default) or starter/ (FLAB_CODE=starter)."""

import importlib
import os

import pytest

CODE = os.environ.get("FLAB_CODE") or "solution"


def load(module: str):
    return importlib.import_module(f"{CODE}.{module}")


@pytest.fixture(scope="session")
def loop():
    return load("loop")


@pytest.fixture(scope="session")
def ingredients():
    return load("ingredients")


class Scripted:
    """A model that plays back a list of replies, whatever it is asked."""

    def __init__(self, loop, replies):
        self.loop, self.replies, self.seen = loop, list(replies), []

    def complete(self, messages):
        self.seen.append(list(messages))
        r = self.replies.pop(0)
        if isinstance(r, self.loop.Reply):
            return r
        if isinstance(r, str):
            return self.loop.Reply(r, input_tokens=100, output_tokens=10)
        return self.loop.Reply(
            "",
            [self.loop.ToolCall(f"c{len(self.seen)}", c) for c in r],
            input_tokens=100,
            output_tokens=10,
        )


class RecordingShell:
    """A shell that only records the commands it is given and never runs them."""

    def __init__(self):
        self.commands = []

    def run(self, command, timeout=120):
        self.commands.append(command)
        return 0, "recorded"


@pytest.fixture
def scripted(loop):
    return lambda replies: Scripted(loop, replies)


@pytest.fixture
def recording_shell():
    return RecordingShell()
