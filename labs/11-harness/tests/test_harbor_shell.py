import asyncio
import threading

import pytest

pytestmark = pytest.mark.cpu


class _Env:
    def __init__(self, exc):
        self.exc = exc

    async def exec(self, command, timeout_sec=None):
        raise self.exc


def _run_shell(exc):
    from solution.harbor_agent import HarborShell

    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    try:
        return HarborShell(_Env(exc), loop).run("sleep 999", timeout=1)
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_a_timed_out_command_returns_124():
    code, out = _run_shell(RuntimeError("Command timed out after 1 seconds"))
    assert code == 124 and "timed out" in out


def test_other_errors_still_raise():
    with pytest.raises(RuntimeError, match="container gone"):
        _run_shell(RuntimeError("container gone"))
