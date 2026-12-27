"""The multi-turn trace and the client that times it. No model and no network."""

import http.server
import json
import threading
import time

import pytest

pytestmark = pytest.mark.cpu


def test_each_turn_extends_the_one_before(agent_chat):
    turns = agent_chat.session(0, 5)
    assert len(turns) == 5
    for earlier, later in zip(turns, turns[1:], strict=False):
        assert later[: len(earlier)] == earlier
        assert len(later) == len(earlier) + 2  # one assistant message and one tool answer


def test_sessions_share_the_system_prompt_and_differ_in_the_task(agent_chat):
    a, b = agent_chat.session(0, 2), agent_chat.session(1, 2)
    assert a[0][0] == b[0][0]
    assert a[0][1] != b[0][1]


def test_the_trace_is_deterministic(agent_chat):
    assert agent_chat.session(3, 4) == agent_chat.session(3, 4)
    assert agent_chat.session(3, 4, seed=1) != agent_chat.session(3, 4, seed=2)


class FakeServer(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.2)  # "prefill"
        for i in range(5):
            chunk = {"choices": [{"delta": {"content": f"w{i} "}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.05)  # "decode"
        usage = {
            "choices": [],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 64},
            },
        }
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


def test_chat_measures_ttft_and_tpot_from_the_stream(serving):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        t = serving.chat(httpd.server_port, [{"role": "user", "content": "hi"}])
    finally:
        httpd.shutdown()
    assert t.ttft == pytest.approx(0.2, abs=0.1)
    assert t.tpot == pytest.approx(0.05, abs=0.03)
    assert (t.prompt_tokens, t.cached_tokens, t.completion_tokens) == (100, 64, 5)
    assert t.text == "w0 w1 w2 w3 w4 "


def test_an_empty_stream_is_an_error(serving):
    with pytest.raises(RuntimeError):
        serving.parse_stream([b"data: [DONE]\n"], 0.0)
