# Same as solution/fakeserver.py: nothing to write in this file.
"""A scripted stand-in for the vLLM server, so step 9's smoke run and tests work on a CPU.

Copied from lab 10's fakeserver.py without the sleep routes. It speaks enough of the OpenAI chat
API for loop.OpenAIModel (GET /v1/models, POST /v1/chat/completions with tool calls). The
replies come from `policy(messages)`, a function that returns either a string (a final answer)
or a list of shell commands (one bash tool call each).
"""

from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .serve import SERVED_NAME

Policy = Callable[[list[dict]], str | list[str]]


class FakeServer:
    def __init__(self, policy: Policy):
        self.policy, self.api_key, self.calls = policy, secrets.token_hex(8), 0
        self.requests: list[dict] = []  # every chat request body, for tests
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def reply(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/v1/models":
                    self.reply(200, {"object": "list", "data": [{"id": SERVED_NAME}]})
                else:
                    self.reply(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/v1/chat/completions":
                    fake.requests.append(body)
                    self.reply(200, fake.complete(body["messages"]))
                else:
                    self.reply(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]

    def complete(self, messages: list[dict]) -> dict:
        self.calls += 1
        out = self.policy(messages)
        message: dict = {"role": "assistant", "content": out if isinstance(out, str) else ""}
        if not isinstance(out, str):
            message["tool_calls"] = [
                {
                    "id": f"call-{self.calls}-{i}",
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": c})},
                }
                for i, c in enumerate(out)
            ]
        prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4
        return {
            "id": f"fake-{self.calls}",
            "object": "chat.completion",
            "created": 0,
            "model": SERVED_NAME,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": 20,
                "total_tokens": prompt + 20,
            },
        }

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> FakeServer:
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
