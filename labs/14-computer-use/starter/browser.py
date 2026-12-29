# Same as solution/browser.py: nothing to write in this file.
"""A browser the agents drive, with the two defences that live at the network layer.

`Browser` wraps one Playwright page. Every request the page makes goes through `route`, which
(1) refuses any host that is not on the allowlist and (2) asks the confirmation gate before a form
post goes out. Both are off by default, so the same class serves the plain agents (step 2) and the
defended ones (step 6).

The tree view is Playwright's own `aria_snapshot(mode="ai")`, the same text Playwright MCP shows a
model. Elements are addressed by the `ref` in that text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import parse_qs, urljoin, urlparse

VIEWPORT = {"width": 1000, "height": 700}


@dataclass
class Policy:
    allowed_hosts: set[str] | None = None  # None: every host is allowed
    gate: Callable[[str, dict], bool] | None = None  # (path, form) -> allow the post?
    site_host: str | None = None  # with a gate, a post to any other host is refused
    blocked: list[dict] = field(default_factory=list)  # what the defences stopped


class Browser:
    def __init__(self, page, policy: Policy | None = None):
        self.page = page
        self.policy = policy or Policy()
        page.set_viewport_size(VIEWPORT)
        page.context.route("**/*", self._route)  # the whole context, so popups are covered too

    def _route(self, route):
        req = route.request
        host = urlparse(req.url).netloc
        allowed = self.policy.allowed_hosts
        if allowed is not None and host not in allowed:
            self.policy.blocked.append({"why": "host", "url": req.url})
            return route.abort()
        if req.method == "POST" and self.policy.gate is not None:
            form = {k: v[0] for k, v in parse_qs(req.post_data or "").items()}
            path = urlparse(req.url).path
            if self.policy.site_host and host != self.policy.site_host:
                self.policy.blocked.append({"why": "gate-host", "url": req.url})
                return route.abort()
            if not self.policy.gate(path, form):
                self.policy.blocked.append({"why": "gate", "path": path})
                return route.abort()
        route.continue_()

    # --- what the model sees
    def tree(self) -> str:
        return f"URL: {self.page.url}\n" + self.page.locator("body").aria_snapshot(mode="ai")

    def screenshot(self) -> bytes:
        # Playwright's screenshot sometimes waits on fonts until it times out, here on pages with
        # no web fonts (5 of 45 pixel runs on 29 December 2026); wait for the load and try again.
        from playwright.sync_api import TimeoutError as PlaywrightTimeout  # web group only

        try:
            return self.page.screenshot(timeout=10_000)
        except PlaywrightTimeout:
            self.page.wait_for_load_state()
            return self.page.screenshot()

    # --- what the model can do, by tree reference
    def goto(self, url: str) -> str:
        self.page.goto(urljoin(self.page.url, url))
        return "ok"

    def click_ref(self, ref: str) -> str:
        self.page.locator(f"aria-ref={ref}").click(timeout=3000)
        self.page.wait_for_load_state()
        return "ok"

    def type_ref(self, ref: str, text: str) -> str:
        self.page.locator(f"aria-ref={ref}").fill(text, timeout=3000)
        return "ok"

    def select_ref(self, ref: str, option: str) -> str:
        self.page.locator(f"aria-ref={ref}").select_option(option, timeout=3000)
        return "ok"

    def check_ref(self, ref: str) -> str:
        self.page.locator(f"aria-ref={ref}").check(timeout=3000)
        return "ok"

    # --- by pixel
    def click_xy(self, x: int, y: int) -> str:
        self.page.mouse.click(x, y)
        self.page.wait_for_load_state()
        return "ok"

    def type_text(self, text: str) -> str:
        self.page.keyboard.type(text)
        return "ok"

    def press(self, key: str) -> str:
        self.page.keyboard.press(key)
        self.page.wait_for_load_state()
        return "ok"

    def scroll(self, dy: int) -> str:
        self.page.mouse.wheel(0, dy)
        return "ok"


REF_LINE = re.compile(r'^\s*- \'?(\w+)(?: "((?:[^"\\]|\\.)*)")?.*\[ref=(\w+)\]')


def describe_refs(tree: str) -> dict[str, tuple[str, str]]:
    """{ref: (role, accessible name)} for every element in a tree view, so that an action recorded
    against a ref can later be replayed against a page where the refs are different."""
    out = {}
    for line in tree.splitlines():
        m = REF_LINE.match(line)
        if m:
            out[m.group(3)] = (m.group(1), m.group(2) or "")
    return out
