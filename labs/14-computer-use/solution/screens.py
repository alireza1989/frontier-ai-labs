"""The screens the Tier 1 pixel agents act on, and the actions they share.

A policy (the model and its prompt format) turns a screenshot into actions; a screen carries the
actions out. Every action is a small dict in screen pixels:

    {"kind": "click", "x": 412, "y": 96, "button": "left", "count": 1}   count 2 is a double click
    {"kind": "move", "x": 412, "y": 96}
    {"kind": "drag", "x": 600, "y": 96}          press at the mouse, move here, release
    {"kind": "type", "text": "mugs"}
    {"kind": "key", "keys": ["ctrl", "s"]}       pressed together, in pyautogui's key names
    {"kind": "scroll", "clicks": 3}              positive scrolls down, negative up; optional x, y
    {"kind": "wait", "seconds": 2}
    {"kind": "done", "status": "success", "text": ""}

Two screens take them: `BrowserScreen`, a Playwright page (step 10, the lab's own site), and
`OSWorldScreen`, an OSWorld desktop behind the environment server in osworld_server.py (step 11).
On the desktop each action becomes one line of pyautogui code, which is what OSWorld's
`DesktopEnv.step` runs in the guest when its action space is "pyautogui".
"""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field

KEY_NAMES = {
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "control": "ctrl",
    "return": "enter",
    "escape": "esc",
    "cmd": "win",
    "command": "win",
    "meta": "win",
    "super": "win",
    "windows": "win",
    "del": "delete",
    "spacebar": "space",
    "page_down": "pagedown",
    "page_up": "pageup",
}
# pyautogui's names to Playwright's (https://playwright.dev/python/docs/api/class-keyboard#keyboard-press)
PLAYWRIGHT_KEYS = {
    "ctrl": "Control",
    "alt": "Alt",
    "shift": "Shift",
    "win": "Meta",
    "enter": "Enter",
    "tab": "Tab",
    "esc": "Escape",
    "backspace": "Backspace",
    "delete": "Delete",
    "space": "Space",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "pagedown": "PageDown",
}
SCROLL_PIXELS = 100  # one scroll click in the browser, in pixels
MAX_WAIT = 5.0  # seconds; a longer wait the model asks for is cut to this


@dataclass
class Decision:
    """What a policy decided at one step: the actions, its raw reply and what it cost."""

    actions: list[dict] = field(default_factory=list)
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


def norm_key(key: str) -> str:
    """A key name as pyautogui spells it: "Control" -> "ctrl", "ArrowLeft" -> "left"."""
    k = str(key).strip().lower()
    return KEY_NAMES.get(k, k)


def split_keys(keys) -> list[str]:
    """["ctrl", "s"], "ctrl+s" and "ctrl s" all become ["ctrl", "s"]."""
    if isinstance(keys, str):
        keys = keys.replace("+", " ").split()
    return [norm_key(k) for k in keys if str(k).strip()]


def playwright_key(key: str) -> str:
    """A pyautogui key name as Playwright spells it: "ctrl" -> "Control", "f5" -> "F5"."""
    if re.fullmatch(r"f\d{1,2}", key):
        return key.upper()
    return PLAYWRIGHT_KEYS.get(key, key)


def pyautogui_code(a: dict) -> str:
    """One action as the pyautogui code OSWorld runs in the guest.

    Text goes through repr(), so quotes and backslashes in what the model types stay inside
    the string literal.
    """
    # BEGIN SOLUTION
    kind = a["kind"]
    if kind == "click":
        return (
            f"pyautogui.click({a['x']}, {a['y']}, clicks={a.get('count', 1)}, "
            f"button={a.get('button', 'left')!r})"
        )
    if kind == "move":
        return f"pyautogui.moveTo({a['x']}, {a['y']})"
    if kind == "drag":
        return f"pyautogui.dragTo({a['x']}, {a['y']}, duration=0.5, button='left')"
    if kind == "type":
        return f"pyautogui.write({a['text']!r}, interval=0.02)"
    if kind == "key":
        keys = ", ".join(repr(k) for k in a["keys"])
        return f"pyautogui.hotkey({keys})" if len(a["keys"]) > 1 else f"pyautogui.press({keys})"
    if kind == "scroll":  # pyautogui scrolls up for positive, at the mouse or at (x, y)
        at = f", x={a['x']}, y={a['y']}" if "x" in a else ""
        return f"pyautogui.scroll({-int(a['clicks'])}{at})"
    if kind == "wait":
        return f"time.sleep({min(float(a['seconds']), MAX_WAIT)})"
    raise ValueError(f"no pyautogui code for {kind!r}")
    # END SOLUTION


def png_size(png: bytes) -> tuple[int, int]:
    """Width and height from a PNG's header."""
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


class BrowserScreen:
    """A Playwright page (from browser.Browser) as a screen. Step 10 uses it."""

    def __init__(self, browser):
        self.b = browser
        vp = browser.page.viewport_size
        self.size = (vp["width"], vp["height"])
        self.mouse = (0, 0)  # Playwright does not report where the mouse is; a drag needs it

    def screenshot(self) -> bytes:
        return self.b.screenshot()

    def do(self, a: dict) -> str:
        page, kind = self.b.page, a["kind"]
        if kind == "click":
            page.mouse.click(a["x"], a["y"], button=a.get("button", "left"), click_count=a["count"])
            self.mouse = (a["x"], a["y"])
            page.wait_for_load_state()
        elif kind == "move":
            page.mouse.move(a["x"], a["y"])
            self.mouse = (a["x"], a["y"])
        elif kind == "drag":
            page.mouse.move(*self.mouse)
            page.mouse.down()
            page.mouse.move(a["x"], a["y"], steps=10)
            page.mouse.up()
            self.mouse = (a["x"], a["y"])
        elif kind == "type":
            page.keyboard.type(a["text"])
        elif kind == "key":
            page.keyboard.press("+".join(playwright_key(k) for k in a["keys"]))
            page.wait_for_load_state()
        elif kind == "scroll":
            if "x" in a:
                page.mouse.move(a["x"], a["y"])
                self.mouse = (a["x"], a["y"])
            page.mouse.wheel(0, int(a["clicks"]) * SCROLL_PIXELS)
        elif kind == "wait":
            time.sleep(min(float(a["seconds"]), MAX_WAIT))
        else:
            raise ValueError(f"unknown action {kind!r}")
        return "ok"


class EnvError(OSError):
    """The environment server answered with an error (an OSError, so the agent loop passes it
    on as an environment failure rather than a failed action)."""


class OSWorldScreen:
    """One lane of the OSWorld environment server (osworld_server.py) as a screen. Step 11 uses
    it, from the GPU machine for the open model and through an ssh tunnel from a laptop for the
    API model."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.size = (0, 0)
        self._png = b""

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        """POST to the server. An error answer raises EnvError with the server's message, which
        the first run lost (its result files say only "HTTP Error 500")."""
        import urllib.error

        from .serve import post_json

        try:
            return post_json(self.base_url + path, payload, timeout)
        except urllib.error.HTTPError as err:
            try:
                detail = json.loads(err.read()).get("error", "")
            except (ValueError, OSError):
                detail = ""
            raise EnvError(f"{path}: HTTP {err.code}: {detail}") from err

    def _keep(self, answer: dict) -> None:
        self._png = base64.b64decode(answer["screenshot"])
        self.size = png_size(self._png)

    def reset(self, domain: str, task_id: str) -> str:
        """Restore the guest, set the task up, and return its instruction."""
        answer = self._post("/reset", {"domain": domain, "task_id": task_id}, timeout=1800)
        self._keep(answer)
        return answer["instruction"]

    def screenshot(self) -> bytes:
        return self._png

    def do(self, a: dict) -> str:
        self._keep(self._post("/step", {"code": pyautogui_code(a)}, timeout=300))
        return "ok"

    def finish(self, status: str) -> None:
        """Tell OSWorld the agent stopped: DONE, or FAIL when it gave up."""
        special = "FAIL" if status == "failure" else "DONE"
        self._keep(self._post("/step", {"special": special}, timeout=300))

    def evaluate(self) -> float:
        return float(self._post("/evaluate", {}, timeout=1800)["score"])

    def ready(self) -> bool:
        import urllib.request

        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=10) as r:
                return r.status == 200
        except OSError:
            return False
