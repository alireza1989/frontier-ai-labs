"""GUI-Owl-1.5's own prompt format, so the open model is asked the way its authors ask it.

The system prompt, the user message and the history are those of the model's cookbook for
computers, `Mobile-Agent-v3.5/computer_use/utils.py` in X-PLUG/MobileAgent at commit 89f32f3
(https://github.com/X-PLUG/MobileAgent/blob/89f32f36745ec3cb2d5b9ad85d617060d4343c41/Mobile-Agent-v3.5/computer_use/utils.py,
`SYSTEM_PROMPT`, `build_messages` and `extract_tool_calls`; MIT licence, copyright mPLUG). The
model answers with a one-line "Action:" and a `computer_use` tool call whose coordinates are on a
0 to 1000 scale in both directions, whatever the screen's size (`rescale_coordinates` in the
cookbook's run_gui_owl_1_5_for_pc.py). `to_action` turns that call into a screen action (see
screens.py).

What I changed: the cookbook sends the screenshot after resizing it to a multiple of 16 pixels
and clicks in those resized pixels; here the server's processor resizes the image and the click
is scaled to the real screen, which is the same within a few pixels. A reply with no readable
tool call is a step with no action, as in the cookbook, which skips blocks it cannot parse.
"""

from __future__ import annotations

import ast
import base64
import json
import re

from . import tier1
from .screens import Decision, split_keys

# The cookbook's SYSTEM_PROMPT, copied unchanged (a test checks its SHA-256).
SYSTEM_PROMPT = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "computer_use", '
    '"description": "Use a mouse and keyboard to interact with a computer, '
    "and take screenshots.\\n"
    "* This is an interface to a desktop GUI. You do not have access to a "
    "terminal or applications menu. You must click on desktop icons to start "
    "applications.\\n"
    "* Some applications may take time to start or process actions, so you "
    "may need to wait and take successive screenshots to see the results of "
    "your actions. E.g. if you click on Firefox and a window doesn't open, "
    "try wait and taking another screenshot.\\n"
    "* The screen's resolution is 1000x1000.\\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip "
    "in the center of the element. Don't click boxes on their edges unless "
    'asked.", '
    '"parameters": {"properties": {"action": {"description": '
    '"The action to perform. The available actions are:\\n'
    "* `key`: Performs key down presses on the arguments passed in order, "
    "then performs key releases in reverse order.\\n"
    "* `type`: Type a string of text on the keyboard.\\n"
    "* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate "
    "on the screen.\\n"
    "* `left_click`: Click the left mouse button at a specified (x, y) pixel "
    "coordinate on the screen.\\n"
    "* `left_click_drag`: Click and drag the cursor to a specified (x, y) "
    "pixel coordinate on the screen.\\n"
    "* `right_click`: Click the right mouse button at a specified (x, y) "
    "pixel coordinate on the screen.\\n"
    "* `middle_click`: Click the middle mouse button at a specified (x, y) "
    "pixel coordinate on the screen.\\n"
    "* `double_click`: Double-click the left mouse button at a specified "
    "(x, y) pixel coordinate on the screen.\\n"
    "* `triple_click`: Triple-click the left mouse button at a specified "
    "(x, y) pixel coordinate on the screen.\\n"
    "* `scroll`: Performs a scroll of the mouse scroll wheel.\\n"
    "* `hscroll`: Performs a horizontal scroll.\\n"
    "* `wait`: Wait specified seconds for the change to happen.\\n"
    "* `terminate`: Terminate the current task and report its completion "
    "status.\\n"
    "* `answer`: Answer a question.\\n"
    '* `interact`: Resolve the blocking window by interacting with the user.", '
    '"enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", '
    '"right_click", "middle_click", "double_click", "triple_click", "scroll", '
    '"hscroll", "wait", "terminate", "answer", "interact"], "type": "string"}, '
    '"keys": {"description": "Required only by `action=key`.", '
    '"type": "array"}, '
    '"text": {"description": "Required only by `action=type`, `action=answer` '
    'and `action=interact`.", "type": "string"}, '
    '"coordinate": {"description": "(x, y): The x (pixels from the left edge) '
    "and y (pixels from the top edge) coordinates to move the mouse to. "
    'Required only by `action=mouse_move` and `action=left_click_drag`.", '
    '"type": "array"}, '
    '"pixels": {"description": "The amount of scrolling to perform. Positive '
    "values scroll up, negative values scroll down. Required only by "
    '`action=scroll` and `action=hscroll`.", "type": "number"}, '
    '"time": {"description": "The seconds to wait. Required only by '
    '`action=wait`.", "type": "number"}, '
    '"status": {"description": "The status of the task. Required only by '
    '`action=terminate`.", "type": "string", "enum": ["success", "failure"]}}, '
    '"required": ["action"], "type": "object"}}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>\n\n"
    "# Response format\n\n"
    "Response format for every step:\n"
    "1) Action: a short imperative describing what to do in the UI.\n"
    "2) A single <tool_call>...</tool_call> block containing only the JSON: "
    '{"name": <function-name>, "arguments": <args-json-object>}.\n\n'
    "Rules:\n"
    "- Output exactly in the order: Action, <tool_call>.\n"
    "- Be brief: one for Action.\n"
    "- Do not output anything else outside those two parts.\n"
    "- If finishing, use action=terminate in the tool call."
)

PROMPT_SHA256 = "c81ce4add7fdc174795fed0d197734479154bcade1462ac5e24781d181cb448e"
TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def build_messages(
    instruction: str, history: list[dict], image: str, history_n: int = tier1.HISTORY_IMAGES
) -> list[dict]:
    """The cookbook's `build_messages`, in OpenAI's message format.

    `history` holds one {"output": reply, "image": data URL} per earlier step. The last
    `history_n` steps go in as screenshot and reply turns; the steps before them only as their
    "Action:" lines, under "Previous actions". The current screenshot comes last.
    """
    start = max(0, len(history) - history_n)
    previous = []
    for i, item in enumerate(history[:start]):
        text = item["output"]
        if "Action:" in text and "<tool_call>" in text:
            text = text.split("Action:")[1].split("<tool_call>")[0].strip()
        previous.append(f"Step {i + 1}: {text}")
    prompt = (
        "Please generate the next move according to the UI screenshot, "
        "instruction and previous actions.\n\n"
        f"Instruction: {instruction}\n\n"
        f"Previous actions:\n{chr(10).join(previous) if previous else 'None'}"
    )

    def img(url):
        return {"type": "image_url", "image_url": {"url": url}}

    messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    recent = history[start:]
    for i, item in enumerate(recent):
        content = [img(item["image"])]
        if i == 0:
            content.insert(0, {"type": "text", "text": prompt})
        messages.append({"role": "user", "content": content})
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": item["output"]}]}
        )
    last = [img(image)]
    if not recent:
        last.insert(0, {"type": "text", "text": prompt})
    messages.append({"role": "user", "content": last})
    return messages


def extract_tool_calls(text: str) -> list[dict]:
    """The JSON objects in the reply's <tool_call> blocks. A block that is not JSON is read as a
    Python literal, as the cookbook does, and skipped if that fails too."""
    calls = []
    for block in TOOL_CALL.findall(text):
        block = block.strip()
        try:
            calls.append(json.loads(block))
        except json.JSONDecodeError:
            try:
                calls.append(ast.literal_eval(block))
            except (ValueError, SyntaxError):
                continue
    return [c for c in calls if isinstance(c, dict)]


def to_pixels(point, width: int, height: int) -> tuple[int, int]:
    """A point on GUI-Owl's 0 to 1000 scale to screen pixels, kept on the screen."""
    # BEGIN SOLUTION
    x = round(float(point[0]) / 1000 * width)
    y = round(float(point[1]) / 1000 * height)
    return min(max(x, 0), width - 1), min(max(y, 0), height - 1)
    # END SOLUTION


CLICKS = {
    "left_click": ("left", 1),
    "click": ("left", 1),
    "double_click": ("left", 2),
    "triple_click": ("left", 3),
    "right_click": ("right", 1),
    "middle_click": ("middle", 1),
}


def to_action(args: dict, width: int, height: int) -> dict | None:
    """One `computer_use` call's arguments as a screen action (see screens.py), or None for an
    action this lab does not carry out (`interact`, which asks a person for help)."""
    name = args.get("action")
    if name in CLICKS:
        button, count = CLICKS[name]
        x, y = to_pixels(args["coordinate"], width, height)
        return {"kind": "click", "x": x, "y": y, "button": button, "count": count}
    if name in ("mouse_move", "left_click_drag", "drag"):
        x, y = to_pixels(args["coordinate"], width, height)
        return {"kind": "move" if name == "mouse_move" else "drag", "x": x, "y": y}
    if name == "type":
        return {"kind": "type", "text": str(args.get("text", ""))}
    if name in ("key", "hotkey"):
        return {"kind": "key", "keys": split_keys(args.get("keys", []))}
    if name in ("scroll", "hscroll"):
        # GUI-Owl: positive scrolls up. The screen action: positive scrolls down. A coordinate,
        # if given, is where to scroll (the cookbook moves the mouse there first).
        a = {"kind": "scroll", "clicks": -int(float(args.get("pixels", 1)))}
        if "coordinate" in args:
            a["x"], a["y"] = to_pixels(args["coordinate"], width, height)
        return a
    if name == "wait":
        return {"kind": "wait", "seconds": float(args.get("time", 2))}
    if name in ("terminate", "answer"):
        status = args.get("status", "success")
        return {"kind": "done", "status": status, "text": str(args.get("text", ""))}
    return None


class OwlPolicy:
    """GUI-Owl-1.5 behind the vLLM server. One instance per run: it keeps the run's history."""

    name = "gui-owl"

    def __init__(self, client, history_n: int = tier1.HISTORY_IMAGES):
        self.client, self.history_n = client, history_n
        self.history: list[dict] = []

    def next(self, instruction: str, png: bytes, size: tuple[int, int]) -> Decision:
        url = data_url(png)
        messages = build_messages(instruction, self.history, url, self.history_n)
        text, tokens_in, tokens_out = self.client.chat(messages)
        actions = []
        for call in extract_tool_calls(text):
            try:
                a = to_action(call.get("arguments") or {}, *size)
            except (KeyError, TypeError, ValueError, IndexError):  # a call with missing fields
                a = None
            if a is not None:
                actions.append(a)
        self.history.append({"output": text, "image": url})
        for item in self.history[: -self.history_n]:
            item["image"] = None  # never sent again; a 50-step run would keep 50 screenshots
        return Decision(actions, text, tokens_in, tokens_out, None)
