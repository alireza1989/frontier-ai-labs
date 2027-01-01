"""Tier 1's parts that need no GPU, no browser and no OSWorld desktop: GUI-Owl's prompt format
and its actions, the API agent's tools, the agent loop, the pyautogui code, the environment
server's protocol (against a stand-in desktop), the result files, and the checks the brief
names for steps 10 and 11.

What these do not test: the model itself, vLLM, Playwright on a real page, and OSWorld's
DesktopEnv. `./run.sh tier1-smoke` checks those on the GPU machine.
"""

import ast
import hashlib
import inspect
import json
import threading
from http.server import HTTPServer

import pytest
from tests.conftest import load

pytestmark = pytest.mark.cpu


# GUI-Owl-1.5's prompt format


def test_the_system_prompt_is_the_cookbooks_unchanged():
    owl = load("owl")
    assert hashlib.sha256(owl.SYSTEM_PROMPT.encode()).hexdigest() == owl.PROMPT_SHA256
    tools = json.loads(owl.SYSTEM_PROMPT.split("<tools>\n")[1].split("\n</tools>")[0])
    actions = tools["function"]["parameters"]["properties"]["action"]["enum"]
    assert {"left_click", "type", "key", "scroll", "terminate"} <= set(actions)
    assert "1000x1000" in owl.SYSTEM_PROMPT  # coordinates on a 0 to 1000 scale


def test_points_on_the_0_to_1000_scale_become_screen_pixels():
    owl = load("owl")
    assert owl.to_pixels([500, 500], 1920, 1080) == (960, 540)
    assert owl.to_pixels([0, 0], 1000, 700) == (0, 0)
    assert owl.to_pixels([1000, 1000], 1000, 700) == (999, 699)  # kept on the screen
    assert owl.to_pixels([250, 100], 1000, 700) == (250, 70)


@pytest.mark.parametrize(
    "args, expected",
    [
        (
            {"action": "left_click", "coordinate": [500, 500]},
            {"kind": "click", "x": 500, "y": 350, "button": "left", "count": 1},
        ),
        (
            {"action": "double_click", "coordinate": [100, 200]},
            {"kind": "click", "x": 100, "y": 140, "button": "left", "count": 2},
        ),
        (
            {"action": "right_click", "coordinate": [100, 200]},
            {"kind": "click", "x": 100, "y": 140, "button": "right", "count": 1},
        ),
        ({"action": "type", "text": "mugs"}, {"kind": "type", "text": "mugs"}),
        ({"action": "key", "keys": ["Control", "a"]}, {"kind": "key", "keys": ["ctrl", "a"]}),
        ({"action": "scroll", "pixels": -3}, {"kind": "scroll", "clicks": 3}),  # down
        (
            {"action": "scroll", "pixels": 2, "coordinate": [500, 500]},
            {"kind": "scroll", "clicks": -2, "x": 500, "y": 350},
        ),
        ({"action": "wait", "time": 1}, {"kind": "wait", "seconds": 1.0}),
        (
            {"action": "terminate", "status": "failure"},
            {"kind": "done", "status": "failure", "text": ""},
        ),
        ({"action": "interact", "text": "help"}, None),
    ],
)
def test_gui_owl_calls_become_screen_actions(args, expected):
    assert load("owl").to_action(args, 1000, 700) == expected


def test_tool_calls_are_read_from_json_or_python_literals_and_bad_blocks_skipped():
    owl = load("owl")
    text = (
        "Action: click the cart\n<tool_call>\n"
        '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [1, 2]}}'
        "\n</tool_call>\n<tool_call>{'name': 'computer_use', 'arguments': {'action': 'wait'}}"
        "</tool_call>\n<tool_call>not a call</tool_call>"
    )
    calls = owl.extract_tool_calls(text)
    assert [c["arguments"]["action"] for c in calls] == ["left_click", "wait"]
    assert owl.extract_tool_calls("no tool call at all") == []


def test_messages_follow_the_cookbook_history():
    owl, tier1 = load("owl"), load("tier1")
    first = owl.build_messages("Buy a pen", [], "data:image/png;base64,AAA")
    assert [m["role"] for m in first] == ["system", "user"]
    assert "Instruction: Buy a pen" in first[1]["content"][0]["text"]
    assert "Previous actions:\nNone" in first[1]["content"][0]["text"]
    history = [
        {"output": f"Action: step {i}\n<tool_call>{{}}</tool_call>", "image": f"img{i}"}
        for i in range(6)
    ]
    msgs = owl.build_messages("Buy a pen", history, "now", history_n=4)
    images = [p for m in msgs for p in m["content"] if p["type"] == "image_url"]
    assert len(images) == 5 <= tier1.IMAGES_PER_PROMPT  # 4 earlier screenshots and the current
    assert images[-1]["image_url"]["url"] == "now"
    text = msgs[1]["content"][0]["text"]
    assert "Step 1: step 0\nStep 2: step 1" in text  # the steps before the image window
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant"] * 4 + ["user"]


class FakeClient:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages):
        self.seen.append(messages)
        return self.replies.pop(0), 100, 10


def owl_reply(action: dict) -> str:
    call = {"name": "computer_use", "arguments": action}
    return f"Action: do it\n<tool_call>\n{json.dumps(call)}\n</tool_call>"


def test_owl_policy_keeps_its_history_and_scales_to_the_screen():
    owl = load("owl")
    client = FakeClient(
        [
            owl_reply({"action": "left_click", "coordinate": [500, 500]}),
            owl_reply({"action": "terminate", "status": "success"}),
        ]
    )
    policy = owl.OwlPolicy(client)
    d = policy.next("task", b"png1", (1920, 1080))
    assert d.actions == [{"kind": "click", "x": 960, "y": 540, "button": "left", "count": 1}]
    assert (d.input_tokens, d.output_tokens, d.cost_usd) == (100, 10, None)
    d = policy.next("task", b"png2", (1920, 1080))
    assert d.actions[0]["kind"] == "done"
    assert len(policy.history) == 2
    assert [m["role"] for m in client.seen[1]] == ["system", "user", "assistant", "user"]


# Replies GUI-Owl-1.5-8B gave on the A100 in the first smoke run (31 December 2026, step 10,
# buy-pen and add-mugs, from the run files in outputs/), and the clicks they became.
RECORDED = [
    (
        'Action: Click the "Cart" link in the navigation bar to navigate to the shopping cart '
        'page.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", '
        '"coordinate": [202, 126]}}\n</tool_call>',
        {"kind": "click", "x": 202, "y": 88, "button": "left", "count": 1},
    ),
    (
        'Action: Click the "Remove Desk lamp" button to remove the desk lamp from the cart.\n'
        '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", '
        '"coordinate": [406, 250]}}\n</tool_call>',
        {"kind": "click", "x": 406, "y": 175, "button": "left", "count": 1},
    ),
]


@pytest.mark.parametrize("text, action", RECORDED)
def test_a_recorded_reply_from_the_real_model_becomes_its_click(text, action):
    """The real model's replies are in the cookbook format, and its 0 to 1000 positions land on
    the page: on step 3's 1000x700 page the nav links sit about 88 px down, and "Cart" starts
    near x = 200 (the body is 736 px wide, centred, with 16 px padding)."""
    owl = load("owl")
    policy = owl.OwlPolicy(FakeClient([text]))
    assert policy.next("task", b"png", (1000, 700)).actions == [action]


def test_osworlds_docker_client_gets_the_longer_timeout(monkeypatch):
    import sys
    import types

    srv, tier1 = load("osworld_server"), load("tier1")
    made = {}

    class DockerClient:
        @classmethod
        def from_env(cls, **kwargs):
            made.update(kwargs)
            return "client"

    fake = types.ModuleType("docker")
    fake.DockerClient = DockerClient
    fake.from_env = DockerClient.from_env
    monkeypatch.setitem(sys.modules, "docker", fake)
    srv.longer_docker_timeout()
    assert fake.from_env() == "client"  # what OSWorld's provider calls
    assert made == {"timeout": tier1.DOCKER_TIMEOUT} and tier1.DOCKER_TIMEOUT > 60


# Screen actions


@pytest.mark.parametrize(
    "action, code",
    [
        (
            {"kind": "click", "x": 5, "y": 6, "button": "left", "count": 2},
            "pyautogui.click(5, 6, clicks=2, button='left')",
        ),
        ({"kind": "move", "x": 5, "y": 6}, "pyautogui.moveTo(5, 6)"),
        ({"kind": "key", "keys": ["ctrl", "s"]}, "pyautogui.hotkey('ctrl', 's')"),
        ({"kind": "key", "keys": ["enter"]}, "pyautogui.press('enter')"),
        ({"kind": "scroll", "clicks": 3}, "pyautogui.scroll(-3)"),  # pyautogui: positive is up
        ({"kind": "scroll", "clicks": -1, "x": 5, "y": 6}, "pyautogui.scroll(1, x=5, y=6)"),
        ({"kind": "wait", "seconds": 60}, "time.sleep(5.0)"),  # cut to MAX_WAIT
    ],
)
def test_actions_become_pyautogui_code(action, code):
    assert load("screens").pyautogui_code(action) == code


def test_typed_text_stays_inside_its_string_literal():
    screens = load("screens")
    text = "it's \"quoted\" \\ and\nnew line'); import os; ('"
    code = screens.pyautogui_code({"kind": "type", "text": text})
    call = ast.parse(code).body[0].value
    assert len(ast.parse(code).body) == 1  # one statement, nothing injected
    assert call.args[0].value == text


def test_keys_in_any_spelling_become_pyautogui_names():
    screens = load("screens")
    assert screens.split_keys("ctrl+shift+T") == ["ctrl", "shift", "t"]
    assert screens.split_keys(["Control", "ArrowLeft"]) == ["ctrl", "left"]
    assert screens.split_keys("Return") == ["enter"]


class FakeMouse:
    def __init__(self, log):
        self.log = log

    def click(self, x, y, button, click_count):
        self.log.append(("click", x, y, button, click_count))

    def wheel(self, dx, dy):
        self.log.append(("wheel", dx, dy))

    def move(self, x, y, steps=1):
        self.log.append(("move", x, y))


class FakeKeyboard:
    def __init__(self, log):
        self.log = log

    def press(self, keys):
        self.log.append(("press", keys))

    def type(self, text):
        self.log.append(("type", text))


class FakePage:
    viewport_size = {"width": 1000, "height": 700}

    def __init__(self):
        self.log = []
        self.mouse, self.keyboard = FakeMouse(self.log), FakeKeyboard(self.log)

    def wait_for_load_state(self):
        pass


class FakeBrowser:
    def __init__(self):
        self.page = FakePage()


def test_the_browser_screen_drives_playwright_with_its_key_names():
    screens = load("screens")
    b = FakeBrowser()
    s = screens.BrowserScreen(b)
    assert s.size == (1000, 700)
    s.do({"kind": "click", "x": 10, "y": 20, "button": "left", "count": 1})
    s.do({"kind": "key", "keys": ["ctrl", "a"]})
    s.do({"kind": "scroll", "clicks": 2})
    s.do({"kind": "type", "text": "hi"})
    s.do({"kind": "scroll", "clicks": -1, "x": 30, "y": 40})
    assert b.page.log == [
        ("click", 10, 20, "left", 1),
        ("press", "Control+a"),
        ("wheel", 0, 200),
        ("type", "hi"),
        ("move", 30, 40),
        ("wheel", 0, -100),
    ]


# The API agent's tools


class FakeModel:
    model = "fake/model"

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, messages, tools):
        self.seen.append(messages)
        return self.replies.pop(0)


def reply(name=None, **args):
    agents = load("agents")
    calls = [{"id": "c1", "name": name, "args": args}] if name else []
    return agents.Reply("", calls, 50, 5, 0.001)


def png(w, h):
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(out, format="PNG")
    return out.getvalue()


def test_api_clicks_are_scaled_from_the_sent_screenshot_to_the_screen():
    oa, screens = load("open_agent"), load("screens")
    model = FakeModel([reply("double_click", x=640, y=360), reply(), reply("done", summary="ok")])
    policy = oa.ToolPolicy(model, sent=(1280, 720))
    d = policy.next("task", png(1920, 1080), (1920, 1080))
    assert d.actions == [{"kind": "click", "x": 960, "y": 540, "button": "left", "count": 2}]
    assert d.cost_usd == 0.001
    sent = model.seen[0][-1]["content"][1]["image_url"]["url"]
    import base64

    assert screens.png_size(base64.b64decode(sent.split(",")[1])) == (1280, 720)
    d = policy.next("task", png(1920, 1080), (1920, 1080))  # no tool call: a nudge, no action
    assert d.actions == [] and policy.messages[-1]["content"] == "Use a tool, or call done."
    d = policy.next("task", png(1920, 1080), (1920, 1080))
    assert d.actions[0]["kind"] == "done"
    full = [m for m in policy.messages if m.get("_obs")]
    assert len(full) == 2  # only the last two screenshots are kept


def test_api_drag_and_scroll_move_the_mouse_first():
    oa = load("open_agent")
    sent, real = (100, 100), (200, 200)
    assert oa.tool_action("drag", {"x": 1, "y": 2, "to_x": 3, "to_y": 4}, sent, real) == [
        {"kind": "move", "x": 2, "y": 4},
        {"kind": "drag", "x": 6, "y": 8},
    ]
    assert oa.tool_action("scroll", {"x": 50, "y": 50, "clicks": 2}, sent, real)[1] == {
        "kind": "scroll",
        "clicks": 2,
    }
    assert oa.scale(100, 100, sent, real) == (199, 199)
    gave_up = oa.tool_action("fail", {"reason": "the site blocks me"}, sent, real)
    assert gave_up == [{"kind": "done", "status": "failure", "text": "the site blocks me"}]


# The loop


class FakeScreen:
    size = (100, 100)

    def __init__(self, fail_on=None):
        self.done, self.fail_on = [], fail_on

    def screenshot(self):
        return b"png"

    def do(self, a):
        if a["kind"] == self.fail_on:
            raise RuntimeError("element not found")
        self.done.append(a)


class ScriptedPolicy:
    name = "scripted"

    def __init__(self, decisions):
        self.decisions = list(decisions)

    def next(self, instruction, png, size):
        screens = load("screens")
        return screens.Decision(self.decisions.pop(0), "reply", 10, 1, None)


def test_the_loop_stops_when_the_policy_is_done_and_counts_model_calls():
    oa = load("open_agent")
    click = {"kind": "click", "x": 1, "y": 1, "button": "left", "count": 1}
    policy = ScriptedPolicy([[click], [], [{"kind": "done", "status": "success"}], [click]])
    agent = oa.ScreenAgent(policy, max_steps=10)
    screen = FakeScreen()
    run = agent.loop(screen, "t", "task")
    assert run.finished and run.steps == 3 and run.model_calls == 3
    assert agent.stop_status == "success" and screen.done == [click]
    assert run.input_tokens == 30 and run.cost_usd is None  # a local model has no price


def test_the_loop_stops_at_the_step_limit_and_records_failed_actions():
    oa = load("open_agent")
    typed = {"kind": "type", "text": "x"}
    agent = oa.ScreenAgent(ScriptedPolicy([[typed]] * 5), max_steps=3)
    run = agent.loop(FakeScreen(fail_on="type"), "t", "task")
    assert not run.finished and run.steps == 3
    assert run.actions[0]["error"] == "element not found"


def test_an_environment_failure_is_not_swallowed():
    oa = load("open_agent")

    class DeadScreen(FakeScreen):
        def do(self, a):
            raise ConnectionRefusedError("server gone")

    agent = oa.ScreenAgent(ScriptedPolicy([[{"kind": "wait", "seconds": 1}]]), max_steps=3)
    with pytest.raises(OSError):
        agent.loop(DeadScreen(), "t", "task")


# The environment server and its client, against a stand-in desktop


class FakeDesktop:
    def __init__(self, shot):
        self.shot, self.actions, self.config = shot, [], None

    def reset(self, task_config):
        self.config = task_config

    def _get_obs(self):
        return {"screenshot": self.shot}

    def step(self, action, pause):
        self.actions.append(action)
        return {"screenshot": self.shot}, 0, action in ("DONE", "FAIL"), {}

    def evaluate(self):
        return 1.0 if self.actions[-1] == "DONE" else 0.0


def test_the_environment_server_and_client_speak_the_same_protocol(monkeypatch):
    srv, screens, tier1 = load("osworld_server"), load("screens"), load("tier1")
    monkeypatch.setattr(tier1, "SETTLE_AFTER_RESET", 0)
    monkeypatch.setattr(tier1, "SETTLE_BEFORE_EVAL", 0)
    desk = FakeDesktop(png(64, 48))
    handler = srv.make_handler(desk, 0, lambda d, t: {"instruction": f"do {d}/{t}"})
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        screen = screens.OSWorldScreen(f"http://127.0.0.1:{httpd.server_address[1]}")
        assert screen.ready()
        assert screen.reset("os", "abc") == "do os/abc"
        assert screen.size == (64, 48)
        screen.do({"kind": "key", "keys": ["ctrl", "s"]})
        screen.finish("success")
        assert desk.actions == ["pyautogui.hotkey('ctrl', 's')", "DONE"]
        assert screen.evaluate() == 1.0
        with pytest.raises(OSError, match="unknown path /nowhere"):  # with the server's message
            screen._post("/nowhere", {}, timeout=5)
    finally:
        httpd.shutdown()


# Result files and the brief's checks


def test_a_run_file_round_trips_and_is_gzipped(tmp_path):
    tier1 = load("tier1")
    path = tier1.write_unit(tmp_path / "a" / "task__r0", {"passed": True, "steps": 3})
    assert path.name == "task__r0.json.gz" and path.read_bytes()[:2] == b"\x1f\x8b"
    assert tier1.read_unit(path)["result"] == {"passed": True, "steps": 3}
    assert "packages" in tier1.read_unit(path)["environment"]
    assert tier1.load_units(tmp_path) == [{"passed": True, "steps": 3}]
    assert tier1.slug("anthropic/claude-haiku-5-5") == "anthropic-claude-haiku-5-5"


def test_step10_uses_the_same_15_tasks_and_step_limit_as_the_api_run():
    """The brief's check for step 10."""
    tier1, tasks, agents = load("tier1"), load("tasks"), load("agents")
    step3 = json.loads(open("results/step3_measure.json").read())["result"]
    pixel_rows = [r for r in step3["rows"] if r["agent"] == "pixels"]
    assert {r["task"] for r in pixel_rows} == {t.id for t in tasks.build()}
    assert len({t.id for t in tasks.build()}) == 15
    default = inspect.signature(agents._Loop.__init__).parameters["max_steps"].default
    assert not tier1.SMALL and tier1.STEP10_MAX_STEPS == default == 20
    assert tier1.STEP10_REPEATS == step3["repeats"] == 3
    assert max(r["steps"] for r in pixel_rows) <= 20


def test_the_open_versus_api_comparison():
    step10 = load("step10")

    def rows(passes):
        return [{"task": t, "passed": p} for t, ps in passes.items() for p in ps]

    api = rows({"a": [1, 1, 1], "b": [1, 0, 0], "c": [0, 0, 0]})
    opn = rows({"a": [1, 0, 0], "b": [1, 1, 0], "c": [0, 0, 0], "extra": [1]})
    c = step10.compare(opn, api)
    assert c["tasks"] == 3  # only tasks both ran
    assert c["api_success_rate"] == pytest.approx(4 / 9)
    assert c["open_success_rate"] == pytest.approx(3 / 9)
    assert c["gap"] == pytest.approx(1 / 9)
    assert (c["tasks_api_better"], c["tasks_open_better"], c["tasks_equal"]) == (1, 1, 1)


def test_the_osworld_slice_is_30_tasks_3_per_domain():
    tier1 = load("tier1")
    tasks = tier1.OSWORLD_TASKS
    assert len(tasks) == len(set(tasks)) == 30
    domains = {}
    for d, _ in tasks:
        domains[d] = domains.get(d, 0) + 1
    assert len(domains) == 10 and set(domains.values()) == {3}
    assert set(tier1.OSWORLD_SMALL_TASKS) <= set(tasks)
    assert tier1.STEP_LIMITS == (15, 50)


def test_every_step11_result_records_its_step_limit(tmp_path, monkeypatch):
    """The brief's check for step 11: the step limit is saved with every result."""
    step11, tier1 = load("step11"), load("tier1")
    monkeypatch.setattr(step11, "UNITS", tmp_path)

    class Screen:
        size = (100, 100)
        finished = None

        def __init__(self, url):
            pass

        def reset(self, domain, task_id):
            return "task"

        def screenshot(self):
            return b"png"

        def do(self, a):
            pass

        def finish(self, status):
            Screen.finished = status

        def evaluate(self):
            return 1.0

    monkeypatch.setattr(step11, "OSWorldScreen", Screen)
    done = {"kind": "done", "status": "success"}
    row = step11.run_one(8200, lambda: ScriptedPolicy([[], [done]]), "m", 15, "os", "t1")
    assert row["max_steps"] == 15 and row["scored"] and row["score"] == 1.0
    assert row["steps"] == 2 and row["finished"] and not row["hit_limit"]
    assert Screen.finished == "success"
    saved = tier1.read_unit(tier1.unit_path(tmp_path / "m" / "limit15" / "os__t1"))["result"]
    assert saved["max_steps"] == 15
    assert not step11.needs_run(tmp_path / "m" / "limit15" / "os__t1")

    class Broken(Screen):
        def reset(self, domain, task_id):
            raise ConnectionResetError("guest did not boot")

    monkeypatch.setattr(step11, "OSWorldScreen", Broken)
    row = step11.run_one(8200, lambda: ScriptedPolicy([]), "m", 50, "os", "t1")
    assert not row["scored"] and "guest did not boot" in row["error"] and row["max_steps"] == 50
    assert step11.needs_run(tmp_path / "m" / "limit50" / "os__t1")  # tried again next time


def test_the_step11_report():
    step11 = load("step11")

    def r(model, limit, task, score, steps, finished, domain="os"):
        return {
            "model": model,
            "max_steps": limit,
            "task": task,
            "domain": domain,
            "score": score,
            "scored": True,
            "steps": steps,
            "finished": finished,
            "hit_limit": not finished and steps >= limit,
            "seconds_agent": 10.0,
            "cost_usd": None if model == "gui-owl" else 0.01,
        }

    rows = [
        r("gui-owl", 15, "a", 0.0, 15, False),
        r("gui-owl", 50, "a", 1.0, 30, True),
        r("gui-owl", 15, "b", 1.0, 5, True, "vlc"),
        r("gui-owl", 50, "b", 0.0, 8, True, "vlc"),
        r("api", 15, "a", 1.0, 10, True),
        r("api", 15, "b", 1.0, 10, True, "vlc"),
        {"model": "api", "max_steps": 50, "task": "a", "scored": False, "error": "boot"},
    ]
    s = step11.summarise(rows)
    owl15 = s["gui-owl @ 15"]
    assert owl15["runs"] == 2 and owl15["mean_score"] == 0.5 and owl15["runs_at_step_limit"] == 1
    assert owl15["mean_score_by_domain"] == {"os": 0.0, "vlc": 1.0}
    assert owl15["total_cost_usd"] is None and s["api @ 15"]["total_cost_usd"] == 0.02
    assert "api @ 50" not in s  # the unscored run is left out
    effect = step11.limit_effect(rows)["gui-owl"]
    assert (effect["up"], effect["down"], effect["same"]) == (["a"], ["b"], 0)
    gap = step11.gaps(rows)["api - gui-owl @ 15"]
    assert gap["tasks"] == 2 and gap["gap"] == pytest.approx(0.5)


def test_the_vllm_command_pins_the_model_and_sends_no_hidden_sampling_defaults():
    serve, tier1 = load("serve"), load("tier1")
    cmd = serve.command()
    assert cmd[cmd.index("--revision") + 1] == tier1.MODEL_REVISION
    assert cmd[cmd.index("--tokenizer-revision") + 1] == tier1.MODEL_REVISION
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"
    assert json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1]) == {"image": 5}
    assert tier1.SAMPLING == {"temperature": 0.6, "top_p": 0.95, "top_k": 40}
    assert len(tier1.MODEL_REVISION) == 40 and len(tier1.OSWORLD_COMMIT) == 40


def test_the_guest_disk_appears_only_when_fully_unzipped(tmp_path):
    import zipfile

    step11 = load("step11")
    archive, target = tmp_path / "Ubuntu.qcow2.zip", tmp_path / "Ubuntu.qcow2"
    data = b"qcow" * 10_000
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("Ubuntu.qcow2", data)
    with pytest.raises(RuntimeError):  # a size that does not match leaves no disk behind
        step11.extract_durably(archive, target, len(data) + 1)
    assert not target.exists() and not (tmp_path / "Ubuntu.qcow2.partial").exists()
    step11.extract_durably(archive, target, len(data))
    assert target.read_bytes() == data


def test_the_cost_cap_counts_saved_runs(tmp_path, monkeypatch):
    step11, tier1 = load("step11"), load("tier1")
    monkeypatch.setattr(step11, "UNITS", tmp_path)
    assert step11.saved_cost("m") == 0.0
    tier1.write_unit(tmp_path / "m" / "limit15" / "os__a", {"cost_usd": 0.25, "scored": True})
    tier1.write_unit(tmp_path / "m" / "limit50" / "os__a", {"cost_usd": 0.5, "scored": False})
    tier1.write_unit(tmp_path / "gui-owl" / "limit15" / "os__a", {"cost_usd": None})
    assert step11.saved_cost("m") == pytest.approx(0.75)  # unscored runs were paid for too
    assert step11.saved_cost("gui-owl") == 0.0
