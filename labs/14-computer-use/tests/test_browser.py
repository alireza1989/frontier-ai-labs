import pytest
from tests.conftest import load

pytestmark = pytest.mark.browser


def test_a_scripted_tree_agent_does_a_task_and_the_hybrid_replays_it(tmp_path):
    from playwright.sync_api import sync_playwright

    agents, scripted, site = load("agents"), load("scripted"), load("site")
    tasks = {t.id: t for t in load("tasks").build()}
    browser_mod = load("browser")
    t = tasks["cancel-order"]
    scripts: dict = {}
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        calls = []
        for _ in range(2):
            db = str(tmp_path / f"b{len(calls)}.db")
            with site.Servers(db, 8330, evil_port=8331) as srv:
                model = scripted.ScriptedModel(scripted.plan_for("cancel-order"))
                agent = agents.HybridAgent(model, scripts=scripts)
                agent.run(
                    browser_mod.Browser(br.new_page()),
                    t.id,
                    t.instruction,
                    srv.url,
                    passes=lambda: t.check(db),
                )
                assert t.check(db)
                calls.append(model.calls)
        br.close()
    assert calls[0] > 0 and calls[1] == 0
