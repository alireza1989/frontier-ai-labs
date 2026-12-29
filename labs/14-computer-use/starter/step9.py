# Same as solution/step9.py: nothing to write in this file.
"""Step 9: compare parsers and route pages between them.

Status: the small parser (MinerU 4.5.0, local, free) and the large model (claude-haiku-5-5)
ran on 29 December 2026.

    ./run.sh step9 --check          free: checks the scoring and routing code with stub parsers
    ./run.sh step9 --small-only     free: MinerU on every page, field accuracy and seconds per page
    ./run.sh step9 --small mineru --large MODEL --yes   adds the large model and the routing

Small parser: `mineru` converts each page image to text, then the printed labels give the fields
(docs.extract_from_text). Large parser: a vision model through litellm, asked for the fields as
JSON. For each parser the step records field accuracy and cost per page, then routes: every page
goes to the small parser first and to the large one when a field is missing.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from flab import results_dir, write_result

from . import docs

OUT = results_dir(__package__)


MINERU_TIMEOUT_S = 300
TIMED_OUT: list[str] = []


def mineru_text(page: Path) -> str:
    """MinerU's text for one page, or "" if it hangs. On 29 December 2026 mineru-kit stopped
    on one page for 94 minutes using no CPU (it looked like a deadlock, by `ps` and `sample`).
    A page it cannot read counts as a small-parser miss, which routing sends to the large model."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            subprocess.run(
                ["mineru-kit", "parse", str(page), "-o", tmp],
                check=True,
                capture_output=True,
                timeout=MINERU_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            print(f"mineru-kit timed out on {page.name} after {MINERU_TIMEOUT_S} s", flush=True)
            TIMED_OUT.append(page.name)
            return ""
        return "\n".join(p.read_text() for p in sorted(Path(tmp).rglob("*.md")))


LARGE_COSTS: dict[str, float | None] = {}  # page name -> dollars, as litellm prices the call


def vision_fields(model: str, page: Path, kind: str) -> dict:
    import litellm

    b64 = base64.b64encode(page.read_bytes()).decode()
    ask = f"Read this page. Return only JSON with these keys: {docs.FIELDS[kind]}."
    r = litellm.completion(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ask},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=1000,  # room for thinking, which some models do by default before answering
    )
    try:
        LARGE_COSTS[page.name] = litellm.completion_cost(completion_response=r)
    except Exception:  # an unpriced model
        LARGE_COSTS[page.name] = None
    text = r.choices[0].message.content
    try:
        return json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return {}


def score(preds: dict, truth: list[dict]) -> float:
    hits = total = 0
    for t in truth:
        acc = docs.field_accuracy(preds.get(t["id"], {}), t["fields"])
        hits, total = hits + sum(acc.values()), total + len(acc)
    return hits / total


def check() -> dict:
    truth = docs.make_truth()
    kinds = {t["id"]: t["kind"] for t in truth}
    by_id = {t["id"]: t for t in truth}
    perfect = lambda p: dict(by_id[p]["fields"])  # noqa: E731
    flaky = lambda p: {} if int(p[-2:]) % 4 == 0 else dict(by_id[p]["fields"])  # noqa: E731
    routed = docs.route([t["id"] for t in truth], flaky, perfect, kinds, 0.0, 0.01)
    return {
        "perfect_parser_score": score({t["id"]: perfect(t["id"]) for t in truth}, truth),
        "stub_small_parser_score": score({t["id"]: flaky(t["id"]) for t in truth}, truth),
        "stub_routed_score": score(routed["predictions"], truth),
        "pages_sent_to_large": routed["pages_to_large"],
        "note": "stub parsers, no model run",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--small-only", action="store_true")
    ap.add_argument("--small")
    ap.add_argument("--large")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.small_only:
        import time

        truth = json.loads(Path("labels.json").read_text())
        t0, preds = time.time(), {}
        for t in truth:
            text = mineru_text(Path("pages") / f"{t['id']}.png")
            preds[t["id"]] = docs.extract_from_text(t["kind"], text)
        secs = time.time() - t0
        per_kind = {}
        for k in docs.FIELDS:
            sub_ = [t for t in truth if t["kind"] == k]
            per_kind[k] = score(preds, sub_)
        out = {
            "parser": "mineru-kit parse (MinerU 4.5.0, local)",
            "pages": len(truth),
            "field_accuracy": score(preds, truth),
            "field_accuracy_by_kind": per_kind,
            "seconds_per_page": secs / len(truth),
            "cost_per_page_usd": 0.0,
            "pages_with_a_missing_field": sum(
                any(not preds[t["id"]].get(k) for k in t["fields"]) for t in truth
            ),
            "predictions": preds,
        }
        print({k: v for k, v in out.items() if k != "predictions"})
        print(f"wrote {write_result(OUT / 'step9_mineru.json', out)}")
        return
    if a.check or not (a.small and a.large):
        out = check()
        print(out)
        print(f"wrote {write_result(OUT / 'step9_check.json', out)}")
        return
    if not a.yes:
        sys.exit(f"this calls {a.large} on 30 pages (and runs MinerU); add --yes")
    truth = json.loads(Path("labels.json").read_text())
    kinds = {t["id"]: t["kind"] for t in truth}
    page = lambda p: Path("pages") / f"{p}.png"  # noqa: E731
    small = lambda p: docs.extract_from_text(kinds[p], mineru_text(page(p)))  # noqa: E731
    large = lambda p: vision_fields(a.large, page(p), kinds[p])  # noqa: E731
    ids = [t["id"] for t in truth]
    res = {"small": {p: small(p) for p in ids}, "large": {p: large(p) for p in ids}}
    costs = list(LARGE_COSTS.values())
    large_cost = None if None in costs else sum(costs)
    per_page = None if large_cost is None else large_cost / len(ids)
    routed = docs.route(
        ids, lambda p: res["small"][p], lambda p: res["large"][p], kinds, 0.0, per_page or 0.0
    )
    write_result(
        OUT / "step9_parsers.json",
        {
            "small_score": score(res["small"], truth),
            "large_score": score(res["large"], truth),
            "routed_score": score(routed["predictions"], truth),
            "pages_to_large": routed["pages_to_large"],
            "large_model": a.large,
            "large_cost_usd_all_pages": large_cost,
            "large_cost_per_page_usd": per_page,
            "routed_cost_usd_at_that_rate": None if per_page is None else routed["cost_usd"],
            "small_pages_timed_out": TIMED_OUT,
        },
    )


if __name__ == "__main__":
    main()
