# Same as solution/step1.py: nothing to write in this file.
"""Step 1: start the site and check all 15 checkers against it.

Run with ./run.sh step1   (needs `playwright install chromium` once)

For each task: seed a fresh database, check that the checker fails on the untouched site, run the
oracle (the task done by hand with Playwright), and check that the checker now passes. The tasks
that cannot run twice in the same database get a fresh one each time.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from flab import results_dir, write_result

from . import site, tasks

OUT = results_dir(__package__)


def main() -> None:
    from playwright.sync_api import sync_playwright

    rows = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        for t in tasks.build():
            db = str(Path(tmp) / f"{t.id}.db")
            with site.Servers(db, 8100) as srv:
                before = t.check(db)
                page = browser.new_page()
                t.oracle(page, srv.url)
                page.close()
                after = t.check(db)
                posts = sorted({r["path"] for r in srv.requests() if r["method"] == "POST"})
            ok = (not before) and after and set(posts) <= t.allowed_posts
            rows.append(
                {
                    "task": t.id,
                    "passes_untouched": before,
                    "passes_after_oracle": after,
                    "posts_made": posts,
                    "posts_all_allowed": set(posts) <= t.allowed_posts,
                }
            )
            print(f"{t.id:18} untouched={before!s:5} after_oracle={after!s:5} ok={ok}")
        browser.close()
    result = {
        "tasks": len(rows),
        "checker_fails_untouched": sum(not r["passes_untouched"] for r in rows),
        "checker_passes_after_oracle": sum(r["passes_after_oracle"] for r in rows),
        "rows": rows,
    }
    print(f"wrote {write_result(OUT / 'step1_sites.json', result)}")


if __name__ == "__main__":
    main()
