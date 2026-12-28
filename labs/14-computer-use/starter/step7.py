# Same as solution/step7.py: nothing to write in this file.
"""Step 7: collect 30 messy pages.

Run with ./run.sh step7

I have no pages of my own to use here, so this draws 30 stand-ins (docs.py) into `pages/`:
10 forms, 10 invoices, 10 drawings. They are noisy and slightly rotated, but easier than real
scans. Put your own images in `pages/` instead to run the lab on real documents.
"""

from __future__ import annotations

from pathlib import Path

from flab import results_dir, write_result

from . import docs

OUT = results_dir(__package__)
PAGES = Path("pages")


def main() -> None:
    PAGES.mkdir(exist_ok=True)
    truth = docs.make_truth()
    for i, item in enumerate(truth):
        docs.render(item, seed=i).save(PAGES / f"{item['id']}.png")
    print(f"wrote {len(truth)} pages to {PAGES}/")
    kinds = {k: sum(t["kind"] == k for t in truth) for k in docs.FIELDS}
    result = {"pages": len(truth), "synthetic": True, "kinds": kinds}
    print(f"wrote {write_result(OUT / 'step7_pages.json', result)}")


if __name__ == "__main__":
    main()
