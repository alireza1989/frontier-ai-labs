# Starter version of solution/docs.py: write the parts marked TODO.
# (Made from the solution by scripts/make_starter.py.)
"""The document track: messy pages, hand labels, field accuracy and routing.

The brief says to collect 30 messy pages from your own world. I cannot, so `make_pages` draws 30
stand-ins: 10 application forms, 10 invoices and 10 drawings with a dimension table, each with
noise, a slight rotation and blur. Their field values are known because I drew them, so the
labels in step 8 are exact. They are easier than real scans. To use your own pages, put the images
in `pages/` and write `labels.json` in the same format by hand.
"""

from __future__ import annotations

import random
import re

FIELDS = {
    "form": ["name", "address", "form_type"],
    "invoice": ["invoice_no", "vendor", "total"],
    "drawing": ["part", "length_mm", "width_mm"],
}
NAMES = [
    "Mara Lindqvist",
    "Tomas Okafor",
    "Iris Haddad",
    "Jonas Novak",
    "Priya Costa",
    "Liam Tanaka",
]
STREETS = ["12 Birch Lane", "7 Harbour Road", "301 Mill Street", "44 Quarry Way", "9 Elm Court"]
VENDORS = ["Northwind Supplies", "Blue Fern Ltd", "Karst Tooling", "Oak and Iron", "Tidewater Co"]
PARTS = ["bracket", "flange", "spacer", "hinge plate", "mount"]
FORM_TYPES = ["Change of address", "Parking permit", "Library card", "Water meter reading"]


def make_truth(n: int = 30, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        kind = ["form", "invoice", "drawing"][i % 3]
        if kind == "form":
            f = {
                "name": rng.choice(NAMES),
                "address": rng.choice(STREETS),
                "form_type": rng.choice(FORM_TYPES),
            }
        elif kind == "invoice":
            f = {
                "invoice_no": f"INV-{rng.randint(10000, 99999)}",
                "vendor": rng.choice(VENDORS),
                "total": f"{rng.randint(20, 900)}.{rng.randint(0, 99):02d}",
            }
        else:
            f = {
                "part": rng.choice(PARTS),
                "length_mm": str(rng.randint(20, 400)),
                "width_mm": str(rng.randint(10, 200)),
            }
        out.append({"id": f"page{i:02d}", "kind": kind, "fields": f})
    return out


def lines_for(item: dict) -> list[str]:
    f = item["fields"]
    if item["kind"] == "form":
        return [
            "APPLICATION FORM",
            f"Form type: {f['form_type']}",
            f"Name: {f['name']}",
            f"Address: {f['address']}",
            "Signature: ______",
        ]
    if item["kind"] == "invoice":
        return [
            f"INVOICE {f['invoice_no']}",
            f"Vendor: {f['vendor']}",
            "Item   Qty   Price",
            "Parts   3   (see order)",
            f"Total due: {f['total']}",
        ]
    return [
        f"DRAWING - {f['part']}",
        "Scale 1:2   Sheet 1 of 1",
        f"Length: {f['length_mm']} mm",
        f"Width: {f['width_mm']} mm",
        "Tolerance +/- 0.1",
    ]


def render(item: dict, seed: int):
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(seed)
    img = Image.new("L", (640, 420), 245)
    d = ImageDraw.Draw(img)
    for _ in range(900):  # speckle
        x, y = rng.randrange(640), rng.randrange(420)
        d.point((x, y), fill=rng.randint(120, 200))
    for k, line in enumerate(lines_for(item)):
        d.text((40 + rng.randint(-4, 4), 40 + 55 * k + rng.randint(-3, 3)), line, fill=20)
    img = img.rotate(rng.uniform(-2.5, 2.5), fillcolor=245)
    return img.filter(ImageFilter.GaussianBlur(0.6))


def normalise(v: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", str(v).lower())


def field_accuracy(pred: dict, truth: dict) -> dict:
    """Per field: 1 if the prediction matches after lower-casing and dropping punctuation."""
    raise NotImplementedError("TODO: write field_accuracy, see its docstring")


def extract_from_text(kind: str, text: str) -> dict:
    """Pull the fields out of parsed text by their printed labels. This is the small parser's
    extraction step: OCR gives text, labels give fields."""
    pats = {
        "name": r"Name:\s*(.+)",
        "address": r"Address:\s*(.+)",
        "form_type": r"Form type:\s*(.+)",
        "invoice_no": r"INVOICE\s+(\S+)",
        "vendor": r"Vendor:\s*(.+)",
        "total": r"Total due:\s*(\S+)",
        "part": r"DRAWING\s*[-–]\s*(.+)",
        "length_mm": r"Length:\s*(\d+)",
        "width_mm": r"Width:\s*(\d+)",
    }
    out = {}
    for k in FIELDS[kind]:
        m = re.search(pats[k], text)
        if m:
            out[k] = m.group(1).strip()
    return out


def route(pages, small, large, kinds, price_small=0.0, price_large=0.0) -> dict:
    """Run `small(page)` first; send a page to `large(page)` when the small parser did not return
    every field it should. Returns the predictions and what was spent on each parser."""
    preds, n_large = {}, 0
    for p in pages:
        out = small(p)
        if any(not out.get(k) for k in FIELDS[kinds[p]]):
            out = large(p)
            n_large += 1
        preds[p] = out
    return {
        "predictions": preds,
        "pages_to_large": n_large,
        "cost_usd": len(pages) * price_small + n_large * price_large,
    }
