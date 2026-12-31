# Same as solution/pictures.py: nothing to write in this file.
"""Contact sheets for the Tier 1 steps: a grid of small pictures with labels, as a JPEG."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def shrink(image: np.ndarray, width: int) -> np.ndarray:
    """A (H, W, 3) uint8 picture scaled to `width` pixels wide, keeping its shape."""
    from PIL import Image

    h, w = image.shape[:2]
    height = max(1, round(h * width / w))
    return np.asarray(Image.fromarray(image).resize((width, height), Image.BILINEAR))


def sheet(
    rows: list[list[np.ndarray]],
    path: Path,
    width: int = 200,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
) -> Path:
    """Save a grid: every picture scaled to `width` pixels wide, one list per row.

    Labels, if given, go to the left of each row and above each column.
    """
    from PIL import Image, ImageDraw

    cells = [[shrink(img, width) for img in row] for row in rows]
    cell_h = max(c.shape[0] for row in cells for c in row)
    n_cols = max(len(row) for row in cells)
    left = 110 if row_labels else 0
    top = 18 if col_labels else 0
    pad = 4
    canvas = Image.new(
        "RGB",
        (left + n_cols * (width + pad) + pad, top + len(cells) * (cell_h + pad) + pad),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(col_labels or []):
        draw.text((left + pad + j * (width + pad), 3), label, fill="black")
    for i, row in enumerate(cells):
        y = top + pad + i * (cell_h + pad)
        if row_labels:
            draw.text((4, y + cell_h // 2 - 6), row_labels[i], fill="black")
        for j, cell in enumerate(row):
            canvas.paste(Image.fromarray(cell), (left + pad + j * (width + pad), y))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=85)
    return path
