"""One matplotlib style for every figure in the repo.

Call `use_style()` once before plotting, and `save(fig, path)` to write a PNG.

Colours are used in a fixed order (`COLORS`): the first series always gets the first
colour, the second series the second, and so on. The order keeps neighbouring
colours distinct for readers with colour-vision deficiencies. Keep to eight series
or fewer per plot. Fold the rest into "Other" or split into small multiples rather
than letting the colours repeat.

Four of the colours (orange, aqua, yellow, magenta) are pale on white, so never
let colour carry meaning alone: label lines directly or add a legend, and label
the axes. Never put two y-axes on one plot; draw two plots instead.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.figure import Figure

# blue, orange, aqua, yellow, magenta, green, violet, red
COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
INK = "#191919"  # titles and text
INK_SECONDARY = "#666666"  # axis labels, ticks, legend
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

STYLE = {
    "axes.prop_cycle": cycler(color=COLORS),
    "figure.figsize": (6.4, 4.0),
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "text.color": INK,
    "axes.facecolor": "white",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_SECONDARY,
    "axes.labelsize": 10,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "patch.edgecolor": "white",  # a thin white gap between neighbouring bars
    "patch.force_edgecolor": True,
    "patch.linewidth": 1.0,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK_SECONDARY,
}


def use_style() -> None:
    """Apply the repo's plot style to every figure made after this call."""
    matplotlib.rcParams.update(STYLE)


def save(fig: Figure, path: str | Path) -> Path:
    """Save `fig` as an image (PNG unless the suffix says otherwise), then close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
