import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from flab import plot  # noqa: E402


def test_colors_are_eight_distinct_hex_values():
    assert len(plot.COLORS) == 8
    assert len(set(plot.COLORS)) == 8


def test_use_style_sets_the_color_order():
    plot.use_style()
    colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    assert tuple(colors) == plot.COLORS


def test_save_writes_a_png(tmp_path):
    plot.use_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = plot.save(fig, tmp_path / "figures" / "line.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
