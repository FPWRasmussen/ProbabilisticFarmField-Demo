"""One figure style for every figure of the IFI deck of 7 Dec 2026 (build_ifi_2026-12-07.py).

Font: Liberation Sans, metric-compatible with Arial, the DTEC template's slide font. Each figure is drawn at the size it
fills on the slide (`size`), so the point sizes below are the sizes seen on the slide: labels and panel titles 14 pt,
ticks, legends and notes 12 pt.

Lines: the reference (RANS-AWF, WRF) black, the network blue, PyWake orange, context grey.
Colour maps, the paper's (WakeField3D scripts/paper/common.py DEFICIT_CMAP, TI_CMAP, DIFF_CMAP): velocity deficit and
wind-speed reduction a sequential blue (`SEQ`, its reverse `SEQ_R` for a wind speed), added TI a sequential orange
(`TI_SEQ`), a model minus a reference (either quantity) the orange-white-blue `DIFF` (blue where the first is higher).
A WRF wind-speed change keeps `CHANGE` (RdBu: red slower, blue faster). No viridis. Farms grey. No frame on the top
and right of graphs, maps keep their box.

Use: import deck_style as ds; ds.apply(); fig = plt.figure(figsize=ds.size(lines=2), layout="constrained")
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

FONT = "Liberation Sans"
LABEL, TICK = 14, 12  # pt on the slide
BLACK, BLUE, ORANGE, GREY = "#000000", "#0072B2", "#D55E00", "#8c8c8c"
LIGHT_GREY = "#c8c8c8"  # turbines not involved, shaded bands
FARM, FARM_EDGE = "#a6a6a6", "#6e6e6e"  # farm areas and outlines
LAND = "#e6e6e6"
_BLUE_D, _ORANGE_D = "#00314d", "#5c2600"
SEQ = mpl.colors.LinearSegmentedColormap.from_list("paper_blues", ["#ffffff", "#bcd8ea", BLUE, _BLUE_D])
SEQ_R = SEQ.reversed()
TI_SEQ = mpl.colors.LinearSegmentedColormap.from_list("paper_oranges", ["#ffffff", "#f3cbb0", ORANGE, _ORANGE_D])
DIFF = mpl.colors.LinearSegmentedColormap.from_list("paper_diverging", [_ORANGE_D, ORANGE, "#ffffff", BLUE, _BLUE_D])
CHANGE = mpl.colormaps["RdBu"]

# The slide's figure area (in), as build_ifi_2026-12-07.py and deckkit place it: the content width, below the title
# and one or two text lines, above the footer or above a caption line.
WIDTH = 13.333 - 0.9 - 0.83
TEXT_TOP, LINE_IN, FIG_BOTTOM, CAPTIONED = 1.65, 0.45, 6.95, 6.45


def text_bottom(lines: int) -> float:
    """Bottom (in) of the text box of *lines* short lines under the title."""
    return TEXT_TOP + LINE_IN * lines + 0.15


def size(lines: int = 2, caption: bool = False, width: float = WIDTH) -> tuple[float, float]:
    """Figure size (in) that fills the slide's figure area under *lines* text lines (and above a caption line)."""
    return width, (CAPTIONED if caption else FIG_BOTTOM) - text_bottom(lines)


def apply() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT], "font.size": LABEL,
        "axes.labelsize": LABEL, "axes.titlesize": LABEL, "axes.titlelocation": "left", "axes.titlepad": 6,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": TICK, "legend.frameon": False,
        "figure.titlesize": LABEL,
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.sf": FONT,
        "mathtext.bf": f"{FONT}:bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.edgecolor": "0.25",
        "xtick.color": "0.25", "ytick.color": "0.25", "xtick.labelcolor": "black", "ytick.labelcolor": "black",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 4, "ytick.major.size": 4,
        "lines.linewidth": 2.2, "lines.markersize": 7, "patch.linewidth": 0,
        "savefig.dpi": 300, "figure.dpi": 100,
    })


def map_axes(ax) -> None:
    """A map keeps its full box, thin and grey."""
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color("0.55")
        side.set_linewidth(0.7)


def colorbar(fig, mappable, ax, label: str, **kw):
    """A colour bar with the deck's label size and thin outline."""
    bar = fig.colorbar(mappable, ax=ax, **kw)
    bar.set_label(label, fontsize=LABEL)
    bar.ax.tick_params(labelsize=TICK, width=0.8, length=3)
    bar.outline.set_linewidth(0.6)
    bar.outline.set_edgecolor("0.4")
    return bar


def compass(ax, loc: str = "lower left", size: float = 15.0) -> None:
    """The deck's one wind marker, the paper's (WakeField3D scripts/paper/fig_graph.py `compass`): a white circle
    *size* points across with a thin dark edge and a short arrow well inside it pointing along the wind (+x), in the
    corner *loc* of *ax*, no text."""
    from matplotlib.patches import Circle, FancyArrowPatch
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredDrawingArea

    box = AnchoredDrawingArea(size, size, 0, 0, loc=loc, pad=0.25, borderpad=0.3, frameon=False)
    r = size / 2
    box.da.add_artist(Circle((r, r), 0.95 * r, fc="white", ec="0.2", lw=0.6))
    box.da.add_artist(FancyArrowPatch((0.45 * r, r), (1.55 * r, r), arrowstyle="-|>", mutation_scale=7, lw=1.0,
                                      color="0.2", shrinkA=0, shrinkB=0))
    box.set_zorder(6)
    ax.add_artist(box)


def scale_bar(ax, x, y, length, label: str, color: str = "0.15") -> None:
    ax.plot([x, x + length], [y, y], color=color, lw=2.0, solid_capstyle="butt")
    ax.annotate(label, (x + length / 2, y), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                color=color, fontsize=TICK)


def farm_fill(ax, x, y, mask, **kw) -> None:
    """Grey farm areas from a boolean *mask* on the grid (x, y)."""
    ax.contourf(x, y, np.asarray(mask, float), levels=[0.5, 1.5], colors=[FARM], **kw)
