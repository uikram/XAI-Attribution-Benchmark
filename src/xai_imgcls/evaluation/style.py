"""Shared figure style: one palette, one set of mark conventions.

Colour roles are separated by the job they do, which is what keeps the figures
readable for colour-blind readers and in print:

* **categorical** - identity (which class, which model); a fixed slot order that
  is never cycled, so a class keeps its colour across every figure;
* **sequential** - magnitude (confusion counts, attribution strength); a single
  hue running light to dark;
* **diverging** - polarity (signed attributions); two hues with a neutral grey
  midpoint so "no contribution" reads as nothing.

The categorical order was checked for colour-vision-deficiency separation
rather than chosen by eye, and every figure with two or more series carries a
legend so identity is never conveyed by colour alone.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

#: Fixed categorical slots, applied in order and never cycled.
CATEGORICAL: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)

#: Line styles act as a second channel alongside hue.
LINE_STYLES: tuple[str, ...] = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 2)))

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
GRID = "#e4e4e4"
NEUTRAL_MID = "#efefef"

#: Single-hue blue ramp used for count/magnitude matrices.
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "xai_seq_blue",
    ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

#: Single-hue orange ramp for attribution magnitude, so it never collides with
#: the blue used for counts when both appear in one report.
SEQUENTIAL_ORANGE = LinearSegmentedColormap.from_list(
    "xai_seq_orange",
    ["#fff6f0", "#fde0cc", "#fbc49d", "#f9a76d", "#f47230", "#d85c1e", "#b04a18", "#7d3410"],
)

#: Blue to red through a neutral grey, for signed attributions.
DIVERGING = LinearSegmentedColormap.from_list(
    "xai_div",
    ["#0e3d7e", "#2370cd", "#84b9f3", NEUTRAL_MID, "#f5a9a9", "#ec4647", "#9b1c1d"],
)


def overlay_colormap(base: LinearSegmentedColormap | None = None, *, floor: float = 0.0) -> ListedColormap:
    """Return a colormap whose alpha rises with value, for image overlays.

    Encoding magnitude with transparency as well as hue lets the underlying
    photograph show through wherever the attribution is near zero, so the
    overlay cannot imply structure the explanation does not claim.

    Args:
        base: Sequential colormap to take hues from. Defaults to the orange ramp.
        floor: Alpha at value 0, in ``[0, 1]``.

    Returns:
        A 256-entry colormap with a linear alpha ramp.

    """
    source = base or SEQUENTIAL_ORANGE
    colors = source(np.linspace(0.0, 1.0, 256))
    colors[:, -1] = np.linspace(floor, 0.85, 256)
    return ListedColormap(colors, name=f"{source.name}_overlay")


def class_color(index: int) -> str:
    """Return the fixed colour for a class index."""
    return CATEGORICAL[index % len(CATEGORICAL)]


def class_colors(count: int) -> list[str]:
    """Return the first ``count`` categorical slots, in order."""
    return [CATEGORICAL[i % len(CATEGORICAL)] for i in range(count)]


def line_style(index: int) -> str | tuple:
    """Return the line style for a series index."""
    return LINE_STYLES[index % len(LINE_STYLES)]


def apply_style() -> None:
    """Install the project's matplotlib defaults.

    Called by every plotting entry point, so figures look the same whether they
    come from the CLI, the test suite or the web interface.
    """
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": "#c8c8c8",
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",  # "semibold" is absent from DejaVu Sans and logs a warning
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL)),
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.size": 10,
            "image.interpolation": "nearest",
        }
    )


def attribution_display(attribution: np.ndarray, kind: str) -> tuple[np.ndarray, object, float, float]:
    """Choose the colour mapping for an attribution map.

    Args:
        attribution: ``HxW`` map as produced by an explainer.
        kind: ``"heatmap"``, ``"signed"`` or ``"superpixel"``.

    Returns:
        ``(data, colormap, vmin, vmax)``. Signed maps get a diverging colormap
        with limits symmetric about zero, so the neutral grey always sits at
        exactly zero contribution.

    """
    data = np.asarray(attribution, dtype=np.float32)
    if kind in {"signed", "superpixel"}:
        limit = float(np.abs(data).max()) or 1.0
        return data, DIVERGING, -limit, limit
    return data, SEQUENTIAL_ORANGE, 0.0, float(data.max()) or 1.0


def format_percent(value: float, digits: int = 1) -> str:
    """Format a fraction in ``[0, 1]`` as a percentage string."""
    return "n/a" if not np.isfinite(value) else f"{100.0 * value:.{digits}f}%"


def thousands(value: int) -> str:
    """Format an integer with thousands separators."""
    return f"{value:,}"


def legend_labels(names: Sequence[str], values: Sequence[float], unit: str = "") -> list[str]:
    """Build legend labels that carry the number as well as the name.

    Putting the metric in the legend gives identity a second, non-colour channel
    and removes the need to label every point on the curve.
    """
    return [
        f"{name} ({value:.3f}{unit})" if np.isfinite(value) else f"{name} (n/a)"
        for name, value in zip(names, values, strict=False)
    ]
