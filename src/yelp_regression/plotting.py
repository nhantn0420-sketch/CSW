"""Shared matplotlib styling (static PNG figures for the report).

Colour follows the *entity* (model), never its rank. Categorical palette validated for
colour-vision deficiency separation; because several hues are below 3:1 contrast on white,
every figure carries direct labels / axis labels and the numbers are also exported as CSV.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"

# Fixed slot per model alias (validated: blue, orange, aqua, yellow, magenta).
MODEL_COLORS = {
    "mean": "#257de0",
    "ridge": "#f47230",
    "bert": "#00b894",
    "roberta": "#f2a600",
    "distilbert": "#ee7fac",
}
FALLBACK_COLOR = "#6a4ce2"
# Sequential single-hue ramp (light -> dark blue) for ordered rating levels 1..5.
RATING_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
LOSS_HATCH = {"mse": None, "smooth_l1": "///", None: None}


def model_color(alias: str) -> str:
    return MODEL_COLORS.get(alias, FALLBACK_COLOR)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "font.size": 10,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
