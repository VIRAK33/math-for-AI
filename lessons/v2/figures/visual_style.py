"""Shared Matplotlib style and save helper for v2 lesson figures."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Palette shared with lesson-v2.sty
NAVY = "#1B3A63"
STEEL = "#2E5C9A"
BLUE = "#2F6DB5"
SOFT_BLUE = "#F2F6FC"
GRAY = "#5B6675"
LINE_GRAY = "#9AA7B8"
AMBER = "#C0892F"
AMBER_FILL = "#FDF6E7"
CORAL = "#D95F59"
GREEN = "#4C956C"
TEAL = "#2A9D8F"
PURPLE = "#7B61A8"
LIGHT_BLUE = "#CBDDF3"
LIGHT_AMBER = "#F7E6B8"
LIGHT_RED = "#F6CDC9"
LIGHT_GREEN = "#CDE8CF"
LIGHT_PURPLE = "#DCD3EF"

BLUE_CMAP = LinearSegmentedColormap.from_list(
    "math_ai_blue", ["#FFFFFF", "#DCE8F7", "#8FB8E3", STEEL, NAVY]
)


def use_style() -> None:
    """Apply the house style. Call once at the top of each figure script."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.labelsize": 10,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": LINE_GRAY,
            "axes.linewidth": 0.8,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "figure.constrained_layout.use": True,
            "axes.grid": True,
            "grid.color": "#D9DEE5",
            "grid.linewidth": 0.65,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "mathtext.fontset": "dejavusans",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "figure.dpi": 150,
        }
    )


def polish_axes(ax, *, grid_axis: str | None = "both") -> None:
    """Remove top/right spines and optionally show only one grid direction."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis is None:
        ax.grid(False)
    elif grid_axis != "both":
        ax.grid(False)
        ax.grid(True, axis=grid_axis)


def save_figure(fig, filename: str, outdir: str | Path | None = None) -> Path:
    """Save a vector PDF beside the figure scripts (or in ``outdir``)."""
    if outdir is None:
        outdir = Path(__file__).resolve().parent
    path = Path(outdir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Creator": "Math for AI v2 figures", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return path
