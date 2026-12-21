"""Deterministic conceptual and numerical figures for Lesson 26 (v2).

Run from ``lessons/v2``::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson26.py

The script writes five vector PDFs beside itself:

* ``lesson26-roadmap.pdf``      the eight-week calendar and its checkpoints;
* ``lesson26-procedure.pdf``    the annotated weekly study loop and its deliverables;
* ``lesson26-time.pdf``         the 80-hour weekly budget and build share;
* ``lesson26-diagnostic.pdf``   the worked diagnostic profile and three routings;
* ``lesson26-adaptation.pdf``   on-plan, one-week slip, 8 h/week squeeze and ahead budgets.

Every number quoted in the lesson is printed to stdout and the key values are
asserted, so rerunning the script is an independent numerical check.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# The shared style helper sets this too; set it before importing Matplotlib so
# that the cache location is explicit and writable in sandboxed sessions.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_style import (  # noqa: E402
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_AMBER,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LIGHT_PURPLE,
    LIGHT_RED,
    LINE_GRAY,
    NAVY,
    PURPLE,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Colours for the five budget lines and the extra extension.
C_READ = STEEL
C_WORKED = "#8FB8E3"
C_BUILD = NAVY
C_RECALL = AMBER
C_WRITE = GREEN
C_EXT = PURPLE

# ---------------------------------------------------------------------------
# Shared budget data (hours)
# ---------------------------------------------------------------------------
# Columns: read (external chapters and videos), worked examples on the sheets,
# build and numeric check, spaced active recall, write-up and planning.
WEEKLY = np.array(
    [
        [3.0, 2.0, 4.0, 0.5, 0.5],  # Week 1
        [3.0, 2.0, 4.0, 0.5, 0.5],  # Week 2
        [2.5, 2.0, 4.5, 0.5, 0.5],  # Week 3
        [2.0, 2.0, 5.0, 0.5, 0.5],  # Week 4
        [3.0, 2.0, 4.0, 0.5, 0.5],  # Week 5
        [2.5, 2.0, 4.5, 0.5, 0.5],  # Week 6
        [2.5, 2.0, 4.5, 0.5, 0.5],  # Week 7
        [1.5, 1.5, 5.5, 0.5, 1.0],  # Week 8
    ],
    dtype=float,
)
COMPONENTS = ("Reading", "Worked", "Build", "Recall", "Write")
TOTALS = WEEKLY.sum(axis=0)
TOTAL_HOURS = float(WEEKLY.sum())

# Alternative budgets: (read, worked, build, recall, write, extension)
ON_PLAN = np.array([20.0, 15.5, 36.0, 4.0, 4.5, 0.0])
SLIP = np.array([10.0, 15.5, 36.0, 4.0, 4.5, 0.0])     # one week (10 h) lost
SQUEEZE = np.array([4.0, 15.5, 36.0, 4.0, 4.5, 0.0])   # 8 h/week = 64 h
AHEAD = np.array([20.0, 15.5, 36.0, 4.0, 4.5, 6.0])    # on plan + 6 h extension

# Diagnostic profiles over pillars: objects (3), slopes (2), distributions (2),
# descent (2), evaluation (1).  The values are marks earned.
PILLARS = ("Objects\nQ1–3", "Slopes\nQ4–5", "Distributions\nQ6–7", "Descent\nQ8–9", "Evaluation\nQ10")
PILLAR_MAX = np.array([3, 2, 2, 2, 1])
PROFILES = {
    "Bridge\n4/10": np.array([1, 1, 1, 1, 0]),
    "Repair\n6/10": np.array([2, 1, 2, 1, 0]),
    "Ready\n7/10": np.array([2, 2, 1, 1, 1]),
}
PILLAR_COLOURS = [BLUE, TEAL, GREEN, PURPLE, AMBER]


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _canvas(width: float, height: float):
    fig = plt.figure(figsize=(width, height), layout="none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, *, fc="white", ec=LINE_GRAY, lw=0.8, rad=1.4, zorder=1, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(ax, start, end, *, color=GRAY, lw=1.25, ms=10, rad=0.0, zorder=5):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arrow)


# ---------------------------------------------------------------------------
# Figure 1: the eight-week roadmap
# ---------------------------------------------------------------------------
def figure_roadmap() -> Path:
    fig, ax = _canvas(9.2, 4.45)
    ax.set_ylim(15.6, 100.0)

    # Week 0 diagnostic gateway.
    _box(ax, 1.2, 92.2, 97.6, 6.6, fc=SOFT_BLUE, ec=STEEL, lw=0.9, rad=1.2)
    ax.text(
        50.0,
        95.5,
        "WEEK 0 · DIAGNOSTIC  —  ten questions in ten minutes  ·  score /10:   "
        "$\\geq$7 build  ·  5–6 targeted repair  ·  0–4 one-week bridge",
        ha="center",
        va="center",
        fontsize=8.7,
        color=NAVY,
    )

    pillars = [
        {
            "weeks": "WEEKS 1–2 · LINEAR ALGEBRA",
            "sub": "Objects and structure",
            "edge": STEEL,
            "fill": "#DCE8F7",
            "week1": ("Week 1 · Shapes & linear maps", "Lessons 1–3", ("Build: matrix products; shape audit",)),
            "week2": ("Week 2 · Eigen, SVD & PCA", "Lessons 4–5   ◆ CP1", ("Build: PCA on your own data",)),
        },
        {
            "weeks": "WEEKS 3–4 · CALCULUS",
            "sub": "Response to change",
            "edge": AMBER,
            "fill": AMBER_FILL,
            "week1": ("Week 3 · Derivative rules", "Lessons 7–8", ("Build: 2-layer derivatives on paper",)),
            "week2": ("Week 4 · Backpropagation", "Lessons 9–11   ◆ CP2", ("Build: NumPy MLP on MNIST",)),
        },
        {
            "weeks": "WEEKS 5–6 · PROBABILITY",
            "sub": "The objective",
            "edge": GREEN,
            "fill": "#E4F1E9",
            "week1": ("Week 5 · Probability basics", "Lessons 12–16", ("Build: sample & fit a distribution",)),
            "week2": ("Week 6 · Likelihood & entropy", "Lessons 17–18   ◆ CP3", ("Build: cross-entropy from scratch",)),
        },
        {
            "weeks": "WEEKS 7–8 · OPTIMISATION",
            "sub": "The descent and its audit",
            "edge": PURPLE,
            "fill": "#EAE4F5",
            "week1": ("Week 7 · Gradient methods", "Lessons 19–21, 23", ("Build: SGD, momentum, Adam", "+ one diverging run")),
            "week2": ("Week 8 · Regularisation & metrics", "Lessons 22, 24–25   ◆ CP4", ("Build: fine-tune a small model",)),
        },
    ]

    for i, pillar in enumerate(pillars):
        x0 = 1.2 + 24.55 * i
        w = 24.0
        _box(ax, x0, 31.6, w, 57.6, fc=pillar["fill"], ec=pillar["edge"], lw=0.9, rad=1.6, zorder=1)
        ax.text(
            x0 + w / 2,
            85.8,
            pillar["weeks"],
            ha="center",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=NAVY,
        )
        ax.text(x0 + w / 2, 82.4, pillar["sub"], ha="center", va="center", fontsize=7.9, color=GRAY)
        # Two week boxes, each with title, lesson tag and one or two build lines.
        for j, (title, lessons, build_lines) in enumerate((pillar["week1"], pillar["week2"])):
            ytop = 79.2 if j == 0 else 54.8
            hbox = 20.4
            _box(
                ax,
                x0 + 0.8,
                ytop - hbox,
                w - 1.6,
                hbox,
                fc="white",
                ec=pillar["edge"],
                lw=0.65,
                rad=1.1,
                zorder=2,
                alpha=0.95,
            )
            cx = x0 + w / 2
            ax.text(cx, ytop - 5.0, title, ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color=NAVY, zorder=3)
            ax.text(cx, ytop - 9.1, lessons, ha="center", va="center", fontsize=7.5,
                    color=GRAY, zorder=3)
            for k, line in enumerate(build_lines):
                ax.text(cx, ytop - 14.0 - 3.9 * k, line, ha="center", va="center", fontsize=7.35,
                        color="#8A5A12", zorder=3)

    # Bottom banner: totals, checkpoints and the recovery rule.
    _box(ax, 1.2, 16.6, 97.6, 10.6, fc=NAVY, ec=NAVY, lw=0.8, rad=1.2)
    ax.text(
        50.0,
        23.7,
        "10 h per week  ·  80 h total  ·  36 h build (45%)  ·  ◆ checkpoints at the end of Weeks 2, 4, 6 and 8",
        ha="center",
        va="center",
        fontsize=8.4,
        color="white",
    )
    ax.text(
        50.0,
        19.3,
        "If a week slips, cut the reading — never the build.   (L = lesson; CP = checkpoint; readings are listed in Table 1.)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#F7E6B8",
    )
    return save_figure(fig, "lesson26-roadmap.pdf")


# ---------------------------------------------------------------------------
# Figure 2: the weekly loop
# ---------------------------------------------------------------------------
def figure_procedure() -> Path:
    fig, ax = _canvas(8.8, 4.15)

    _box(ax, 1.5, 92.0, 97.0, 6.6, fc=SOFT_BLUE, ec=STEEL, lw=0.8, rad=1.2)
    ax.text(
        50.0,
        95.3,
        "Before Week 1: diagnostic (10 min).   Every week: 600 min = 10 h, from preview to signed-off deliverables.",
        ha="center",
        va="center",
        fontsize=8.4,
        color=NAVY,
    )

    boxes = [
        (1.5, 55.0, 30.0, 33.0, "1 · Read & annotate  —  150 min",
         "15 min preview, then chapters/videos.\nOutput: one-page map + three open questions.", STEEL, "#EEF4FC"),
        (35.0, 55.0, 30.0, 33.0, "2 · Worked examples  —  120 min",
         "Read the sheet; cover the solution; redo.\nOutput: derivations + first-error log.", BLUE, "#EEF4FC"),
        (68.5, 55.0, 30.0, 33.0, "3 · Build & check  —  270 min",
         "Code or derive the week's artefact.\nOutput: running build + one numeric check.", NAVY, "#E8EEF7"),
        (68.5, 14.5, 30.0, 33.0, "4 · Active recall  —  3 × 10 min",
         "Closed-book at +1, +3 and +7 days.\nOutput: marked recall log; misses recycled.", AMBER, AMBER_FILL),
        (35.0, 14.5, 30.0, 33.0, "5 · Write-up & plan  —  30 min",
         "20 min: surprise, first error, one question.\n10 min: next week's plan and repair list.", GREEN, "#EAF3EC"),
        (1.5, 14.5, 30.0, 33.0, "6 · Weekly gate  →  next week",
         "Without notes: formula ✓, example ✓, failure ✓.\nBuild passes ✓; five deliverables filed ✓.", PURPLE, "#F0ECF8"),
    ]
    for x, y, w, h, title, body, edge, fill in boxes:
        _box(ax, x, y, w, h, fc=fill, ec=edge, lw=0.9, rad=1.4, zorder=2)
        ax.text(x + w / 2, y + h - 6.3, title, ha="center", va="center", fontsize=8.4,
                fontweight="bold", color=NAVY, zorder=3)
        ax.text(x + w / 2, y + h / 2 - 3.6, body, ha="center", va="center", fontsize=7.45,
                color="#33445A", linespacing=1.5, zorder=3)

    # Flow: 1 -> 2 -> 3, down to 4, back through 5 -> 6, then up to 1.
    _arrow(ax, (31.7, 71.5), (34.8, 71.5))
    _arrow(ax, (65.2, 71.5), (68.3, 71.5))
    _arrow(ax, (83.5, 54.8), (83.5, 47.7))
    _arrow(ax, (68.3, 31.0), (65.2, 31.0))
    _arrow(ax, (34.8, 31.0), (31.7, 31.0))
    _arrow(ax, (16.5, 47.7), (16.5, 54.8))

    ax.text(
        50.0,
        6.0,
        "Retrieval clock inside each week:  study on Day 0  →  +1 day  →  +3 days  →  +7 days  →  next week's cumulative checkpoint.",
        ha="center",
        va="center",
        fontsize=8.1,
        color=GRAY,
    )
    return save_figure(fig, "lesson26-procedure.pdf")


# ---------------------------------------------------------------------------
# Figure 3: weekly time allocation and build share
# ---------------------------------------------------------------------------
def figure_time() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), gridspec_kw={"width_ratios": [1.32, 1.0]})

    ax = axes[0]
    y = np.arange(8)
    colors = [C_READ, C_WORKED, C_BUILD, C_RECALL, C_WRITE]
    left = np.zeros(8)
    for j, (name, color) in enumerate(zip(COMPONENTS, colors)):
        vals = WEEKLY[:, j]
        ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=0.45,
                height=0.68, label=name)
        left += vals
    for i, total in enumerate(left):
        ax.text(total + 0.12, i, f"{total:.1f} h", va="center", ha="left", fontsize=8.0, color=GRAY)
    ax.set_yticks(y)
    ax.set_yticklabels([f"W{i}" for i in range(1, 9)], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 11.4)
    ax.set_xlabel("hours per week", fontsize=9.5)
    ax.axvline(10.0, color=CORAL, lw=1.0, ls="--", zorder=5)
    polish_axes(ax, grid_axis="x")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.47, -0.24), ncol=5, fontsize=7.4,
        handlelength=1.1, columnspacing=1.0, handletextpad=0.4,
    )
    ax.set_title("(a) Weekly budget: 80 h in total, 10 h every week", fontsize=9.6, pad=6)

    ax = axes[1]
    build = WEEKLY[:, 2]
    weeks = np.arange(1, 9)
    ax.bar(weeks, build, color=C_BUILD, width=0.66)
    ax.axhline(4.5, color=AMBER, lw=1.1, ls="--")
    ax.text(1.0, 6.35, "dashed: average 4.5 h = 45% of 80 h", ha="left", va="center",
            fontsize=7.9, color="#8A5A12")
    for w, b in zip(weeks, build):
        ax.text(w, b + 0.13, f"{b:.1f}", ha="center", va="bottom", fontsize=8.0, color=NAVY)
    ax.set_xticks(weeks)
    ax.set_xticklabels([f"W{w}" for w in weeks], fontsize=8.4)
    ax.set_ylim(0, 6.95)
    ax.set_ylabel("build hours", fontsize=9.5)
    polish_axes(ax, grid_axis="y")
    ax.set_title("(b) Build hours rise in Weeks 4 and 8", fontsize=9.6, pad=6)

    return save_figure(fig, "lesson26-time.pdf")


# ---------------------------------------------------------------------------
# Figure 4: the diagnostic blueprint and routing
# ---------------------------------------------------------------------------
def figure_diagnostic() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.5), gridspec_kw={"width_ratios": [1.0, 1.20]})

    # (a) Worked profile: Ready 7/10.
    ax = axes[0]
    earned = PROFILES["Ready\n7/10"]
    missed = PILLAR_MAX - earned
    y = np.arange(len(PILLARS))
    left = np.zeros(len(PILLARS))
    ax.barh(y, earned, left=left, color=PILLAR_COLOURS, edgecolor="white", linewidth=0.5, height=0.62)
    ax.barh(y, missed, left=earned, color="#E3E8EE", edgecolor="white", linewidth=0.5, height=0.62)
    for i, (e, m) in enumerate(zip(earned, missed)):
        ax.text(e / 2 if e > 0 else 0.08, i, str(int(e)), ha="center", va="center",
                fontsize=8.5, color="white" if e > 0 else NAVY, fontweight="bold")
        if m > 0:
            ax.text(e + m / 2 + 0.05, i - 0.30, f"miss {int(m)}", ha="center", va="bottom",
                    fontsize=7.5, color="#8A5A12")
    ax.set_yticks(y)
    ax.set_yticklabels(PILLARS, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 3.55)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("marks earned (out of pillar maximum)", fontsize=9.0)
    polish_axes(ax, grid_axis="x")
    ax.set_title("(a) Worked profile: 7/10 → build\nmissed Q3, Q7, Q9; repair 3 × 20 min in Week 1", fontsize=9.3, pad=5)

    # (b) Three routings.
    ax = axes[1]
    labels = list(PROFILES.keys())
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for j, (name, color) in enumerate(zip(["Objects", "Slopes", "Distributions", "Descent", "Evaluation"],
                                           PILLAR_COLOURS)):
        vals = np.array([PROFILES[label][j] for label in labels], dtype=float)
        ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=0.5, height=0.60, label=name)
        left += vals
    # Unfilled remainder to ten.
    ax.barh(y, 10 - left, left=left, color="#EEF1F5", edgecolor="white", linewidth=0.5, height=0.60)
    for i, (label, total) in enumerate(zip(labels, left)):
        ax.text(total + 0.2, i, f"{int(total)}/10", ha="left", va="center", fontsize=8.3,
                color=NAVY, fontweight="bold")
    ax.axvline(7.0, color=CORAL, lw=1.15, ls="--", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 11.9)
    ax.set_xticks([0, 2, 4, 6, 7, 8, 10])
    ax.set_xlabel("marks earned by pillar (dashed line: build threshold 7/10)", fontsize=8.8)
    polish_axes(ax, grid_axis="x")
    ax.set_title("(b) The score routes the first week", fontsize=9.6, pad=6)
    route_text = ["bridge week before Week 1", "targeted repair inside Week 1", "start the build in Week 1"]
    for i, text in enumerate(route_text):
        ax.text(10.15, i, text, ha="left", va="center", fontsize=7.4, color=GRAY)
    return save_figure(fig, "lesson26-diagnostic.pdf")


# ---------------------------------------------------------------------------
# Figure 5: adaptation of the budget
# ---------------------------------------------------------------------------
def figure_adaptation() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]},
                             layout="none")
    fig.subplots_adjust(left=0.125, right=0.985, top=0.86, bottom=0.30, wspace=0.28)

    ax = axes[0]
    scenarios = [
        ("On plan\n80 h", ON_PLAN),
        ("One-week slip\n70 h", SLIP),
        ("8 h/week squeeze\n64 h", SQUEEZE),
        ("Ahead + extension\n86 h", AHEAD),
    ]
    colors = [C_READ, C_WORKED, C_BUILD, C_RECALL, C_WRITE, C_EXT]
    names = ["Reading", "Worked", "Build", "Recall", "Write", "Extension"]
    y = np.arange(len(scenarios))
    left = np.zeros(len(scenarios))
    for j, (name, color) in enumerate(zip(names, colors)):
        vals = np.array([sc[1][j] for sc in scenarios])
        ax.barh(y, vals, left=left, color=color, edgecolor="white", linewidth=0.5, height=0.62, label=name)
        left += vals
    for i, total in enumerate(left):
        ax.text(total + 0.9, i, f"{total:.0f} h", ha="left", va="center", fontsize=8.3,
                color=NAVY, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in scenarios], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 97)
    ax.set_xlabel("hours over the eight weeks", fontsize=9.3)
    polish_axes(ax, grid_axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, names, loc="lower center", ncol=6, fontsize=7.5, frameon=False,
               handlelength=1.0, columnspacing=0.9, handletextpad=0.35, bbox_to_anchor=(0.5, 0.025))
    ax.set_title("(a) Every variant keeps all 36 build hours", fontsize=9.6, pad=6)

    ax = axes[1]
    deltas = [
        ("One-week slip", SLIP - ON_PLAN, CORAL),
        ("8 h/week squeeze", SQUEEZE - ON_PLAN, AMBER),
        ("Ahead + extension", AHEAD - ON_PLAN, PURPLE),
    ]
    comps = ["Reading", "Worked", "Build", "Recall", "Write", "Extension"]
    yy = np.arange(len(comps))
    width = 0.26
    for k, (label, delta, colour) in enumerate(deltas):
        offs = yy + (k - 1) * width
        ax.barh(offs, delta, height=width * 0.92, color=colour, edgecolor="white", linewidth=0.4,
                label=label)
        for yi, v in zip(offs, delta):
            if abs(v) > 0:
                ax.text(v + (0.45 if v > 0 else -0.45), yi, f"{v:+.0f} h",
                        ha="left" if v > 0 else "right", va="center", fontsize=7.0, color=NAVY)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(comps, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(-21.5, 10.2)
    ax.set_xlabel("change from the 80 h plan (hours)", fontsize=9.3)
    polish_axes(ax, grid_axis="x")
    ax.set_title("(b) Every cut falls on reading", fontsize=9.6, pad=6)
    ax.legend(loc="lower left", fontsize=6.8, handlelength=1.0, borderaxespad=0.2,
              labelspacing=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    return save_figure(fig, "lesson26-adaptation.pdf")


# ---------------------------------------------------------------------------
# Numeric checks printed for the lesson
# ---------------------------------------------------------------------------
def check_values() -> None:
    # Weekly budget.
    assert np.allclose(WEEKLY.sum(axis=1), 10.0)
    assert np.allclose(TOTALS, [20.0, 15.5, 36.0, 4.0, 4.5])
    assert math.isclose(TOTAL_HOURS, 80.0)
    assert np.isclose(TOTALS[2] / TOTAL_HOURS, 0.45)
    print("Weekly budget (read, worked, build, recall, write):", TOTALS.tolist(), "total", TOTAL_HOURS)
    print("Weekly build shares:", np.round(WEEKLY[:, 2] / WEEKLY.sum(axis=1), 4).tolist())

    # Alternative budgets and the protected build.
    assert math.isclose(ON_PLAN.sum(), 80.0)
    assert math.isclose(SLIP.sum(), 70.0)
    assert math.isclose(SQUEEZE.sum(), 64.0)
    assert math.isclose(AHEAD.sum(), 86.0)
    for arr in (SLIP, SQUEEZE, AHEAD):
        assert arr[2] == 36.0
    assert np.allclose(SLIP - ON_PLAN, [-10, 0, 0, 0, 0, 0])
    assert np.allclose(SQUEEZE - ON_PLAN, [-16, 0, 0, 0, 0, 0])
    assert np.allclose(AHEAD - ON_PLAN, [0, 0, 0, 0, 0, 6])
    assert np.isclose(SLIP[0] / SLIP.sum(), 10 / 70)
    assert np.isclose(SQUEEZE[0] / SQUEEZE.sum(), 4 / 64)
    print("Scenarios (on plan, slip, squeeze, ahead):", ON_PLAN.sum(), SLIP.sum(), SQUEEZE.sum(), AHEAD.sum())
    print(f"Slip: build share {SLIP[2] / SLIP.sum():.4f}, reading {SLIP[0] / SLIP.sum():.4f}")
    print(f"Squeeze: build share {SQUEEZE[2] / SQUEEZE.sum():.4f}, reading {SQUEEZE[0] / SQUEEZE.sum():.4f}")

    # Weeks 4-8 under the plan and after the one-week slip.
    weeks4_8 = WEEKLY[3:].sum(axis=0)
    assert np.allclose(weeks4_8, [11.5, 9.5, 23.5, 2.5, 3.0])
    assert math.isclose(weeks4_8.sum(), 50.0)
    slip_weeks4_8 = np.array([1.5, 9.5, 23.5, 2.5, 3.0])
    assert math.isclose(slip_weeks4_8.sum(), 40.0)
    assert np.isclose(slip_weeks4_8[2] / slip_weeks4_8.sum(), 0.5875)
    print("Weeks 4-8 nominal:", weeks4_8.tolist(), "slip reading:", slip_weeks4_8.tolist())
    print("Slip recovery reading per week:", 1.5 / 4)

    # Diagnostic profiles.
    for label, profile in PROFILES.items():
        assert profile.sum() == int(label.split("/")[0][-1])
        assert np.all(profile <= PILLAR_MAX)
    assert PROFILES["Bridge\n4/10"].sum() == 4
    assert PROFILES["Repair\n6/10"].sum() == 6
    assert PROFILES["Ready\n7/10"].sum() == 7
    print("Diagnostic profiles:", {k.replace("\n", " "): int(v.sum()) for k, v in PROFILES.items()})

    # Diagnostic arithmetic.
    assert 768 * 3072 + 3072 == 2_362_368
    assert (3 * 2 - 7) * 2 == -2
    kr_pq = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    kr_qp = 0.9 * math.log(0.9 / 0.5) + 0.1 * math.log(0.1 / 0.5)
    assert np.isclose(kr_pq, math.log(5 / 3))
    assert np.isclose(kr_pq, 0.5108256237659907)
    assert np.isclose(kr_qp, 0.3680642071684971)
    print(f"KL(p||q) = {kr_pq:.9f} nats, KL(q||p) = {kr_qp:.9f} nats")
    # Adam uncorrected step inflation for a stationary gradient.
    b1, b2 = 0.9, 0.999
    factors = {t: (1 - b1**t) / math.sqrt(1 - b2**t) for t in (1, 10, 100, 1000)}
    assert np.isclose(factors[1], 3.1622776601683795)
    assert np.isclose(factors[10], 6.52793123101942)
    print("Adam uncorrected step multipliers:", {k: round(v, 4) for k, v in factors.items()})

    # Original Lesson 26 check contract (s26.py), de-thesised as a toy scorer.
    def score(length: float, fluency: float) -> float:
        return 0.3 * min(length / 200.0, 1.0) + 0.7 * fluency

    good = [score(180, 0.9), score(200, 0.85), score(170, 0.92)]
    bad = [score(180, 0.4), score(200, 0.35), score(170, 0.45)]
    assert all(g > b for g, b in zip(good, bad))
    assert np.allclose(good, [0.900, 0.895, 0.899])
    assert np.allclose(bad, [0.550, 0.545, 0.570])

    def rank(x):
        return np.argsort(np.argsort(x))

    rho = np.corrcoef(rank(good + bad), rank([1, 1, 1, 0, 0, 0]))[0, 1]
    assert rho > 0.7
    assert np.isclose(rho, 0.7714285714285715)
    print("s26 toy scorer good:", [round(v, 4) for v in good], "bad:", [round(v, 4) for v in bad])
    print(f"s26 toy Spearman rho (tie-broken ranks): {rho:.6f}")


def main() -> None:
    use_style()
    paths = [
        figure_roadmap(),
        figure_procedure(),
        figure_time(),
        figure_diagnostic(),
        figure_adaptation(),
    ]
    print("Lesson 26 v2 figures written:")
    for path in paths:
        print(f"  {path.name}")
    check_values()


if __name__ == "__main__":
    main()
