"""Generate the deterministic vector figures for Lesson 24 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson24.py

The script is self-contained: it constructs every data set from the formulas in
the lesson, checks the key numerical claims, and writes the five vector PDFs.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LIGHT_RED,
    LIGHT_AMBER,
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

OUTDIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data and metric helpers
# ---------------------------------------------------------------------------
def synthetic_scores() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic score set whose cuts at 0.5 and 0.2 reproduce the two tables.

    Positive scores: 40 in (0.5, 1], 17 in (0.2, 0.5], 3 in (0, 0.2].
    Negative scores: 10 in (0.5, 1], 133 in (0.2, 0.5], 797 in (0, 0.2].
    Within each band the scores are evenly spaced at half-offsets.
    """
    bands = [(40, 10, 0.5, 1.0), (17, 133, 0.2, 0.5), (3, 797, 0.0, 0.2)]
    pos: list[float] = []
    neg: list[float] = []
    for n_pos, n_neg, lo, hi in bands:
        pos.extend(lo + (np.arange(n_pos) + 0.5) / n_pos * (hi - lo))
        neg.extend(lo + (np.arange(n_neg) + 0.5) / n_neg * (hi - lo))
    return np.asarray(pos), np.asarray(neg)


def confusion(y: np.ndarray, s: np.ndarray, t: float) -> tuple[int, int, int, int]:
    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    return tp, fp, fn, tn


def metric_values(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    n = tp + fp + fn + tn
    pos = tp + fn
    neg = fp + tn
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / pos if pos else float("nan")
    specificity = tn / neg if neg else float("nan")
    return {
        "n": n,
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": fp / neg,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "npv": tn / (tn + fn) if tn + fn else float("nan"),
    }


def roc_points(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical ROC points as the threshold decreases from +inf to -inf."""
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    pos = ys.sum()
    neg = len(ys) - pos
    tp = np.r_[0, np.cumsum(ys)]
    fp = np.r_[0, np.cumsum(1 - ys)]
    return fp / neg, tp / pos


def pr_points(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision-recall points as the threshold decreases; first point included."""
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    pos = ys.sum()
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / (tp + fp)
    recall = tp / pos
    return recall, precision


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    recall, precision = pr_points(y, s)
    out = 0.0
    prev = 0.0
    for r, p in zip(recall, precision):
        if r > prev:
            out += (r - prev) * p
            prev = r
    return float(out)


def roc_auc_pairwise(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    greater = np.sum(pos[:, None] > neg[None, :])
    ties = np.sum(pos[:, None] == neg[None, :])
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def roc_auc_rank(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney rank formula with average ranks for ties."""
    n = len(s)
    order = np.argsort(s, kind="stable")
    ss = s[order]
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ss[j + 1] == ss[i]:
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    out = np.empty(n, dtype=float)
    out[order] = ranks
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    return float((out[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece_binned(p: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple[float, list[tuple[int, int, float, float]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    total = 0.0
    rows: list[tuple[int, int, float, float]] = []
    for m in range(bins):
        mask = idx == m
        if not mask.any():
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        n_m = int(mask.sum())
        total += (n_m / len(p)) * abs(acc - conf)
        rows.append((m, n_m, conf, acc))
    return float(total), rows


def calibration_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ten true-risk strata with 100 examples each and exact outcome counts."""
    q = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
    p_a = 1.0 / (1.0 + np.exp(-2.0 * (np.log(q) - np.log1p(-q))))
    counts = np.round(100.0 * q).astype(int)
    labels = np.concatenate([np.r_[np.ones(c), np.zeros(100 - c)] for c in counts])
    p_a_ind = np.repeat(p_a, 100)
    return q, p_a, p_a_ind, labels


def proper_losses(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return brier, logloss


# ---------------------------------------------------------------------------
# Figure 1: conceptual confusion matrix and threshold on a score axis
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig = plt.figure(figsize=(7.35, 3.30))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.92, 1.26], wspace=0.16)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    ax.set_xlim(0.0, 3.65)
    ax.set_ylim(3.18, -0.50)

    x0, y0, w, h = 0.92, 0.76, 1.00, 0.90
    cells = [
        (x0, y0, "TP", "hit", LIGHT_GREEN),
        (x0 + w, y0, "FN", "miss", LIGHT_RED),
        (x0, y0 + h, "FP", "false\nalarm", LIGHT_AMBER),
        (x0 + w, y0 + h, "TN", "correct\nreject", LIGHT_BLUE),
    ]
    for cx, cy, main, sub, fill in cells:
        ax.add_patch(Rectangle((cx, cy), w, h, facecolor=fill, edgecolor="white", linewidth=1.6))
        ax.text(cx + w / 2, cy + h / 2 - 0.13, main, ha="center", va="center",
                fontsize=15, fontweight="bold", color=NAVY)
        ax.text(cx + w / 2, cy + h / 2 + 0.21, sub, ha="center", va="center",
                fontsize=7.2, color=GRAY, linespacing=0.95)

    ax.text(x0 + w / 2, y0 - 0.28, "pred. $+$", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 + 1.5 * w, y0 - 0.28, "pred. $-$", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 - 0.09, y0 + h / 2, "actual $+$", ha="right", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 - 0.09, y0 + 1.5 * h, "actual $-$", ha="right", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)

    # A compact reading of the two directions.
    ax.text(x0 + 2 * w + 0.10, y0 + h / 2, r"recall, specificity" + "\n" + r"read rows",
            ha="left", va="center", fontsize=7.8, color=TEAL)
    ax.text(x0 + w, y0 + 2 * h + 0.18, "precision, NPV read columns",
            ha="center", va="center", fontsize=7.8, color=CORAL)
    ax.text(x0 + w, 3.02, "rows fix the truth; columns fix the decision",
            ha="center", va="center", fontsize=8.0, color=GRAY)
    ax.set_title("(a) One table, two readings", loc="left")

    # Threshold strip.
    bx = fig.add_subplot(gs[0, 1])
    pos = np.array([0.22, 0.31, 0.39, 0.46, 0.53, 0.60, 0.67, 0.73, 0.79, 0.85, 0.91, 0.96])
    neg = np.array([0.08, 0.15, 0.22, 0.28, 0.34, 0.41, 0.48, 0.55, 0.62, 0.70, 0.80, 0.88])
    t = 0.60
    tp = int(np.sum(pos >= t))
    fn = int(np.sum(pos < t))
    fp = int(np.sum(neg >= t))
    tn = int(np.sum(neg < t))
    assert (tp, fp, fn, tn) == (7, 4, 5, 8)

    bx.axvspan(t, 1.02, color=LIGHT_BLUE, alpha=0.45, zorder=0)
    bx.axvline(t, color=AMBER, linewidth=1.9, linestyle="--", zorder=4)
    bx.text(t, 1.22, "threshold $t=0.60$", color=AMBER, fontsize=8.8,
            fontweight="bold", ha="center", va="bottom")
    bx.text(0.28, 1.08, "predict $-$", ha="center", va="center", fontsize=8.3, color=GRAY)
    bx.text(0.83, 1.08, "predict $+$", ha="center", va="center", fontsize=8.3, color=BLUE)

    bx.scatter(pos, np.full_like(pos, 0.69), s=50, color=CORAL, edgecolor="white",
               linewidth=0.8, zorder=5)
    bx.scatter(neg, np.full_like(neg, 0.36), s=48, color=STEEL, edgecolor="white",
               linewidth=0.8, zorder=5, marker="s")

    box = dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=LINE_GRAY,
               linewidth=0.7, alpha=0.95)
    bx.text(0.86, 0.88, f"TP = {tp}", ha="center", va="center", fontsize=9.0,
            color=NAVY, fontweight="bold", bbox=box)
    bx.text(0.31, 0.88, f"FN = {fn}", ha="center", va="center", fontsize=9.0,
            color=NAVY, fontweight="bold", bbox=box)
    bx.text(0.86, 0.15, f"FP = {fp}", ha="center", va="center", fontsize=9.0,
            color=NAVY, fontweight="bold", bbox=box)
    bx.text(0.31, 0.15, f"TN = {tn}", ha="center", va="center", fontsize=9.0,
            color=NAVY, fontweight="bold", bbox=box)

    bx.set_xlim(0.0, 1.02)
    bx.set_ylim(0.0, 1.31)
    bx.set_xlabel("score $s(x)$")
    bx.set_ylabel("actual class", color=GRAY)
    bx.set_yticks([0.69, 0.36], ["positives", "negatives"], fontsize=8.6)
    for tick, colour in zip(bx.get_yticklabels(), [CORAL, STEEL]):
        tick.set_color(colour)
    bx.tick_params(axis="y", length=0)
    polish_axes(bx, grid_axis=None)
    bx.spines["left"].set_visible(False)
    bx.set_title("(b) Threshold on a score axis", loc="left")

    save_figure(fig, "lesson24-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: annotated worked example (40/10/20/930)
# ---------------------------------------------------------------------------
def worked() -> None:
    use_style()
    fig = plt.figure(figsize=(7.35, 3.30))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.92, 1.28], wspace=0.16)
    ax = fig.add_subplot(gs[0, 0])
    ax.axis("off")
    ax.set_xlim(0.0, 3.62)
    ax.set_ylim(3.18, -0.32)

    x0, y0, w, h = 0.96, 0.84, 0.98, 0.88
    tp, fp, fn, tn = 40, 10, 20, 930
    cells = [
        (x0, y0, str(tp), "TP", LIGHT_GREEN),
        (x0 + w, y0, str(fn), "FN", LIGHT_RED),
        (x0, y0 + h, str(fp), "FP", LIGHT_AMBER),
        (x0 + w, y0 + h, str(tn), "TN", LIGHT_BLUE),
    ]
    for cx, cy, main, sub, fill in cells:
        ax.add_patch(Rectangle((cx, cy), w, h, facecolor=fill, edgecolor="white", linewidth=1.6))
        ax.text(cx + w / 2, cy + h / 2 - 0.10, main, ha="center", va="center",
                fontsize=15, fontweight="bold", color=NAVY)
        ax.text(cx + w / 2, cy + h / 2 + 0.20, sub, ha="center", va="center",
                fontsize=8, color=GRAY)

    ax.text(x0 + w / 2, y0 - 0.27, "pred. $+$", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 + 1.5 * w, y0 - 0.27, "pred. $-$", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 - 0.09, y0 + h / 2, "actual $+$", ha="right", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(x0 - 0.09, y0 + 1.5 * h, "actual $-$", ha="right", va="center",
            fontsize=9.2, fontweight="bold", color=NAVY)
    # Marginals.
    ax.text(x0 + 2 * w + 0.12, y0 + h / 2, "60", ha="left", va="center",
            fontsize=10, fontweight="bold", color=CORAL)
    ax.text(x0 + 2 * w + 0.12, y0 + 1.5 * h, "940", ha="left", va="center",
            fontsize=10, fontweight="bold", color=STEEL)
    ax.text(x0 + w / 2, y0 + 2 * h + 0.20, "50", ha="center", va="center",
            fontsize=10, fontweight="bold", color=NAVY)
    ax.text(x0 + 1.5 * w, y0 + 2 * h + 0.20, "950", ha="center", va="center",
            fontsize=10, fontweight="bold", color=NAVY)
    ax.text(x0 + w, y0 + 2 * h + 0.58, "row totals 60, 940;  column totals 50, 950",
            ha="center", va="center", fontsize=7.4, color=GRAY)
    ax.set_title("(a) Counts at the chosen threshold", loc="left", fontsize=10.0)

    axb = fig.add_subplot(gs[0, 1])
    names = ["specificity", "accuracy", "balanced acc.", "precision", "recall", "F1"]
    vals = np.array([930 / 940, 970 / 1000, (40 / 60 + 930 / 940) / 2, 0.80, 40 / 60, 8 / 11])
    cols = [STEEL, STEEL, PURPLE, CORAL, TEAL, GREEN]
    y = np.arange(len(names))
    axb.barh(y, vals, color=cols, height=0.62, edgecolor="white", linewidth=0.8, zorder=3)
    for yi, v in zip(y, vals):
        axb.text(v + 0.014, yi, f"{v:.3f}", va="center", ha="left", fontsize=8.7,
                 color=NAVY, fontweight="bold")
    axb.axvline(0.94, color=AMBER, linestyle="--", linewidth=1.1, zorder=2)
    axb.text(0.932, -0.84, "always-negative accuracy 0.940", ha="right", va="center",
             fontsize=7.5, color=AMBER)
    axb.set_yticks(y, names, fontsize=8.6)
    axb.set_xlim(0, 1.12)
    axb.set_ylim(5.62, -1.08)
    axb.set_xlabel("value (0 to 1)")
    axb.set_title("(b) Six summaries of the same four cells", loc="left", fontsize=10.0)
    polish_axes(axb, grid_axis="x")

    save_figure(fig, "lesson24-worked.pdf")


# ---------------------------------------------------------------------------
# Figures 3 and 4: threshold sweep, ROC and PR on the synthetic score set
# ---------------------------------------------------------------------------
def score_data() -> tuple[np.ndarray, np.ndarray]:
    pos, neg = synthetic_scores()
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
    return s, y


def threshold_sweep() -> None:
    use_style()
    s, y = score_data()
    pos = s[y == 1]
    neg = s[y == 0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.95))

    # Grouped bars: class-conditional density inside the three score bands.
    edges = np.array([0.0, 0.2, 0.5, 1.0])
    widths = np.diff(edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    pos_density = np.array([(np.sum((pos >= a) & (pos <= b)) / len(pos)) / w
                            for a, b, w in zip(edges[:-1], edges[1:], widths)])
    neg_density = np.array([(np.sum((neg >= a) & (neg <= b)) / len(neg)) / w
                            for a, b, w in zip(edges[:-1], edges[1:], widths)])
    bar_w = 0.085
    ax1.bar(centres - bar_w, neg_density, width=2 * bar_w, color=STEEL, alpha=0.85,
            edgecolor="white", linewidth=0.7, label=r"negative ($N=940$)")
    ax1.bar(centres + bar_w, pos_density, width=2 * bar_w, color=CORAL, alpha=0.85,
            edgecolor="white", linewidth=0.7, label=r"positive ($P=60$)")
    for t, lab in [(0.2, r"$t=0.20$"), (0.5, r"$t=0.50$")]:
        ax1.axvline(t, color=AMBER, linestyle="--", linewidth=1.15, zorder=1)
        ax1.text(t + 0.015, 5.15, lab, ha="left", va="center", fontsize=8.2,
                 color=AMBER, fontweight="bold")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0, 5.65)
    ax1.set_xticks(centres, ["0–0.2", "0.2–0.5", "0.5–1.0"], fontsize=8.5)
    ax1.set_xlabel("score band")
    ax1.set_ylabel("class-conditional density")
    ax1.set_title("(a) The score bands behind both tables", loc="left")
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.68), fontsize=7.6,
               handlelength=1.2, frameon=True, facecolor="white", edgecolor=LINE_GRAY,
               framealpha=0.95)
    polish_axes(ax1, grid_axis="y")

    t_grid = np.r_[0.0, np.sort(np.unique(s)), 1.0001]
    precision, recall, f1 = [], [], []
    for t in t_grid:
        tp, fp, fn, tn = confusion(y, s, t)
        precision.append(tp / (tp + fp) if tp + fp else np.nan)
        recall.append(tp / (tp + fn))
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    ax2.plot(t_grid, precision, color=CORAL, linewidth=1.7, label="precision", zorder=3)
    ax2.plot(t_grid, recall, color=TEAL, linewidth=1.7, label="recall", zorder=4)
    ax2.plot(t_grid, f1, color=PURPLE, linewidth=1.5, label=r"$F_1$", zorder=5)
    ax2.axhline(0.06, color=LINE_GRAY, linestyle=":", linewidth=1.0)
    ax2.text(0.30, 0.075, "prevalence 0.06", ha="left", va="bottom", fontsize=7.6, color=GRAY,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.9))
    for t, col in [(0.5, STEEL), (0.2, AMBER)]:
        ax2.axvline(t, color=col, linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.scatter([0.5, 0.2], [0.8, 0.285], s=24, color=NAVY, zorder=6)
    note = dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=LINE_GRAY,
                linewidth=0.5, alpha=0.95)
    ax2.annotate("0.50: P .800, R .667", xy=(0.5, 0.8), xytext=(0.56, 0.93),
                 fontsize=7.3, color=NAVY, bbox=note,
                 arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
    ax2.annotate("0.20: P .285, R .950", xy=(0.2, 0.285), xytext=(0.26, 0.44),
                 fontsize=7.3, color=NAVY, bbox=note,
                 arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6))
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.04)
    ax2.set_xlabel("threshold $t$")
    ax2.set_ylabel("metric value")
    ax2.set_title("(b) Every threshold trades the two errors", loc="left")
    ax2.legend(loc="center right", fontsize=7.7, handlelength=1.6, labelspacing=0.25,
               frameon=True, facecolor="white", edgecolor=LINE_GRAY, framealpha=0.95)
    polish_axes(ax2)

    save_figure(fig, "lesson24-threshold.pdf")


def roc_pr() -> None:
    use_style()
    s, y = score_data()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 2.98))

    fpr, tpr = roc_points(y, s)
    auc = roc_auc_pairwise(y, s)
    ax1.plot([0, 1], [0, 1], color=LINE_GRAY, linestyle=":", linewidth=1.1)
    ax1.fill_between(fpr, 0, tpr, color=LIGHT_BLUE, alpha=0.55, zorder=1)
    ax1.plot(fpr, tpr, color=NAVY, linewidth=1.9, zorder=3)
    for t, col in [(0.5, TEAL), (0.2, AMBER)]:
        tp, fp, fn, tn = confusion(y, s, t)
        x, yy = fp / 940, tp / 60
        ax1.scatter([x], [yy], s=30, color=col, edgecolor="white", linewidth=0.7, zorder=5)
    ax1.annotate("t=0.50", xy=(10 / 940, 40 / 60), xytext=(0.10, 0.72),
                 fontsize=7.6, color=TEAL,
                 arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))
    ax1.annotate("t=0.20", xy=(143 / 940, 57 / 60), xytext=(0.29, 0.86),
                 fontsize=7.6, color=AMBER,
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.7))
    ax1.text(0.97, 0.08, "chance ROC-AUC = 0.5", ha="right", va="bottom",
             fontsize=7.6, color=GRAY)
    ax1.text(0.43, 0.61, f"ROC-AUC = {auc:.3f}", fontsize=9.2, color=NAVY,
             fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                          edgecolor=LINE_GRAY, linewidth=0.6))
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.03)
    ax1.set_xlabel("false-positive rate  FPR")
    ax1.set_ylabel("true-positive rate  TPR / recall")
    ax1.set_title("(a) ROC: both class-conditional rates", loc="left")
    polish_axes(ax1)

    rec, prec = pr_points(y, s)
    ap = average_precision(y, s)
    ax2.plot(rec, prec, color=CORAL, linewidth=1.8, zorder=3)
    ax2.axhline(0.06, color=LINE_GRAY, linestyle=":", linewidth=1.1)
    ax2.text(0.02, 0.074, "no-skill AP = prevalence 0.060", ha="left", va="bottom",
             fontsize=7.6, color=GRAY)
    for t, col in [(0.5, TEAL), (0.2, AMBER)]:
        tp, fp, fn, tn = confusion(y, s, t)
        ax2.scatter([tp / 60], [tp / (tp + fp)], s=30, color=col, edgecolor="white",
                    linewidth=0.7, zorder=5)
    ax2.annotate("t=0.50", xy=(40 / 60, 0.80), xytext=(0.26, 0.90), fontsize=7.6, color=TEAL,
                 arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))
    ax2.annotate("t=0.20", xy=(57 / 60, 0.285), xytext=(0.62, 0.40), fontsize=7.6, color=AMBER,
                 arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.7))
    ax2.text(0.97, 0.92, f"AP = {ap:.3f}", fontsize=9.2, color=NAVY, ha="right",
             fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                                          edgecolor=LINE_GRAY, linewidth=0.6))
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.03)
    ax2.set_xlabel("recall  TPR")
    ax2.set_ylabel("precision  PPV")
    ax2.set_title("(b) PR: precision at each recall", loc="left")
    polish_axes(ax2)

    save_figure(fig, "lesson24-roc-pr.pdf")


# ---------------------------------------------------------------------------
# Figure 5: reliability diagram and temperature scaling
# ---------------------------------------------------------------------------
def calibration() -> None:
    use_style()
    q, p_a, p_ind, y = calibration_data()
    q_ind = np.repeat(q, 100)
    ece_a, rows_a = ece_binned(p_ind, y, bins=5)
    ece_b, _ = ece_binned(q_ind, y, bins=5)
    brier_a, ll_a = proper_losses(p_ind, y)
    brier_b, ll_b = proper_losses(q_ind, y)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 3.0))

    ax1.plot([0, 1], [0, 1], color=LINE_GRAY, linestyle=":", linewidth=1.1)
    ax1.scatter(q, q, s=30, color=TEAL, marker="D", edgecolor="white", linewidth=0.7,
                zorder=5, label="temperature-scaled ($T=2$)")
    confs = [r[2] for r in rows_a]
    accs = [r[3] for r in rows_a]
    ax1.plot(confs, accs, color=CORAL, marker="o", markersize=5.2, linewidth=1.5,
             markeredgecolor="white", markeredgewidth=0.6, zorder=4, label="raw model")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.set_xlabel("mean predicted probability (confidence)")
    ax1.set_ylabel("observed positive frequency")
    ax1.set_title("(a) Reliability diagram", loc="left")
    ax1.legend(loc="upper left", fontsize=7.5, handlelength=1.4, labelspacing=0.25)
    ax1.text(0.97, 0.08, f"ECE: raw {ece_a:.3f}  →  scaled {ece_b:.3f}",
             ha="right", va="bottom", fontsize=8.2, color=NAVY, fontweight="bold")
    polish_axes(ax1)

    T = np.linspace(0.25, 4.0, 220)
    logit_a = np.log(p_ind / (1 - p_ind))
    briers, lls = [], []
    for temp in T:
        p_t = 1.0 / (1.0 + np.exp(-logit_a / temp))
        b, ll = proper_losses(p_t, y)
        briers.append(b)
        lls.append(ll)
    axb = ax2.twinx()
    l1, = ax2.plot(T, briers, color=STEEL, linewidth=1.8, label="Brier (left)")
    l2, = axb.plot(T, lls, color=CORAL, linewidth=1.8, linestyle="--", label="log loss (right)")
    ax2.axvline(1.0, color=LINE_GRAY, linestyle=":", linewidth=1.0)
    ax2.axvline(2.0, color=AMBER, linestyle="--", linewidth=1.1)
    ax2.text(1.0, 0.211, "T=1\nraw", ha="center", va="top", fontsize=7.4, color=GRAY)
    ax2.text(2.0, 0.211, "T=2\nscaled", ha="center", va="top", fontsize=7.4, color=AMBER,
             fontweight="bold")
    ax2.scatter([2.0], [brier_b], s=26, color=STEEL, zorder=6, edgecolor="white", linewidth=0.6)
    axb.scatter([2.0], [ll_b], s=26, color=CORAL, zorder=6, edgecolor="white", linewidth=0.6)
    ax2.set_xlim(0.25, 4.0)
    ax2.set_xlabel("temperature $T$")
    ax2.set_ylabel("Brier score", color=STEEL)
    axb.set_ylabel("log loss (nats)", color=CORAL)
    axb.tick_params(axis="y", colors=CORAL)
    ax2.set_title("(b) Temperature scaling", loc="left")
    ax2.grid(axis="x", color="#D9DEE5", linewidth=0.65)
    ax2.grid(axis="y", color="#D9DEE5", linewidth=0.65)
    axb.grid(False)
    for spine in ("top",):
        ax2.spines[spine].set_visible(False)
        axb.spines[spine].set_visible(False)
    ax2.set_ylim(0.160, 0.232)
    axb.set_ylim(0.495, 1.70)
    ax2.legend(handles=[l1, l2], loc="upper right", fontsize=7.5, handlelength=1.6)

    save_figure(fig, "lesson24-calibration.pdf")


# ---------------------------------------------------------------------------
# Verification and entry point
# ---------------------------------------------------------------------------
def verify() -> None:
    s, y = score_data()
    assert len(y) == 1000 and int(y.sum()) == 60
    tp, fp, fn, tn = confusion(y, s, 0.5)
    assert (tp, fp, fn, tn) == (40, 10, 20, 930)
    m = metric_values(tp, fp, fn, tn)
    np.testing.assert_allclose(
        [m["accuracy"], m["precision"], m["recall"], m["specificity"], m["f1"], m["balanced_accuracy"]],
        [0.97, 0.80, 2 / 3, 93 / 94, 8 / 11, 467 / 564],
        rtol=0, atol=1e-12,
    )
    assert abs(m["f1"] - (m["precision"] + m["recall"]) / 2) > 0.005
    assert abs((m["accuracy"] - 0.94) - (tp - fp) / 1000) < 1e-12

    tp2, fp2, fn2, tn2 = confusion(y, s, 0.2)
    assert (tp2, fp2, fn2, tn2) == (57, 143, 3, 797)
    m2 = metric_values(tp2, fp2, fn2, tn2)
    np.testing.assert_allclose(
        [m2["accuracy"], m2["precision"], m2["recall"], m2["specificity"], m2["f1"], m2["balanced_accuracy"]],
        [0.854, 0.285, 0.95, 797 / 940, 57 / 130, (0.95 + 797 / 940) / 2],
        rtol=0, atol=1e-12,
    )

    auc = roc_auc_pairwise(y, s)
    auc_rank = roc_auc_rank(y, s)
    assert abs(auc - auc_rank) < 1e-12
    assert abs(auc - 0.9445921985815603) < 1e-12
    ap = average_precision(y, s)
    assert abs(ap - 0.6709022777709721) < 1e-12
    # Step-wise AP differs from a trapezoidal area under the joined PR points.
    rec, prec = pr_points(y, s)
    trap = np.sum((rec[1:] - rec[:-1]) * (prec[1:] + prec[:-1]) / 2)
    assert abs(trap - 0.6493792216759885) < 1e-12
    assert abs(trap - ap) > 0.01

    # Precision need not fall when the threshold drops: a small counterexample.
    assert 101 / 110 > 1 / 10 and 101 / 110 > 0.9

    # Calibration grid.
    q, p_a, p_ind, ycal = calibration_data()
    assert len(ycal) == 1000 and int(ycal.sum()) == 500
    ece_a, rows = ece_binned(p_ind, ycal, bins=5)
    ece_b, _ = ece_binned(np.repeat(q, 100), ycal, bins=5)
    assert abs(ece_a - 0.08845311691541191) < 1e-12
    assert abs(ece_b) < 1e-12
    ece_10, _ = ece_binned(p_ind, ycal, bins=10)
    assert abs(ece_10 - 0.09825509711343174) < 1e-12
    brier_a, ll_a = proper_losses(p_ind, ycal)
    brier_b, ll_b = proper_losses(np.repeat(q, 100), ycal)
    assert abs(brier_a - 0.178933493754287) < 1e-12
    assert abs(brier_b - 0.1675) < 1e-12
    assert abs(ll_a - 0.5767856995763184) < 1e-12
    assert abs(ll_b - 0.5038289857037785) < 1e-12
    assert len(rows) == 5
    assert abs(rows[0][2] - 0.0443) < 5e-4 and abs(rows[0][3] - 0.15) < 1e-12
    assert abs(rows[2][2] - 0.5) < 1e-12 and abs(rows[2][3] - 0.5) < 1e-12

    # Bootstrap intervals for the synthetic test set (fixed seed, percentile).
    rng = np.random.default_rng(2401)
    B = 2000
    n = len(y)
    aucs, aps, accs, f1s = [], [], [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        yb, sb = y[idx], s[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        aucs.append(roc_auc_rank(yb, sb))
        aps.append(average_precision(yb, sb))
        tp_b, fp_b, fn_b, tn_b = confusion(yb, sb, 0.5)
        accs.append((tp_b + tn_b) / n)
        f1s.append(2 * tp_b / (2 * tp_b + fp_b + fn_b))
    ci_auc = np.percentile(aucs, [2.5, 97.5])
    ci_ap = np.percentile(aps, [2.5, 97.5])
    ci_acc = np.percentile(accs, [2.5, 97.5])
    ci_f1 = np.percentile(f1s, [2.5, 97.5])
    assert abs(ci_auc[0] - 0.9057) < 0.002 and abs(ci_auc[1] - 0.9747) < 0.002
    assert abs(ci_ap[0] - 0.5442) < 0.002 and abs(ci_ap[1] - 0.7939) < 0.002
    assert abs(ci_acc[0] - 0.960) < 0.002 and abs(ci_acc[1] - 0.980) < 0.002
    assert abs(ci_f1[0] - 0.6296) < 0.002 and abs(ci_f1[1] - 0.8148) < 0.002

    print("Lesson 24 numerical checks")
    print(f"  t=0.50: acc {m['accuracy']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
          f"spec {m['specificity']:.4f}  F1 {m['f1']:.4f}  BA {m['balanced_accuracy']:.4f}")
    print(f"  t=0.20: acc {m2['accuracy']:.3f}  P {m2['precision']:.3f}  R {m2['recall']:.3f}  "
          f"spec {m2['specificity']:.4f}  F1 {m2['f1']:.4f}  BA {m2['balanced_accuracy']:.4f}")
    print(f"  ROC-AUC {auc:.6f}   AP {ap:.6f}   trapezoidal PR area {trap:.6f}")
    print(f"  calibration: ECE {ece_a:.6f} -> {ece_b:.6f}; Brier {brier_a:.6f} -> {brier_b:.6f}; "
          f"log loss {ll_a:.6f} -> {ll_b:.6f}")
    print(f"  bootstrap 95% CI accuracy [{ci_acc[0]:.3f}, {ci_acc[1]:.3f}], "
          f"F1 [{ci_f1[0]:.3f}, {ci_f1[1]:.3f}]")
    print(f"  bootstrap 95% CI ROC-AUC [{ci_auc[0]:.3f}, {ci_auc[1]:.3f}], "
          f"AP [{ci_ap[0]:.3f}, {ci_ap[1]:.3f}]")


def main() -> None:
    verify()
    conceptual()
    worked()
    threshold_sweep()
    roc_pr()
    calibration()
    for name in (
        "lesson24-concept.pdf",
        "lesson24-worked.pdf",
        "lesson24-threshold.pdf",
        "lesson24-roc-pr.pdf",
        "lesson24-calibration.pdf",
    ):
        path = OUTDIR / name
        assert path.exists() and path.stat().st_size > 1000
        print(f"wrote {path.name} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
