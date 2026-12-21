"""Deterministic vector figures for Lesson 15 (v2).

Lesson 15: Conditioning, Independence, and Bayes' Theorem.

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson15.py

The script writes five vector PDFs beside it:

    lesson15-conceptual.pdf     conditional mosaic and renormalisation
    lesson15-procedure.pdf      annotated 100-email table and Bayes pipeline
    lesson15-posterior.pdf      posterior vs prevalence; positive-test decomposition
    lesson15-natural-tree.pdf   natural-frequency tree for the screening test
    lesson15-classifier.pdf     precision vs prevalence; per-class confusion table

All numbers are deterministic; no random sampling is used.  Every numerical
value quoted in the lesson is asserted in ``check_ledger`` so that the prose,
tables and figures cannot drift apart.
"""
from __future__ import annotations

import os
from pathlib import Path

# Set the cache before visual_style imports Matplotlib; keep PDF metadata fixed.
os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "mathai-v2-mpl"))
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")

import numpy as np

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LIGHT_RED,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUTDIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Ledger: every number used in the text, tables and figures
# ---------------------------------------------------------------------------
def ppv(pi, sens, spec):
    """Positive predictive value: P(disease | positive)."""
    pi = np.asarray(pi, dtype=float)
    return sens * pi / (sens * pi + (1.0 - spec) * (1.0 - pi))


def check_ledger() -> None:
    # 100-email worked example.
    counts = np.array([[21, 4], [9, 66]], dtype=float)
    assert counts.sum() == 100
    assert np.allclose(counts.sum(axis=1), [25, 75])
    assert np.allclose(counts.sum(axis=0), [30, 70])
    p_spam, p_free = 30 / 100, 25 / 100
    lik_spam, lik_ham = 21 / 30, 4 / 70
    assert np.isclose(lik_spam, 0.70)
    assert np.isclose(lik_ham, 2 / 35)
    assert np.isclose(lik_ham, 0.05714285714285714)
    evidence = lik_spam * p_spam + lik_ham * (1 - p_spam)
    assert np.isclose(evidence, 0.25)
    post = 21 / 25
    assert np.isclose(post, 0.84)
    assert np.isclose(lik_spam * p_spam / evidence, post)
    assert np.isclose(lik_spam / lik_ham, 49 / 4)
    assert np.isclose((lik_spam / lik_ham) * (p_spam / (1 - p_spam)), 21 / 4)
    assert np.isclose(post, (21 / 4) / (1 + 21 / 4))
    assert np.isclose(4 / 25, 0.16)
    assert np.isclose(9 / 75, 0.12)

    # Original 5% ham-likelihood variant (a distinct scenario).
    evidence_5 = 0.70 * 0.30 + 0.05 * 0.70
    assert np.isclose(evidence_5, 0.245)
    assert np.isclose(0.21 / evidence_5, 6 / 7)

    # Original S15 check: balanced prior, likelihoods (0.8, 0.3).
    prior_s15 = np.array([0.5, 0.5])
    lik_s15 = np.array([0.8, 0.3])
    scores = prior_s15 * lik_s15
    assert np.allclose(scores, [0.4, 0.15])
    assert np.isclose(scores.sum(), 0.55)
    post_s15 = scores / scores.sum()
    assert np.allclose(post_s15, [8 / 11, 3 / 11])
    assert np.isclose(post_s15.sum(), 1.0)

    # Screening test: prevalence 1%, sensitivity 99%, specificity 95%.
    pi, sens, spec = 0.01, 0.99, 0.95
    assert np.isclose(ppv(pi, sens, spec), 1 / 6)
    per10k = 10_000 * pi
    tp, fn = 0.99 * per10k, 0.01 * per10k
    fp, tn = 0.05 * (10_000 - per10k), 0.95 * (10_000 - per10k)
    assert np.allclose([tp, fn, fp, tn], [99, 1, 495, 9405])
    assert np.isclose(tp + fp, 594)
    assert np.isclose(tp / (tp + fp), 1 / 6)
    assert np.isclose(fp / tp, 5.0)
    assert np.isclose(sens / (1 - spec), 19.8)
    assert np.isclose((sens / (1 - spec)) * (pi / (1 - pi)), 1 / 5)
    assert np.isclose(ppv(0.05, sens, spec), 495 / 970)
    assert np.isclose(ppv(0.10, sens, spec), 0.6875)
    assert np.isclose(ppv(0.50, sens, spec), 4950 / 5200)
    assert np.isclose(ppv(0.001, sens, spec), 9.9 / 509.4)
    # Prevalence at which the 99%/95% test reaches PPV = 0.5.
    assert np.isclose(0.05 / (0.99 + 0.05), 0.05 / 1.04)
    assert np.isclose(ppv(0.05 / 1.04, sens, spec), 0.5)
    # Specificity needed for PPV >= 0.5 at 1% prevalence with 99% sensitivity.
    assert np.isclose(1 - (sens * pi) / (1 - pi), 0.99)

    # Classifier: sensitivity 90%, specificity 90%.
    for prev, expected in [(0.01, 1 / 12), (0.10, 0.5), (0.50, 0.9)]:
        assert np.isclose(ppv(prev, 0.9, 0.9), expected)
    assert np.allclose([90, 10, 90, 810], [0.9 * 100, 0.1 * 100, 0.1 * 900, 0.9 * 900])
    assert np.isclose((90 + 810) / 1000, 0.9)
    assert np.isclose(90 / 180, 0.5)
    assert np.isclose(810 / 820, 0.9878048780487805)

    # Naive Bayes spam filter and its log-odds route.
    assert np.isclose(0.21 / 0.245, 6 / 7)
    assert np.isclose(np.log(0.70 / 0.05), np.log(14))
    assert np.isclose(np.log(0.30 / 0.70) + np.log(14), np.log(6))
    assert np.isclose(np.log(0.21) - np.log(0.035), np.log(6))
    assert np.isclose((0.21 / 0.9 - 0.21) / 0.70, 1 / 30)
    assert np.isclose(ppv(0.30, 0.70, 1 - 0.05), 6 / 7)
    assert np.isclose(6 * 2 / (6 * 2 + 1), 12 / 13)

    # Simpson's paradox table.
    assert np.isclose(90 / 100, 0.90) and np.isclose(81 / 100, 0.81)
    assert np.isclose(10 / 100, 0.10) and np.isclose(4 / 50, 0.08)
    assert np.isclose(100 / 200, 0.50) and np.isclose(85 / 150, 0.5666666666666667)
    assert np.isclose(0.5 * 0.90 + 0.5 * 0.10, 0.50)
    assert np.isclose(0.5 * 0.81 + 0.5 * 0.08, 0.445)
    assert np.isclose((0.81 + 0.08) / 2, 0.445)

    # Screening exercise: prevalence 0.5%, sensitivity 95%, specificity 98%.
    assert np.isclose(ppv(0.005, 0.95, 0.98), 475 / 2465)
    assert np.isclose(475 / 2465, 95 / 493)
    assert np.isclose(1990 / 475, 398 / 95)
    assert np.isclose(1 - (0.95 * 0.005) / 0.995, 0.9952261306532664)

    # Prior-shift exercise: pi0 = 0.10, pi1 = 0.02, old score 0.5.
    old_prior_odds = 0.10 / 0.90
    lr_at_half = 1.0 / old_prior_odds
    assert np.isclose(lr_at_half, 9.0)
    new_post = (lr_at_half * (0.02 / 0.98)) / (1 + lr_at_half * (0.02 / 0.98))
    assert np.isclose(new_post, 9 / 58)
    assert np.isclose(9 / 58, 0.15517241379310345)
    assert np.isclose(49 / 58, 0.8448275862068966)
    assert np.isclose((49 / 58) / (1 - 49 / 58) * (9 / 49), 1.0)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def _rounded(ax, x, y, w, h, fc, ec, lw=1.1, z=2, rounding=1.2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={rounding}",
            linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z,
        )
    )


def _arrow(ax, start, end, color=GRAY, lw=1.05, rad=0.0, z=1):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=9,
            linewidth=lw, color=color, zorder=z,
            connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1,
        )
    )


# ---------------------------------------------------------------------------
# Figure 1: conditional mosaic and renormalisation
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )

    # (a) Spine plot: column width = marginal; height inside column = conditional.
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1.22)
    ax_a.axis("off")
    fw = 0.25
    ax_a.add_patch(Rectangle((0, 0), fw, 0.84, facecolor=STEEL, edgecolor="white",
                             linewidth=1.2, zorder=2))
    ax_a.add_patch(Rectangle((0, 0.84), fw, 0.16, facecolor=LIGHT_BLUE, edgecolor="white",
                             linewidth=1.2, zorder=2))
    ax_a.add_patch(Rectangle((fw, 0), 1 - fw, 0.12, facecolor=STEEL, edgecolor="white",
                             linewidth=1.2, zorder=2))
    ax_a.add_patch(Rectangle((fw, 0.12), 1 - fw, 0.88, facecolor=LIGHT_BLUE, edgecolor="white",
                             linewidth=1.2, zorder=2))
    ax_a.add_patch(Rectangle((0, 0), fw, 1.0, facecolor="none", edgecolor=CORAL,
                             linewidth=1.9, zorder=4))

    ax_a.text(0.125, 0.42, "21 spam\n84% of free", ha="center", va="center",
              color="white", fontsize=8.3, fontweight="bold", linespacing=1.25)
    ax_a.text(0.125, 0.92, "4 ham\n16%", ha="center", va="center",
              color=NAVY, fontsize=7.9, linespacing=1.15)
    ax_a.text(0.625, 0.06, "9 spam · 12% of not free", ha="center", va="center",
              color="white", fontsize=8.1, fontweight="bold")
    ax_a.text(0.625, 0.56, "66 ham\n88% of not free", ha="center", va="center",
              color=NAVY, fontsize=8.3, linespacing=1.25)
    ax_a.text(0.125, 1.12, "free\n25 e-mails (25%)", ha="center", va="bottom",
              color=CORAL, fontsize=8.0, fontweight="bold", linespacing=1.15)
    ax_a.text(0.625, 1.12, "not free\n75 e-mails (75%)", ha="center", va="bottom",
              color=NAVY, fontsize=8.0, fontweight="bold", linespacing=1.15)
    ax_a.text(0.5, -0.055, "height = conditional probability; width = marginal probability",
              ha="center", va="top", color=GRAY, fontsize=7.8)
    ax_a.set_title("(a) Conditional mosaic of 100 e-mails", fontsize=9.8)

    # (b) Before and after conditioning.
    y = [1, 0]
    spam = np.array([0.30, 0.84])
    ham = 1.0 - spam
    ax_b.barh(y, spam, height=0.46, color=STEEL, edgecolor="white", linewidth=1.0)
    ax_b.barh(y, ham, left=spam, height=0.46, color=LIGHT_BLUE, edgecolor="white",
              linewidth=1.0)
    ax_b.text(0.15, 1, "spam 30%", ha="center", va="center", color="white",
              fontsize=8.1, fontweight="bold")
    ax_b.text(0.65, 1, "ham 70%", ha="center", va="center", color=NAVY, fontsize=8.1)
    ax_b.text(0.42, 0, "spam 84%", ha="center", va="center", color="white",
              fontsize=8.2, fontweight="bold")
    ax_b.annotate("ham 16%", xy=(0.92, 0.21), xytext=(0.92, 0.31),
                  ha="center", va="bottom", color=NAVY, fontsize=7.2,
                  arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.6))
    ax_b.set_yticks(y, ["all 100 e-mails", "free e-mails only (25)"], fontsize=8.0)
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(-0.58, 1.58)
    ax_b.set_xlabel("probability within the row", fontsize=9)
    ax_b.set_title("(b) Conditioning renormalises", fontsize=9.8)
    polish_axes(ax_b, grid_axis="x")

    save_figure(fig, "lesson15-conceptual.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 2: annotated worked table and Bayes pipeline
# ---------------------------------------------------------------------------
def procedure() -> None:
    use_style()
    fig = plt.figure(figsize=(7.2, 3.55))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.42, 1.0], hspace=0.16)

    # --- annotated table ---------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 104)
    ax.axis("off")
    xs = [2, 32, 52, 72, 92]       # label, spam, ham, total
    ys = [0, 24, 50, 76, 96]       # total, not free, free, header
    header_fc = "#DCE4F0"

    for j in range(4):
        for i in range(4):
            x0, x1 = xs[j], xs[j + 1]
            y0, y1 = ys[i], ys[i + 1]
            if i == 3:
                fc = header_fc
            elif j == 3:
                fc = SOFT_BLUE
            elif i == 2 and j == 1:
                fc = AMBER_FILL
            elif i == 0 and j == 0:
                fc = SOFT_BLUE
            else:
                fc = "white"
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc,
                                   edgecolor="white", linewidth=1.1, zorder=2))

    ax.text(17, 86, "count / probability", ha="center", va="center",
            fontsize=7.4, color=GRAY)
    for j, name in zip((1, 2, 3), ("spam", "ham", "total")):
        ax.text((xs[j] + xs[j + 1]) / 2, 86, name, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=NAVY)
    row_labels = {0: "total", 1: "not free", 2: "free"}
    for i, name in row_labels.items():
        ax.text(17, (ys[i] + ys[i + 1]) / 2, name, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=NAVY)

    cells = {
        (2, 1): ("21", "0.21"), (2, 2): ("4", "0.04"), (2, 3): ("25", "0.25"),
        (1, 1): ("9", "0.09"), (1, 2): ("66", "0.66"), (1, 3): ("75", "0.75"),
        (0, 1): ("30", "0.30"), (0, 2): ("70", "0.70"), (0, 3): ("100", "1.00"),
    }
    for (i, j), (count, prob) in cells.items():
        cx, cy = (xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
        ax.text(cx, cy + 3.6, count, ha="center", va="center", fontsize=9.2,
                fontweight="bold", color=NAVY)
        ax.text(cx, cy - 4.8, prob, ha="center", va="center", fontsize=7.2,
                color=GRAY)

    # Highlight the conditioning row and the joint cell.
    ax.add_patch(FancyBboxPatch((1.2, 49.2), 91.4, 27.6,
                                boxstyle="round,pad=0.0,rounding_size=1.0",
                                facecolor="none", edgecolor=CORAL, linewidth=1.6,
                                zorder=5))
    ax.add_patch(FancyBboxPatch((31.2, 51.2), 20.6, 23.6,
                                boxstyle="round,pad=0.0,rounding_size=0.9",
                                facecolor="none", edgecolor=AMBER, linewidth=1.4,
                                zorder=6))

    # Summary box at right.
    _rounded(ax, 95.5, 19, 21.5, 71, SOFT_BLUE, BLUE, lw=0.9, z=2, rounding=1.2)
    summary = [
        "one cell, three totals",
        r"joint: $21/100=0.21$",
        r"condition: $21/25=0.84$",
        r"likelihood: $21/30=0.70$",
        r"evidence: $25/100=0.25$",
    ]
    ax.text(106.25, 82.5, summary[0], ha="center", va="center", fontsize=7.4,
            fontweight="bold", color=BLUE)
    for k, line in enumerate(summary[1:]):
        ax.text(106.25, 71 - k * 11.5, line, ha="center", va="center",
                fontsize=7.1, color=NAVY)

    ax.set_title("Annotated worked table: condition on the outlined row", fontsize=9.4,
                 loc="left", pad=3)

    # --- Bayes pipeline ----------------------------------------------------
    axb = fig.add_subplot(gs[1])
    axb.set_xlim(0, 100)
    axb.set_ylim(0, 40)
    axb.axis("off")
    boxes = [
        ("prior", [r"$p(\mathrm{spam})$", r"$=30/100$", r"$=0.30$"], LIGHT_BLUE, STEEL),
        ("likelihood", [r"$p(\mathrm{free}\mid\mathrm{spam})$", r"$=21/30$", r"$=0.70$"], SOFT_BLUE, STEEL),
        ("joint", [r"$0.30\times0.70$", r"$=0.21$"], AMBER_FILL, AMBER),
        ("evidence", [r"$p(\mathrm{free})=25/100$", r"$=0.25$"], LIGHT_GREEN, TEAL),
        ("posterior", [r"$0.21/0.25$", r"$=0.84$"], LIGHT_BLUE, BLUE),
    ]
    w, y0, h = 18.0, 9.0, 26.0
    for k, (heading, lines, fc, ec) in enumerate(boxes):
        x0 = 0.5 + 20.0 * k
        _rounded(axb, x0, y0, w, h, fc, ec, lw=1.05, z=2, rounding=1.1)
        axb.text(x0 + w / 2, y0 + h - 4.8, heading, ha="center", va="center",
                 fontsize=8.1, fontweight="bold", color=NAVY, zorder=3)
        if len(lines) == 3:
            yl = [y0 + 15.2, y0 + 9.8, y0 + 4.4]
        else:
            yl = [y0 + 13.4, y0 + 7.4]
        for line, yy in zip(lines, yl):
            axb.text(x0 + w / 2, yy, line, ha="center", va="center",
                     fontsize=7.2, color=NAVY, zorder=3)
    for k, op in enumerate(("×", "=", "÷", "→")):
        axb.text(19.5 + 20.0 * k, y0 + h / 2, op, ha="center", va="center",
                 fontsize=12.5, color=GRAY, fontweight="bold")
    axb.text(50, 3.2,
             r"odds route: prior odds $3:7$ $\times$ likelihood ratio $49:4$ $=$ $21:4$ $\longrightarrow$ posterior $21/25=0.84$",
             ha="center", va="center", fontsize=7.4, color=NAVY)

    save_figure(fig, "lesson15-procedure.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 3: posterior vs prevalence and positive-test decomposition
# ---------------------------------------------------------------------------
def posterior_vs_prevalence() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.95))

    pi = np.logspace(np.log10(0.0005), np.log10(0.5), 700)
    sens = 0.99
    specs = [
        (0.95, CORAL, "specificity 95%", r"95% spec.: $1/6=0.167$", (0.00065, 0.37)),
        (0.99, STEEL, "specificity 99%", r"99% spec.: $0.50$", (0.00065, 0.63)),
        (0.999, TEAL, "specificity 99.9%", r"99.9% spec.: $0.909$", (0.00065, 0.92)),
    ]
    for spec, col, lab, note, xytext in specs:
        ax_a.plot(pi, ppv(pi, sens, spec), color=col, linewidth=1.9, label=lab)
        y = float(ppv(0.01, sens, spec))
        ax_a.plot([0.01], [y], "o", color=col, markersize=5.0, zorder=5)
        ax_a.annotate(
            note, xy=(0.01, y), xytext=xytext, fontsize=7.3, color=col,
            fontweight="bold", va="center", ha="left",
            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, shrinkA=1, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none",
                      alpha=0.92),
        )
    ax_a.axvline(0.01, color=LINE_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.0005, 0.5)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_xticks([0.001, 0.01, 0.1, 0.5], ["0.1%", "1%", "10%", "50%"])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"prevalence $\pi$ (log scale)")
    ax_a.set_ylabel(r"$P(\mathrm{disease}\mid +)$")
    ax_a.set_title("(a) Sensitivity 99%, varying specificity", fontsize=9.6)
    ax_a.legend(loc="lower right", fontsize=7.3, handlelength=1.4, borderaxespad=0.2)
    polish_axes(ax_a)

    # (b) Counts per 10,000 at 1% prevalence.
    ax_b.set_xlim(-0.02, 1.02)
    ax_b.set_ylim(-0.66, 1.72)
    ax_b.barh([1.0], [0.01], height=0.42, color=NAVY, edgecolor="white", linewidth=0.9)
    ax_b.barh([1.0], [0.99], left=[0.01], height=0.42, color=LIGHT_BLUE,
              edgecolor="white", linewidth=0.9)
    ax_b.barh([0.0], [1 / 6], height=0.42, color=STEEL, edgecolor="white", linewidth=0.9)
    ax_b.barh([0.0], [5 / 6], left=[1 / 6], height=0.42, color=CORAL,
              edgecolor="white", linewidth=0.9)
    ax_b.text(0.505, 1.0, "9,900 healthy (99%)", ha="center", va="center",
              color=NAVY, fontsize=8.0)
    ax_b.annotate("100 diseased (1%)", xy=(0.006, 1.21), xytext=(0.11, 1.48),
                  fontsize=7.6, color=NAVY, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8,
                                  shrinkA=1, shrinkB=3))
    ax_b.text(1 / 12, 0.0, "99 TP", ha="center", va="center", color="white",
              fontsize=7.8, fontweight="bold")
    ax_b.text(1 / 6 + 5 / 12, 0.0, "495 false positives (5/6)", ha="center", va="center",
              color="white", fontsize=7.9, fontweight="bold")
    ax_b.text(0.5, 0.47, r"594 positives: $99+495$;   $P(\mathrm{disease}\mid +)=99/594=1/6$",
              ha="center", va="center", fontsize=7.7, color=NAVY,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                        edgecolor="none", alpha=0.9))
    ax_b.set_yticks([1.0, 0.0], ["all tested\n10,000", "test positive\n594"], fontsize=8.0)
    ax_b.set_xlabel("share within the row", fontsize=9)
    ax_b.set_title("(b) False positives dominate at 1% prevalence", fontsize=9.6)
    polish_axes(ax_b, grid_axis="x")

    save_figure(fig, "lesson15-posterior.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 4: natural-frequency tree
# ---------------------------------------------------------------------------
def natural_tree() -> None:
    use_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    ax.set_xlim(-3, 103)
    ax.set_ylim(-2, 103)
    ax.axis("off")

    def box(cx, cy, w, h, text, fc, ec, fs=8.2, bold=False):
        _rounded(ax, cx - w / 2, cy - h / 2, w, h, fc, ec, lw=1.1, z=3, rounding=1.3)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                color=NAVY, zorder=4, fontweight=("bold" if bold else "normal"),
                linespacing=1.15)

    box(50, 92, 35, 10, "10,000 people tested", AMBER_FILL, AMBER, fs=8.8, bold=True)
    box(20, 68, 31, 11, "disease: 100 (1%)", LIGHT_BLUE, STEEL, fs=8.4, bold=True)
    box(80, 68, 31, 11, "healthy: 9,900 (99%)", LIGHT_GREEN, TEAL, fs=8.4, bold=True)
    box(9, 38, 21, 11, "test +: 99", LIGHT_RED, CORAL, fs=8.4, bold=True)
    box(33, 38, 21, 11, "test −: 1", "white", LINE_GRAY, fs=8.4)
    box(67, 38, 21, 11, "test +: 495", LIGHT_RED, CORAL, fs=8.4, bold=True)
    box(91, 38, 21, 11, "test −: 9,405", "white", LINE_GRAY, fs=8.4)

    _arrow(ax, (50, 87), (20, 73.5), color=GRAY, lw=1.0)
    _arrow(ax, (50, 87), (80, 73.5), color=GRAY, lw=1.0)
    _arrow(ax, (20, 62.5), (9, 43.5), color=STEEL, lw=0.95)
    _arrow(ax, (20, 62.5), (33, 43.5), color=STEEL, lw=0.95)
    _arrow(ax, (80, 62.5), (67, 43.5), color=TEAL, lw=0.95)
    _arrow(ax, (80, 62.5), (91, 43.5), color=TEAL, lw=0.95)

    # Summary of the two positive leaves.
    _rounded(ax, 4, 4, 92, 15, SOFT_BLUE, BLUE, lw=1.0, z=2, rounding=1.4)
    ax.text(50, 14.2, r"positive tests: $99+495=594$", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=NAVY, zorder=4)
    ax.text(50, 8.0,
            r"$P(\mathrm{disease}\mid +)=99/594=1/6\approx0.167$   ·   false positives per true positive $=495/99=5$",
            ha="center", va="center", fontsize=8.1, color=NAVY, zorder=4)
    ax.set_title("Natural frequencies per 10,000 people: prevalence 1%, sensitivity 99%, specificity 95%",
                 fontsize=9.2)

    save_figure(fig, "lesson15-natural-tree.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 5: classifier precision vs prevalence and per-class confusion
# ---------------------------------------------------------------------------
def classifier() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 2.95))

    pi = np.logspace(np.log10(0.002), np.log10(0.95), 600)
    ax_a.plot(pi, ppv(pi, 0.9, 0.9), color=NAVY, linewidth=2.0,
              label="classifier (90% / 90%)")
    ax_a.plot(pi, pi, color=LINE_GRAY, linestyle="--", linewidth=1.0,
              label=r"no information ($P(D\mid +)=\pi$)")
    for prev, lab in ((0.01, "0.083"), (0.10, "0.50"), (0.50, "0.90")):
        ax_a.plot([prev], [float(ppv(prev, 0.9, 0.9))], "o", color=CORAL,
                  markersize=5.0, zorder=5)
    ax_a.text(0.0023, 0.86,
              "at $\\pi=1\\%,10\\%,50\\%$:\nprecision $=0.083,0.50,0.90$",
              fontsize=7.5, color=CORAL, fontweight="bold", va="top", ha="left",
              linespacing=1.3,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                        edgecolor="none", alpha=0.92))
    ax_a.set_xscale("log")
    ax_a.set_xlim(0.002, 0.95)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_xticks([0.002, 0.01, 0.05, 0.1, 0.5],
                    ["0.2%", "1%", "5%", "10%", "50%"])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"prevalence $\pi$ (log scale)")
    ax_a.set_ylabel(r"precision $=P(D\mid +)$")
    ax_a.set_title("(a) Precision versus prevalence", fontsize=9.6)
    ax_a.legend(loc="lower right", fontsize=7.0, handlelength=1.5, borderaxespad=0.2)
    polish_axes(ax_a)

    # (b) Per-class confusion table at 10% prevalence, 1,000 cases.
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.axis("off")
    xs = [3, 28, 61, 95]          # label, predicted +, predicted -
    ys = [28, 54, 80, 93]         # healthy, disease, header
    for j in range(3):
        for i in range(3):
            x0, x1, y0, y1 = xs[j], xs[j + 1], ys[i], ys[i + 1]
            if i == 2:
                fc = "#DCE4F0"
            elif i == 1 and j == 1:
                fc = LIGHT_BLUE
            elif i == 1 and j == 2:
                fc = AMBER_FILL
            elif i == 0 and j == 1:
                fc = LIGHT_RED
            elif i == 0 and j == 2:
                fc = LIGHT_GREEN
            else:
                fc = SOFT_BLUE
            ax_b.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=fc,
                                     edgecolor="white", linewidth=1.2, zorder=2))
    ax_b.text((xs[0] + xs[1]) / 2, 86.5, "true class", ha="center", va="center",
              fontsize=7.6, fontweight="bold", color=NAVY)
    ax_b.text((xs[1] + xs[2]) / 2, 86.5, "predicted +", ha="center", va="center",
              fontsize=7.8, fontweight="bold", color=NAVY)
    ax_b.text((xs[2] + xs[3]) / 2, 86.5, "predicted −", ha="center", va="center",
              fontsize=7.8, fontweight="bold", color=NAVY)
    ax_b.text((xs[0] + xs[1]) / 2, 67, "disease\n(100)", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color=NAVY, linespacing=1.15)
    ax_b.text((xs[0] + xs[1]) / 2, 41, "healthy\n(900)", ha="center", va="center",
              fontsize=8.0, fontweight="bold", color=NAVY, linespacing=1.15)
    cells = [
        (1, 1, "90", "TP"), (1, 2, "10", "FN"),
        (0, 1, "90", "FP"), (0, 2, "810", "TN"),
    ]
    for i, j, count, label in cells:
        cx, cy = (xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
        ax_b.text(cx, cy + 3.2, count, ha="center", va="center", fontsize=9.4,
                  fontweight="bold", color=NAVY)
        ax_b.text(cx, cy - 4.4, label, ha="center", va="center", fontsize=7.6,
                  color=GRAY)
    ax_b.text(50, 19.5, "row rates: recall $=90/100=0.90$ · specificity $=810/900=0.90$",
              ha="center", va="center", fontsize=7.2, color=NAVY)
    ax_b.text(50, 12.0, "column rates: precision $=90/180=0.50$ · NPV $=810/820=0.988$",
              ha="center", va="center", fontsize=7.2, color=NAVY)
    ax_b.text(50, 4.5, "accuracy $=900/1000=0.90$ · prevalence $=0.10$",
              ha="center", va="center", fontsize=7.2, color=NAVY)
    ax_b.set_title("(b) Confusion table at 10% prevalence (1,000 cases)", fontsize=9.6)

    save_figure(fig, "lesson15-classifier.pdf", OUTDIR)


def main() -> None:
    check_ledger()
    conceptual()
    procedure()
    posterior_vs_prevalence()
    natural_tree()
    classifier()
    print("Lesson 15 figures written and ledger checked.")


if __name__ == "__main__":
    main()
