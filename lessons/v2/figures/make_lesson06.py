"""Deterministic vector figures for Lesson 06 (v2): Embeddings and Scaled Dot-Product Attention.

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson06.py

Every number is computed from the lesson's own examples.  The only randomness is a
fixed-seed NumPy generator used for the scaling experiment in Figure 3; no state is
carried between runs.

Outputs (five vector PDFs in this directory):
    lesson06-geometry.pdf       dot product as projection, cosine and length
    lesson06-procedure.pdf      worked example pipeline and head-to-tail aggregation
    lesson06-scaling.pdf        score spread and softmax saturation versus d_k
    lesson06-multihead.pdf      four-token, two-head scored and weight heatmaps
    lesson06-temperature.pdf    temperature sharpness, entropy, contrastive loss
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    BLUE_CMAP,
    CORAL,
    GRAY,
    LIGHT_BLUE,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

OUTDIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Lesson 06 core data (shared by the figures, the text and the assertions)
# ---------------------------------------------------------------------------
Q_VEC = np.array([2.0, 1.0])
KEYS = np.array([[1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]])
VALUES = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
D_K = 2
SCORE_SCALE = np.sqrt(D_K)

MULTI_VALUES = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 2.0]])
MULTI_TOKENS = ["The", "cat", "sat", "down"]
W_OUT = 0.5 * np.array(
    [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, -1.0]]
)

DIVERGING = LinearSegmentedColormap.from_list("lesson06_div", [CORAL, "#F7F3EE", NAVY])


def softmax_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the max subtracted for stability."""
    x = np.asarray(x, dtype=float)
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def entropy(alpha: np.ndarray) -> float:
    """Shannon entropy in nats; zero-weight entries contribute zero."""
    alpha = np.asarray(alpha, dtype=float)
    nz = alpha[alpha > 0]
    return float(-(nz * np.log(nz)).sum())


def worked_example():
    raw = KEYS @ Q_VEC
    scores = raw / SCORE_SCALE
    exponentials = np.exp(scores)
    alpha = exponentials / exponentials.sum()
    output = alpha @ VALUES
    return raw, scores, exponentials, alpha, output


def multihead_example():
    """T=4, H=2, d_h=2.  Head 1 is a previous-token head; head 2 is content-similarity."""
    r = 1.8
    k1 = np.array([[r, 0.0], [0.0, r], [-r, 0.0], [0.0, -r]])
    q1 = np.array([[r, 0.0], [r, 0.0], [0.0, r], [-r, 0.0]])
    s1 = q1 @ k1.T / np.sqrt(2.0)
    a1 = softmax_rows(s1)

    angles = np.deg2rad([0.0, 45.0, 90.0, 135.0])
    q2 = 1.6 * np.c_[np.cos(angles), np.sin(angles)]
    k2 = q2.copy()
    s2 = q2 @ k2.T / np.sqrt(2.0)
    a2 = softmax_rows(s2)

    o1 = a1 @ MULTI_VALUES
    o2 = a2 @ MULTI_VALUES
    o_cat = np.hstack([o1, o2])
    y = o_cat @ W_OUT
    return {"S1": s1, "A1": a1, "S2": s2, "A2": a2, "O1": o1, "O2": o2, "Ocat": o_cat, "Y": y}


# ---------------------------------------------------------------------------
# Figure 1: embedding geometry, dot product and cosine
# ---------------------------------------------------------------------------
def geometry() -> None:
    use_style()
    fig = plt.figure(figsize=(7.1, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.30, 1.0], wspace=0.26)
    ax = fig.add_subplot(gs[0])

    # Rays from the origin.
    for k, colour, lw, label, offset, ha, va in [
        (KEYS[0], STEEL, 1.8, r"$k_1=(1,0)$", (0.10, -0.28), "left", "top"),
        (KEYS[1], BLUE, 1.8, r"$k_2=(1,1)$", (0.10, 0.04), "left", "bottom"),
        (KEYS[2], CORAL, 1.8, r"$k_3=(-1,1)$", (-0.92, 0.14), "left", "bottom"),
    ]:
        ax.annotate("", xy=k, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw,
                                    shrinkA=0, shrinkB=0, mutation_scale=11))
        ax.text(k[0] + offset[0], k[1] + offset[1], label, color=colour,
                fontsize=8.8, fontweight="bold", ha=ha, va=va)
    ax.annotate("", xy=Q_VEC, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.8,
                                shrinkA=0, shrinkB=0, mutation_scale=13))
    ax.text(2.03, 0.93, r"$q=(2,1)$", color=NAVY, fontsize=9.4, fontweight="bold")

    # Projection of each key onto the line spanned by q, with perpendicular drop lines.
    qhat = Q_VEC / np.linalg.norm(Q_VEC)
    for k, colour in zip(KEYS, [STEEL, BLUE, CORAL]):
        foot = (k @ qhat) * qhat
        ax.plot([k[0], foot[0]], [k[1], foot[1]], color=GRAY, lw=0.8, ls=(0, (2.2, 2.0)),
                zorder=1)
        ax.plot([foot[0]], [foot[1]], "o", color=colour, markersize=4.2, zorder=4)
    ax.plot([-0.95 * qhat[0], 2.85], [-0.95 * qhat[1], 2.85 / 2], color=LINE_GRAY, lw=0.8,
            ls="--", zorder=0)

    ax.text(
        -1.66, 2.34,
        "raw dot products  $q\\cdot k_j = 2,\\ 3,\\ -1$\n"
        "cosines  $0.894,\\ 0.949,\\ -0.316$",
        fontsize=8.0, color=NAVY, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=SOFT_BLUE, edgecolor=BLUE, lw=0.6),
    )
    ax.text(-1.66, -1.05, r"dots on $q$'s line: signed projections $\times\,\|q\|$",
            fontsize=7.7, color=GRAY, ha="left", va="center")
    ax.set_xlim(-1.74, 2.80)
    ax.set_ylim(-1.25, 2.46)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"coordinate 1")
    ax.set_ylabel(r"coordinate 2")
    ax.set_title(r"(a) Dot product $=$ projection onto $q$ $\times\,\|q\|$", fontsize=9.5)
    ax.grid(True, color="#E4E8ED", lw=0.55)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # (b) raw dot product and (c) cosine for four keys, stacked in the right column.
    sub = gs[1].subgridspec(2, 1, hspace=0.78)
    keys4 = np.vstack([KEYS, [[10.0, 10.0]]])
    dots4 = keys4 @ Q_VEC
    cos4 = dots4 / (np.linalg.norm(keys4, axis=1) * np.linalg.norm(Q_VEC))
    x = np.arange(4)
    labels = [r"$k_1$", r"$k_2$", r"$k_3$", r"$k_4=(10,10)$"]
    cols = [STEEL, BLUE, CORAL, AMBER]

    ax_b1 = fig.add_subplot(sub[0])
    ax_b1.bar(x, dots4, width=0.62, color=cols, alpha=0.9, edgecolor=NAVY, linewidth=0.6)
    for xi, v in zip(x, dots4):
        ax_b1.text(xi, v + (1.2 if v >= 0 else -1.2), f"{v:.0f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=7.8, color=NAVY, fontweight="bold")
    ax_b1.set_ylim(-7, 34)
    ax_b1.set_xticks(x, labels, fontsize=7.6)
    ax_b1.set_yticks([0, 10, 20, 30])
    ax_b1.set_ylabel(r"$q\cdot k$", fontsize=8.8)
    ax_b1.axhline(0, color=GRAY, lw=0.7)
    ax_b1.set_title(r"(b) Raw dot products: length matters", fontsize=9.2, pad=5)
    polish_axes(ax_b1, grid_axis="y")

    ax_b2 = fig.add_subplot(sub[1], sharex=ax_b1)
    ax_b2.bar(x, cos4, width=0.62, color=cols, alpha=0.9, edgecolor=NAVY, linewidth=0.6)
    for xi, v in zip(x, cos4):
        ax_b2.text(xi, v + (0.06 if v >= 0 else -0.06), f"{v:.3f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=7.6, color=NAVY,
                   fontweight="bold")
    ax_b2.set_ylim(-0.60, 1.25)
    ax_b2.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax_b2.set_ylabel(r"$\cos(q,k)$", fontsize=8.8)
    ax_b2.axhline(0, color=GRAY, lw=0.7)
    ax_b2.set_title("(c) Cosine similarities: length cancels", fontsize=9.2, pad=5)
    polish_axes(ax_b2, grid_axis="y")
    ax_b2.tick_params(axis="x", labelsize=7.6)

    save_figure(fig, "lesson06-geometry.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 2: the attention procedure and the convex-combination walk
# ---------------------------------------------------------------------------
def procedure() -> None:
    use_style()
    raw, scores, exps, alpha, output = worked_example()
    fig = plt.figure(figsize=(7.1, 5.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.18], width_ratios=[1.14, 1.0],
                          hspace=0.22, wspace=0.24)

    # Top: pipeline of four numbered stages.
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    boxes = [
        (0.6, LIGHT_BLUE, STEEL, r"1 $\cdot$ Score and scale",
         [r"$q\cdot k=(2,\ 3,\ -1)$", r"divide by $\sqrt{2}$", r"$s=(1.414,\,2.121,\,-0.707)$"]),
        (25.9, SOFT_BLUE, BLUE, r"2 $\cdot$ Exponentiate",
         [r"$e^{s}=(4.113,\,8.342,\,0.493)$", r"sum $=12.948$", r"all terms $>0$"]),
        (51.2, AMBER_FILL, AMBER, r"3 $\cdot$ Normalise",
         [r"$\alpha=e^{s}/12.948$", r"$(0.318,\ 0.644,\ 0.038)$", r"sum $=1$; $H=0.772$"]),
        (76.5, "#E8F1E8", TEAL, r"4 $\cdot$ Aggregate",
         [r"$o=\sum_j\alpha_j v_j$", r"$0.318(1,0)+0.644(0,1)$", r"$+\,0.038(1,1)$", r"$=(0.356,\ 0.682)$"]),
    ]
    w, y0, h = 22.9, 12, 68
    for x0, fc, ec, heading, lines in boxes:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                    boxstyle="round,pad=0.0,rounding_size=1.6",
                                    linewidth=1.15, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(x0 + w / 2, y0 + h - 10.5, heading, ha="center", va="center",
                fontsize=8.7, fontweight="bold", color=NAVY, zorder=3)
        ys = np.linspace(y0 + h - 29.0, y0 + 8.5, len(lines))
        for k, (yy, line) in enumerate(zip(ys, lines)):
            ax.text(x0 + w / 2, yy, line, ha="center", va="center",
                    fontsize=(7.8 if k != len(lines) - 1 else 8.3),
                    fontweight=("bold" if k == len(lines) - 1 else "normal"),
                    color=NAVY, zorder=3)
    for x0, nx, label in zip((0.6, 25.9, 51.2), (25.9, 51.2, 76.5),
                             (r"$\div\sqrt{d_k}$", r"$\exp$", r"$\div\!\sum e^{s}$")):
        ax.add_patch(FancyArrowPatch((x0 + w + 0.08, y0 + h / 2), (nx - 0.08, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=10, lw=1.4,
                                     color=GRAY, zorder=1))
        ax.text((x0 + w + nx) / 2, y0 + h + 3.5, label, ha="center", va="bottom",
                fontsize=7.6, color=GRAY)
    ax.set_ylim(0, 96)

    # Bottom left: head-to-tail weighted sum inside the value triangle.
    axl = fig.add_subplot(gs[1, 0])
    tri = np.vstack([VALUES, VALUES[0]])
    axl.fill(tri[:, 0], tri[:, 1], color=LIGHT_BLUE, alpha=0.55, zorder=0)
    axl.plot(tri[:, 0], tri[:, 1], color=STEEL, lw=1.0, zorder=1)
    p1 = alpha[0] * VALUES[0]
    p2 = p1 + alpha[1] * VALUES[1]
    p3 = p2 + alpha[2] * VALUES[2]
    axl.annotate("", xy=p1, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=2.0, mutation_scale=10))
    axl.annotate("", xy=p2, xytext=p1,
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.0, mutation_scale=10))
    axl.annotate("", xy=p3, xytext=p2,
                 arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2.0, mutation_scale=10))
    for v, name, off, ha, va in [(VALUES[0], r"$v_1=(1,0)$", (1.04, 0.0), "left", "center"),
                                 (VALUES[1], r"$v_2=(0,1)$", (0.05, 1.03), "left", "bottom"),
                                 (VALUES[2], r"$v_3=(1,1)$", (1.04, 1.02), "left", "center")]:
        axl.plot([v[0]], [v[1]], "o", color=NAVY, markersize=4.5, zorder=5)
        axl.text(off[0], off[1], name, color=NAVY, fontsize=8.2, zorder=6, ha=ha, va=va)
    axl.plot([p3[0]], [p3[1]], "o", color=CORAL, markersize=6.0, zorder=6)
    axl.text(p3[0] + 0.05, p3[1] + 0.075, r"$o=(0.356,0.682)$", color=CORAL,
             fontsize=8.4, fontweight="bold", zorder=6)
    axl.set_xlim(-0.32, 1.40)
    axl.set_ylim(-0.16, 1.22)
    axl.set_aspect("equal", adjustable="box")
    axl.set_xlabel(r"value coordinate 1", fontsize=8.8)
    axl.set_ylabel(r"value coordinate 2", fontsize=8.8)
    axl.set_title(r"(a) Weighted sum lands inside $\mathrm{conv}\{v_1,v_2,v_3\}$",
                  fontsize=9.4, loc="left", pad=9)
    polish_axes(axl, grid_axis=None)

    # Bottom right: the weights as a bar chart.
    axr = fig.add_subplot(gs[1, 1])
    y = np.arange(3)[::-1]
    axr.barh(y, alpha, height=0.55, color=[STEEL, BLUE, CORAL], alpha=0.9,
             edgecolor=NAVY, linewidth=0.6)
    for yi, a in zip(y, alpha):
        axr.text(a + 0.018, yi, f"{a:.3f}", va="center", ha="left", color=NAVY,
                 fontsize=8.6, fontweight="bold")
    axr.set_yticks(y, [r"token 1 ($k_1$)", r"token 2 ($k_2$)", r"token 3 ($k_3$)"], fontsize=8.2)
    axr.set_xlim(0, 0.82)
    axr.set_xlabel(r"attention weight $\alpha_j$", fontsize=8.8)
    axr.set_title(r"(b) $\alpha$ is a probability vector: $\sum_j\alpha_j=1$", fontsize=9.4, loc="left")
    axr.axvline(1 / 3, color=GRAY, ls=":", lw=0.8)
    axr.text(1 / 3 + 0.012, 2.36, "uniform $1/3$", color=GRAY, fontsize=7.4, va="center")
    axr.set_ylim(-0.55, 2.62)
    polish_axes(axr, grid_axis="x")

    save_figure(fig, "lesson06-procedure.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 3: why sqrt(d_k)?  score spread and softmax saturation
# ---------------------------------------------------------------------------
def scaling() -> None:
    use_style()
    rng = np.random.default_rng(6)
    d_grid = np.array([2, 4, 8, 16, 32, 64, 128, 256])
    n_draws = 4000
    std_raw, std_scaled, std_over = [], [], []
    for d in d_grid:
        q = rng.normal(size=(n_draws, d))
        k = rng.normal(size=(n_draws, d))
        raw = (q * k).sum(axis=1)
        std_raw.append(raw.std())
        std_scaled.append((raw / np.sqrt(d)).std())
        std_over.append((raw / d).std())
    std_raw = np.array(std_raw)
    std_scaled = np.array(std_scaled)
    std_over = np.array(std_over)

    # Fixed-seed sanity checks: Monte Carlo agrees with the theoretical spread.
    assert np.isclose(std_raw[-1], np.sqrt(256), rtol=0.06)
    assert np.isclose(std_scaled[-1], 1.0, rtol=0.05)
    assert np.isclose(std_over[-1], 1 / np.sqrt(256), rtol=0.06)

    # Panel (b): three keys per query; track the average largest weight.
    n_queries = 4000
    max_unscaled, max_scaled, max_over = [], [], []
    for d in d_grid:
        q = rng.normal(size=(n_queries, d))
        k = rng.normal(size=(n_queries, 3, d))
        raw = np.einsum("nd,nkd->nk", q, k)
        for store, divisor in ((max_unscaled, 1.0), (max_scaled, np.sqrt(d)), (max_over, d)):
            weights = softmax_rows(raw / divisor)
            store.append(float(weights.max(axis=1).mean()))
    max_unscaled = np.array(max_unscaled)
    max_scaled = np.array(max_scaled)
    max_over = np.array(max_over)
    assert max_unscaled[-1] > 0.95
    assert 0.45 < max_scaled[-1] < 0.80
    assert max_over[-1] < 0.45

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.9))

    ax_a.loglog(d_grid, np.sqrt(d_grid), color=CORAL, lw=1.5, ls="--", alpha=0.65)
    ax_a.loglog(d_grid, np.ones_like(d_grid, dtype=float), color=NAVY, lw=1.5, ls="--", alpha=0.65)
    ax_a.loglog(d_grid, 1 / np.sqrt(d_grid), color=TEAL, lw=1.5, ls="--", alpha=0.65)
    ax_a.loglog(d_grid, std_raw, "o", color=CORAL, markersize=4.8)
    ax_a.loglog(d_grid, std_scaled, "o", color=NAVY, markersize=4.8)
    ax_a.loglog(d_grid, std_over, "o", color=TEAL, markersize=4.8)
    ax_a.set_xticks([2, 8, 32, 128, 256], ["2", "8", "32", "128", "256"])
    ax_a.set_yticks([0.0625, 0.25, 1, 4, 16], ["0.0625", "0.25", "1", "4", "16"])
    ax_a.set_xlabel(r"width $d_k$ (log scale)")
    ax_a.set_ylabel("standard deviation of score")
    ax_a.set_title(r"(a) Spread of $q\cdot k$ for i.i.d. $\mathcal{N}(0,1)$ entries", fontsize=9.5)
    ax_a.text(3.0, 9.5, r"unscaled: $\sqrt{d_k}$", color=CORAL, fontsize=7.8,
              fontweight="bold", va="bottom")
    ax_a.text(3.0, 1.20, r"$\div\sqrt{d_k}$: $1$", color=NAVY, fontsize=7.8,
              fontweight="bold", va="bottom")
    ax_a.text(3.0, 0.20, r"$\div d_k$: $1/\sqrt{d_k}$", color=TEAL, fontsize=7.8,
              fontweight="bold", va="top")
    polish_axes(ax_a)

    ax_b.semilogx(d_grid, max_unscaled, "-o", color=CORAL, markersize=4.4, lw=1.7)
    ax_b.semilogx(d_grid, max_scaled, "-o", color=NAVY, markersize=4.4, lw=1.7)
    ax_b.semilogx(d_grid, max_over, "-o", color=TEAL, markersize=4.4, lw=1.7)
    ax_b.axhline(1 / 3, color=GRAY, ls=":", lw=0.9)
    ax_b.text(230, 1 / 3 + 0.035, "uniform $1/3$", color=GRAY, fontsize=7.6, ha="right")
    ax_b.set_xticks([2, 8, 32, 128, 256], ["2", "8", "32", "128", "256"])
    ax_b.set_ylim(0.28, 1.04)
    ax_b.set_xlabel(r"width $d_k$ (log scale)")
    ax_b.set_ylabel("mean largest of 3 weights")
    ax_b.set_title(r"(b) Softmax sharpness as width grows", fontsize=9.5)
    ax_b.text(3.2, 0.87, "unscaled: saturates", color=CORAL, fontsize=7.8, fontweight="bold")
    ax_b.text(12.0, 0.545, r"$\div\sqrt{d_k}$: stable", color=NAVY, fontsize=7.8,
              fontweight="bold")
    ax_b.text(3.2, 0.445, r"$\div d_k$: over-flat", color=TEAL, fontsize=7.8,
              fontweight="bold", va="top")
    polish_axes(ax_b)

    save_figure(fig, "lesson06-scaling.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 4: multi-head heatmaps for T=4, H=2
# ---------------------------------------------------------------------------
def multihead() -> None:
    use_style()
    m = multihead_example()
    panels = [
        (m["S1"], r"(a) Head 1 scores $S^{(1)}$", "div", -2.5, 2.5, 2),
        (m["A1"], r"(b) Head 1 weights $A^{(1)}$", "seq", 0.0, 1.0, 3),
        (m["S2"], r"(c) Head 2 scores $S^{(2)}$", "div", -2.0, 2.0, 2),
        (m["A2"], r"(d) Head 2 weights $A^{(2)}$", "seq", 0.0, 1.0, 3),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.05))
    fig.get_layout_engine().set(h_pad=0.10, w_pad=0.12)
    for ax, (data, title, kind, vmin, vmax, digits) in zip(axes.ravel(), panels):
        cmap = DIVERGING if kind == "div" else BLUE_CMAP
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        for i in range(4):
            for j in range(4):
                value = data[i, j]
                if kind == "div":
                    shade = NAVY if abs(value) < 0.55 * max(abs(vmin), abs(vmax)) else "white"
                else:
                    shade = NAVY if value < 0.58 else "white"
                text = f"{value:.{digits}f}"
                if kind == "seq" and value == 0:
                    text = "0"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.7,
                        color=shade, fontweight="bold")
        ax.set_xticks(range(4), MULTI_TOKENS, fontsize=8.0)
        ax.set_yticks(range(4), MULTI_TOKENS, fontsize=8.0)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", lw=2.0)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=9.6, pad=6)
        ax.set_ylabel("query position $t$", fontsize=8.4)
    for ax in axes[1]:
        ax.set_xlabel("key position $j$", fontsize=8.4)
    for ax in axes[0]:
        ax.set_xlabel("")
    save_figure(fig, "lesson06-multihead.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 5: temperature, entropy and contrastive loss
# ---------------------------------------------------------------------------
def contrastive_loss(correct: np.ndarray | float, tau: float,
                     negatives: tuple[float, float] = (0.3, -0.2)) -> np.ndarray:
    correct = np.atleast_1d(np.asarray(correct, dtype=float))
    logits = np.stack([correct / tau, np.full_like(correct, negatives[0] / tau),
                       np.full_like(correct, negatives[1] / tau)], axis=-1)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_z = np.log(np.exp(shifted).sum(axis=-1))
    return -shifted[:, 0] + log_z


def temperature() -> None:
    use_style()
    fig = plt.figure(figsize=(7.1, 5.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], hspace=0.43, wspace=0.26)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # (a) Weights for scores (2,1,0) versus temperature.
    temps = np.logspace(np.log10(0.2), np.log10(8.0), 300)
    base = np.array([2.0, 1.0, 0.0])
    weights = softmax_rows(base[None, :] / temps[:, None])
    for k, (colour, label) in enumerate([(STEEL, r"token 1: $s_1=2$"),
                                         (BLUE, r"token 2: $s_2=1$"),
                                         (TEAL, r"token 3: $s_3=0$")]):
        ax_a.semilogx(temps, weights[:, k], color=colour, lw=1.9, label=label)
    for T, style in ((1.0, "-"), (2.0, "--")):
        ax_a.axvline(T, color=GRAY, ls=style, lw=0.8, alpha=0.8)
    w2 = softmax_rows(base / 2.0)
    for k, colour in enumerate([STEEL, BLUE, TEAL]):
        ax_a.plot([2.0], [w2[k]], "o", color=colour, markersize=4.8, zorder=5)
    ax_a.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax_a.set_xlim(0.2, 8.0)
    ax_a.set_ylim(0, 1.0)
    ax_a.set_xlabel(r"temperature $T$ (log scale)")
    ax_a.set_ylabel(r"weight $\alpha_k$")
    ax_a.set_title(r"(a) Scores $(2,1,0)$: larger $T$ flattens", fontsize=9.4)
    ax_a.legend(loc="upper right", fontsize=6.8, handlelength=1.3, borderaxespad=0.25,
                labelspacing=0.25)
    polish_axes(ax_a)

    # (b) Entropy of the worked-example weights versus temperature.
    _, scores, _, alpha, _ = worked_example()
    H_work = np.array([entropy(softmax_rows(scores / T)) for T in temps])
    H_scores = np.array([entropy(softmax_rows(base / T)) for T in temps])
    ax_b.semilogx(temps, H_work, color=NAVY, lw=2.0, label=r"worked example $s$")
    ax_b.semilogx(temps, H_scores, color=AMBER, lw=1.7, ls="--", label=r"scores $(2,1,0)$")
    ax_b.axhline(np.log(3), color=GRAY, ls=":", lw=0.9)
    ax_b.text(7.8, np.log(3) + 0.02, r"$\ln 3=1.099$", ha="right", va="bottom",
              fontsize=7.4, color=GRAY)
    for T, colour in ((1.0, NAVY), (1 / np.sqrt(2), CORAL), (2.0, NAVY)):
        Hv = entropy(softmax_rows(scores / T))
        ax_b.plot([T], [Hv], "o", color=colour, markersize=4.8, zorder=5)
    ax_b.axvline(1 / np.sqrt(2), color=CORAL, ls="--", lw=0.8, alpha=0.8)
    ax_b.text(0.77, 0.11, r"unscaled $\Rightarrow T=1/\sqrt{2}$", fontsize=7.1, color=CORAL,
              ha="left", va="bottom")
    ax_b.text(0.035, 0.97,
              "worked example:\n$T=1:\\ 0.772$\n$T=2:\\ 0.970$ nats",
              transform=ax_b.transAxes, fontsize=7.2, color=NAVY, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=LINE_GRAY, lw=0.5))
    ax_b.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
    ax_b.set_xlim(0.2, 8.0)
    ax_b.set_ylim(0, 1.16)
    ax_b.set_xlabel(r"temperature $T$ (log scale)")
    ax_b.set_ylabel(r"entropy $H(\alpha)$ (nats)")
    ax_b.set_title("(b) Entropy of the attention weights", fontsize=9.4)
    ax_b.legend(loc="center right", fontsize=7.0, handlelength=1.4, borderaxespad=0.25)
    polish_axes(ax_b)

    # (c) Contrastive loss versus the positive similarity for several temperatures.
    cpos = np.linspace(-0.2, 1.0, 600)
    for tau, colour in ((0.05, CORAL), (0.07, AMBER), (0.1, NAVY), (0.5, TEAL)):
        ax_c.semilogy(cpos, contrastive_loss(cpos, tau), color=colour, lw=1.8,
                      label=rf"$\tau={tau}$")
    l1 = float(contrastive_loss(0.8, 0.1)[0])
    l2 = float(contrastive_loss(0.5, 0.1)[0])
    ax_c.semilogy([0.8, 0.5], [l1, l2], "o", color=CORAL, markersize=5.2, zorder=6)
    ax_c.annotate(f"$c_+=0.8$: $L={l1:.4f}$", xy=(0.8, l1), xytext=(0.575, 3.2e-4),
                  fontsize=7.3, color=NAVY,
                  arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.7, shrinkA=1, shrinkB=2))
    ax_c.annotate(f"$c_+=0.5$: $L={l2:.4f}$", xy=(0.5, l2), xytext=(0.07, 0.030),
                  fontsize=7.3, color=NAVY,
                  arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.7, shrinkA=1, shrinkB=2))
    ax_c.text(0.985, 0.955,
              r"negatives fixed at $c_-=(0.3,-0.2)$" "\n"
              r"gradient wrt $c_+$: $(p_+-1)/\tau$",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=7.2, color=GRAY)
    ax_c.text(-0.18, 0.16, "loss ratio of the two dots:\n$0.12773/0.00676=18.89$",
              fontsize=7.0, color=NAVY, va="center", ha="left")
    ax_c.set_xlim(-0.2, 1.0)
    ax_c.set_ylim(2e-4, 30)
    ax_c.set_xlabel(r"correct-caption similarity $c_+$")
    ax_c.set_ylabel(r"loss $-\ln p_+$ (nats, log scale)")
    ax_c.set_title(r"(c) Contrastive loss at temperature $\tau$: one positive, two negatives",
                   fontsize=9.4)
    ax_c.legend(loc="lower left", fontsize=7.0, ncol=2, columnspacing=1.2,
                handlelength=1.4, borderaxespad=0.25, labelspacing=0.25)
    polish_axes(ax_c)

    save_figure(fig, "lesson06-temperature.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Print and assert the key numbers used in the lesson
# ---------------------------------------------------------------------------
def report() -> None:
    raw, scores, exps, alpha, output = worked_example()
    print("Worked example")
    print("  raw dot products :", np.round(raw, 6))
    print("  scaled scores    :", np.round(scores, 6))
    print("  exponentials     :", np.round(exps, 6), " sum =", round(float(exps.sum()), 6))
    print("  weights          :", np.round(alpha, 6), " sum =", round(float(alpha.sum()), 6))
    print("  output           :", np.round(output, 6))
    print("  entropy (nats)   :", round(entropy(alpha), 6), " exp(H) =", round(float(np.exp(entropy(alpha))), 6))
    for T in (0.5, 1.0, np.sqrt(2), 2.0, 10.0):
        aT = softmax_rows(scores / T)
        print(f"  T={T:5.3f}: alpha={np.round(aT, 6)} H={entropy(aT):.6f}")
    # Exact identities that the lesson quotes.
    assert np.allclose(raw, [2.0, 3.0, -1.0])
    assert np.isclose(exps.sum(), 12.948463786654962)
    assert np.allclose(alpha, [0.317663, 0.644257, 0.038079], atol=5e-7)
    assert np.allclose(output, [0.3557425, 0.6823368], atol=5e-7)
    assert np.isclose(entropy(alpha), 0.771983, atol=5e-7)
    assert np.isclose(entropy(softmax_rows(scores / 2.0)), 0.969783, atol=5e-7)
    assert np.isclose(entropy(softmax_rows(scores / 0.5)), 0.512084, atol=5e-7)

    cos = raw / (np.linalg.norm(KEYS, axis=1) * np.linalg.norm(Q_VEC))
    print("Cosines            :", np.round(cos, 6))
    assert np.allclose(cos, [0.894427, 0.948683, -0.316228], atol=5e-7)

    m = multihead_example()
    print("Multi-head row sums:", np.round(m["A1"].sum(axis=1), 12), np.round(m["A2"].sum(axis=1), 12))
    print("A1\n", np.round(m["A1"], 6), "\nA2\n", np.round(m["A2"], 6))
    print("O1\n", np.round(m["O1"], 6), "\nO2\n", np.round(m["O2"], 6))
    print("Y\n", np.round(m["Y"], 6))
    assert np.allclose(m["A1"].sum(axis=1), 1.0) and np.allclose(m["A2"].sum(axis=1), 1.0)
    # Every row of O is a convex combination of the value rows: check hull bounds.
    for O in (m["O1"], m["O2"]):
        assert np.all(O >= MULTI_VALUES.min(axis=0) - 1e-12)
        assert np.all(O <= MULTI_VALUES.max(axis=0) + 1e-12)
    assert np.allclose(m["Y"], np.c_[0.5 * (m["O1"] + m["O2"]),
                                     0.5 * (m["O1"] - m["O2"])])

    # Gradient identity do/ds_j = alpha_j (v_j - o).
    jac = alpha[:, None] * (VALUES - output[None, :])
    print("do/ds columns\n", np.round(jac, 6), "\ncolumn sum:", np.round(jac.sum(axis=0), 12))
    assert np.allclose(jac.sum(axis=0), 0.0, atol=1e-12)

    # Contrastive example as printed in v1, now recomputed.
    losses = {}
    for cp in (0.8, 0.5):
        sims = np.array([cp, 0.3, -0.2])
        logits = sims / 0.1
        p = softmax_rows(logits)
        L = float(-np.log(p[0]))
        losses[cp] = L
        print(f"Contrastive c+={cp}: logits={np.round(logits, 4)} exp={np.round(np.exp(logits), 4)} "
              f"p={np.round(p, 6)} L={L:.6f} grad={np.round((p - np.array([1, 0, 0])) / 0.1, 6)}")
        if cp == 0.8:
            assert np.isclose(p[0], 0.993262, atol=5e-7) and np.isclose(L, 0.006760, atol=5e-7)
        else:
            assert np.isclose(p[0], 0.880090, atol=5e-7) and np.isclose(L, 0.127731, atol=5e-7)
    l1, l2 = losses[0.8], losses[0.5]
    print("Contrastive loss ratio:", round(l2 / l1, 3),
          " positive-gradient ratio:", round(((1 - 0.8800902045) / 0.1) / ((1 - 0.9932623568) / 0.1), 3))
    assert np.isclose(l2 / l1, 18.894, atol=0.01)

    # Original multi-head attention cost/parameter example.
    d, h, T = 512, 8, 128
    dh = d // h
    per_head_macs = 2 * T * T * dh
    total_macs = h * per_head_macs
    print(f"MHSA cost: d_h={dh}, per-head MACs={per_head_macs:,}, all heads={total_macs:,}")
    print(f"Projection weights with biases: 4d^2+4d={4*d*d+4*d:,}; without biases: {4*d*d:,}")
    assert per_head_macs == 2_097_152 and total_macs == 16_777_216
    assert 4 * d * d + 4 * d == 1_050_624 and 4 * d * d == 1_048_576


def main() -> None:
    geometry()
    procedure()
    scaling()
    multihead()
    temperature()
    report()
    print("Wrote 5 vector PDFs to", OUTDIR)


if __name__ == "__main__":
    main()
