"""Deterministic vector figures for Lesson 14 (v2): Joint Distributions on a Discrete Grid.

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson14.py

All numerical panels are generated from the lesson's own 4 x 4 table
p(x, y) = (x + y) / 48, with the Monte Carlo check using a fixed seed.
The script asserts every key value quoted in the lesson.
"""
from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mathai-v2-mpl"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    BLUE_CMAP,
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

OUTDIR = Path(__file__).resolve().parent
K = 3
N_MC = 200_000
SEED = 20261414
DIVERGING = LinearSegmentedColormap.from_list("math_ai_difference", [CORAL, "#F7F7F7", STEEL])


# ---------------------------------------------------------------------------
# Exact table and assertions
# ---------------------------------------------------------------------------
def exact_table() -> dict:
    """Build the 4 x 4 table and every exact quantity used in the lesson."""
    xs = np.arange(K + 1, dtype=float)
    w = np.add.outer(xs, xs)  # w[y, x] = x + y
    total_weight = float(w.sum())
    p = w / total_weight
    p_x = p.sum(axis=0)  # sum over y, indexed by x
    p_y = p.sum(axis=1)  # sum over x, indexed by y
    s_grid = np.add.outer(xs, xs)  # s[y, x] = x + y

    counts = [int((s_grid == s).sum()) for s in range(2 * K + 1)]
    p_s = np.array([p[s_grid == s].sum() for s in range(2 * K + 1)])

    e_x = float((xs * p_x).sum())
    e_x2 = float((xs**2 * p_x).sum())
    e_y = float((xs * p_y).sum())
    var_x = e_x2 - e_x**2
    e_xy = float((w * xs[None, :] * xs[:, None]).sum() / total_weight)
    cov = e_xy - e_x * e_y
    corr = cov / var_x
    var_s = float((p_s * np.arange(2 * K + 1) ** 2).sum()) - e_x * e_x * 4.0
    var_s_direct = float((p_s * np.arange(2 * K + 1) ** 2).sum()) - (2 * e_x) ** 2

    product = np.outer(p_y, p_x)
    tv = 0.5 * float(np.abs(p - product).sum())

    conditional = np.array([[p[y, x] / p_x[x] for y in range(K + 1)] for x in range(K + 1)])
    cond_means = (conditional * xs[None, :]).sum(axis=1)
    p_s3_given_x = np.array([p[K - x, x] / p_x[x] for x in range(K + 1)])

    product_dist: dict[int, Fraction] = defaultdict(Fraction)
    for y in range(K + 1):
        for x in range(K + 1):
            product_dist[x * y] += Fraction(x + y, 48)
    e_product = sum(Fraction(value) * prob for value, prob in product_dist.items())
    e_product2 = sum(Fraction(value) ** 2 * prob for value, prob in product_dist.items())

    return {
        "w": w,
        "total_weight": total_weight,
        "p": p,
        "p_x": p_x,
        "p_y": p_y,
        "s_grid": s_grid,
        "counts": counts,
        "p_s": p_s,
        "e_x": e_x,
        "e_x2": e_x2,
        "e_y": e_y,
        "var_x": var_x,
        "e_xy": e_xy,
        "cov": cov,
        "corr": corr,
        "var_s": var_s,
        "var_s_direct": var_s_direct,
        "product": product,
        "tv": tv,
        "conditional": conditional,
        "cond_means": cond_means,
        "p_s3_given_x": p_s3_given_x,
        "product_dist": dict(sorted(product_dist.items())),
        "e_product": e_product,
        "e_product2": e_product2,
        "var_product": e_product2 - e_product**2,
    }


def general_k(k: int) -> dict:
    """Closed forms for a (k+1) x (k+1) grid with w = x + y."""
    weight_total = k * (k + 1) ** 2
    c = Fraction(1, weight_total)
    p_x = [Fraction(2 * x + k, 2 * k * (k + 1)) for x in range(k + 1)]
    cov = Fraction(-((k + 2) ** 2), 144)
    var_x = Fraction(11 * k * k + 20 * k - 4, 144)
    corr = cov / var_x
    var_s = Fraction(5 * k * k + 8 * k - 4, 36)
    return {
        "c": c,
        "p_x": p_x,
        "cov": cov,
        "var_x": var_x,
        "corr": corr,
        "var_s": var_s,
    }


def check_exact(t: dict) -> None:
    """Assertions for every exact value used in the text and figures."""
    assert t["total_weight"] == 48.0
    assert np.isclose(t["p"].sum(), 1.0, atol=1e-15)
    assert np.allclose(t["p"], np.array([[x + y for x in range(4)] for y in range(4)]) / 48)
    assert t["counts"] == [1, 2, 3, 4, 3, 2, 1]
    assert np.allclose(t["p_x"] * 48, [6, 10, 14, 18])
    assert np.allclose(t["p_y"] * 48, [6, 10, 14, 18])
    assert np.isclose(t["p"][1, 3], 4 / 48) and np.isclose(t["p"][0, 3], 3 / 48)
    assert np.isclose(t["p"][3, 0], 3 / 48)
    assert np.isclose(t["p_s"][3], 1 / 4, atol=1e-15)
    assert np.isclose(t["p_s"][:3].sum(), 1 / 6, atol=1e-15)
    assert np.isclose(t["p"][0, 0], 0.0)
    assert np.isclose(t["p_x"][0] * t["p_y"][0], 1 / 64, atol=1e-15)
    assert np.isclose(t["e_x"], 23 / 12, atol=1e-14)
    assert np.isclose(t["e_y"], 23 / 12, atol=1e-14)
    assert np.isclose(t["e_x2"], 19 / 4, atol=1e-14)
    assert np.isclose(t["var_x"], 155 / 144, atol=1e-14)
    assert np.isclose(t["e_xy"], 7 / 2, atol=1e-14)
    assert np.isclose(t["cov"], -25 / 144, atol=1e-14)
    assert np.isclose(t["corr"], -5 / 31, atol=1e-14)
    assert np.isclose(t["var_s"], 65 / 36, atol=1e-14)
    assert np.isclose(t["var_s_direct"], 65 / 36, atol=1e-14)
    assert np.isclose(t["tv"], 1 / 18, atol=1e-14)
    assert np.allclose(t["conditional"].sum(axis=1), 1.0, atol=1e-15)
    assert np.allclose(t["cond_means"], [7 / 3, 2, 13 / 7, 16 / 9], atol=1e-14)
    assert np.allclose(t["p_s3_given_x"], [1 / 2, 3 / 10, 3 / 14, 1 / 6], atol=1e-14)
    assert np.isclose((t["p_x"] * t["cond_means"]).sum(), t["e_y"], atol=1e-14)
    assert np.isclose(float(t["e_product"]), 7 / 2)
    assert np.isclose(float(t["e_product2"]), 21.0)
    assert np.isclose(float(t["var_product"]), 35 / 4)
    assert t["product_dist"][0] == Fraction(1, 4)
    assert t["product_dist"][9] == Fraction(1, 8)

    k2 = general_k(2)
    assert k2["c"] == Fraction(1, 18)
    assert sum(k2["p_x"]) == 1
    assert k2["p_x"] == [Fraction(1, 6), Fraction(1, 3), Fraction(1, 2)]
    assert k2["corr"] == Fraction(-1, 5)
    assert k2["var_s"] == Fraction(8, 9)
    k3 = general_k(3)
    assert k3["c"] == Fraction(1, 48)
    assert k3["corr"] == Fraction(-5, 31)
    assert k3["var_s"] == Fraction(65, 36)
    assert general_k(1)["corr"] == Fraction(-1, 3)
    for k in (1, 2, 3, 10, 100, 1000):
        corr = general_k(k)["corr"]
        assert abs(float(corr) - (-1 / 11)) > 0
    assert abs(float(general_k(1000)["corr"]) + 1 / 11) < 0.003


def monte_carlo(t: dict) -> dict:
    """Draw N_MC i.i.d. pairs from the exact table with a fixed seed."""
    rng = np.random.default_rng(SEED)
    probs = t["p"].ravel()
    flat = rng.choice(16, size=N_MC, p=probs)
    x = flat % 4
    y = flat // 4
    s = x + y
    product = x * y
    estimates = {
        "x": x,
        "y": y,
        "s": s,
        "product": product,
        "p_s3": float(np.mean(s == 3)),
        "p_le2": float(np.mean(s <= 2)),
        "e_xy": float(np.mean(product)),
        "corr": float(np.corrcoef(x, y)[0, 1]),
    }
    assert abs(estimates["p_s3"] - 0.25) < 0.004
    assert abs(estimates["p_le2"] - 1 / 6) < 0.004
    assert abs(estimates["e_xy"] - 3.5) < 0.02
    assert abs(estimates["corr"] + 5 / 31) < 0.006
    estimates["max_s_dev"] = float(np.max(np.abs(np.bincount(s, minlength=7) / N_MC - t["p_s"])))
    return estimates


# ---------------------------------------------------------------------------
# Figure 2: worked grid, event regions and procedure strip
# ---------------------------------------------------------------------------
def worked(t: dict) -> None:
    use_style()
    fig = plt.figure(figsize=(7.1, 3.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.30], hspace=0.42, wspace=0.20)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    axf = fig.add_subplot(gs[1, :])

    w = t["w"]
    row_sums = w.sum(axis=1)
    col_sums = w.sum(axis=0)

    # (a) weight table with row and column sums
    ax1.imshow(w, origin="lower", cmap=BLUE_CMAP, vmin=0, vmax=6,
               extent=(-0.5, 3.5, -0.5, 3.5))
    for y in range(4):
        for x in range(4):
            ax1.text(x, y, f"{int(w[y, x])}", ha="center", va="center",
                     fontsize=9.2, fontweight="bold",
                     color="white" if w[y, x] >= 5 else NAVY)
    for y in range(4):
        ax1.text(3.78, y, f"{int(row_sums[y])}", ha="center", va="center",
                 fontsize=8.8, color=STEEL, fontweight="bold")
    for x in range(4):
        ax1.text(x, -0.86, f"{int(col_sums[x])}", ha="center", va="center",
                 fontsize=8.8, color=STEEL, fontweight="bold")
    ax1.text(3.78, 3.74, "row\nsums", ha="center", va="center", fontsize=7.2, color=GRAY)
    ax1.text(4.02, -0.86, "$W=48$", ha="center", va="center", fontsize=8.2,
             color=CORAL, fontweight="bold")
    ax1.set_xlim(-0.62, 4.62)
    ax1.set_ylim(-1.22, 4.05)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels([f"$x={x}$" for x in range(4)], fontsize=7.8)
    ax1.set_yticklabels([f"$y={y}$" for y in range(4)], fontsize=7.8)
    ax1.grid(False)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_title("(a) Weights $w(x,y)=x+y$; sums in steel", fontsize=9.2, pad=6)

    # (b) normalised PMF with event regions
    p = t["p"]
    ax2.imshow(p, origin="lower", cmap=BLUE_CMAP, vmin=0, vmax=0.125,
               extent=(-0.5, 3.5, -0.5, 3.5))
    for y in range(4):
        for x in range(4):
            frac = str(Fraction(x + y, 48))
            ax2.text(x, y, frac, ha="center", va="center", fontsize=7.4,
                     color="white" if p[y, x] >= 0.085 else NAVY,
                     fontweight="bold" if (x + y) == 3 else "normal")
    # S <= 2 boundary (green dashed staircase)
    bx = [-0.5, 2.5, 2.5, 1.5, 1.5, 0.5, 0.5, -0.5, -0.5]
    by = [-0.5, -0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, -0.5]
    ax2.plot(bx, by, color=TEAL, lw=1.7, ls=(0, (4, 2)), zorder=5)
    # S = 3 anti-diagonal line through the four cell centres
    ax2.plot([-0.5, 3.5], [3.5, -0.5], color=CORAL, lw=2.0, zorder=6)
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(-0.55, 3.55)
    ax2.set_xticks(range(4))
    ax2.set_yticks(range(4))
    ax2.set_xticklabels([f"$x={x}$" for x in range(4)], fontsize=7.8)
    ax2.set_yticklabels([f"$y={y}$" for y in range(4)], fontsize=7.8)
    ax2.grid(False)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_title("(b) $p=w/48$; events: coral $S=3$, dashed $S\\leq2$", fontsize=9.0, pad=6)

    # procedure strip
    axf.set_xlim(0, 100)
    axf.set_ylim(0, 10)
    axf.axis("off")
    boxes = [
        (0.6, LIGHT_BLUE, STEEL, "1  Weights", "$w=x+y$;  $W=\\sum w=48$"),
        (25.6, SOFT_BLUE, STEEL, "2  Normalise", "$p(x,y)=w(x,y)/48$"),
        (50.6, LIGHT_GREEN, TEAL, "3  Sum a region", "event, row or column"),
        (75.6, AMBER_FILL, AMBER, "4  Renormalise", "conditional slice $p(y\\mid x)$"),
    ]
    for x0, fc, ec, head, line in boxes:
        axf.add_patch(FancyBboxPatch((x0, 1.2), 23.2, 7.6,
                                     boxstyle="round,pad=0.0,rounding_size=1.1",
                                     linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=2))
        axf.text(x0 + 11.6, 6.9, head, ha="center", va="center",
                 fontsize=8.0, fontweight="bold", color=NAVY, zorder=3)
        axf.text(x0 + 11.6, 3.5, line, ha="center", va="center",
                 fontsize=7.4, color=NAVY, zorder=3)
    for x0 in (23.85, 48.85, 73.85):
        axf.add_patch(FancyArrowPatch((x0, 5.0), (x0 + 1.65, 5.0),
                                      arrowstyle="-|>", mutation_scale=9,
                                      linewidth=1.1, color=GRAY, zorder=1))

    save_figure(fig, "lesson14-worked.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: joint PMF with marginals, product table, difference
# ---------------------------------------------------------------------------
def marginals(t: dict) -> None:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.85))
    p = t["p"]
    p_x = t["p_x"]
    p_y = t["p_y"]
    product = t["product"]

    def annotate(ax, values, fmt, fs=7.3, vmax=0.14):
        for y in range(4):
            for x in range(4):
                ax.text(x, y, fmt(values[y, x]), ha="center", va="center",
                        fontsize=fs, color="white" if values[y, x] > 0.105 else NAVY,
                        fontweight="bold" if (x, y) == (0, 0) else "normal")

    def style_grid(ax, title):
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels([f"$x={x}$\n{int(round(p_x[x] * 48))}/48" for x in range(4)],
                           fontsize=7.2)
        ax.set_yticklabels([f"$y={y}$\n{int(round(p_y[y] * 48))}/48" for y in range(4)],
                           fontsize=7.2)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=8.9, pad=6)

    ax = axes[0]
    ax.imshow(p, origin="lower", cmap=BLUE_CMAP, vmin=0, vmax=0.14,
              extent=(-0.5, 3.5, -0.5, 3.5))
    annotate(ax, p, lambda v: str(Fraction(int(round(v * 48)), 48)))
    style_grid(ax, "(a) Joint $p(x,y)$\nmarginals in tick labels")

    ax = axes[1]
    ax.imshow(product, origin="lower", cmap=BLUE_CMAP, vmin=0, vmax=0.14,
              extent=(-0.5, 3.5, -0.5, 3.5))
    annotate(ax, product, lambda v: f"{v:.3f}")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor=CORAL, lw=1.8))
    style_grid(ax, "(b) Product $p_Xp_Y$\nat $(0,0)$: $1/64>0$")

    ax = axes[2]
    diff = p - product
    ax.imshow(diff, origin="lower", cmap=DIVERGING, vmin=-0.016, vmax=0.016,
              extent=(-0.5, 3.5, -0.5, 3.5))
    for y in range(4):
        for x in range(4):
            ax.text(x, y, f"{diff[y, x]:+.3f}".replace("-", "$-$"), ha="center", va="center",
                    fontsize=7.1, color="white" if abs(diff[y, x]) > 0.012 else NAVY,
                    fontweight="bold" if (x, y) == (0, 0) else "normal")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, edgecolor=CORAL, lw=1.8))
    style_grid(ax, "(c) Difference $p-p_Xp_Y$\nTV $=1/18$")

    save_figure(fig, "lesson14-marginals.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: conditional slices, variance budget, correlation across k
# ---------------------------------------------------------------------------
def conditionals_covariance(t: dict) -> None:
    use_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.15, 3.0), gridspec_kw={"width_ratios": [1.12, 1.08, 0.98]}
    )
    cond = t["conditional"]
    means = t["cond_means"]

    ax1.imshow(cond, origin="lower", cmap=BLUE_CMAP, vmin=0, vmax=0.5,
               extent=(-0.5, 3.5, -0.5, 3.5))
    for x in range(4):
        for y in range(4):
            exact = {
                (0, 0): "0", (0, 1): "1/6", (0, 2): "1/3", (0, 3): "1/2",
                (1, 0): "1/10", (1, 1): "1/5", (1, 2): "3/10", (1, 3): "2/5",
                (2, 0): "1/7", (2, 1): "3/14", (2, 2): "2/7", (2, 3): "5/14",
                (3, 0): "1/6", (3, 1): "2/9", (3, 2): "5/18", (3, 3): "1/3",
            }[(x, y)]
            ax1.text(y, x, exact, ha="center", va="center", fontsize=7.0,
                     color="white" if cond[x, y] >= 0.34 else NAVY)
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels([f"$y={y}$" for y in range(4)], fontsize=7.4)
    ax1.set_yticklabels([f"$x={x}$: {means[x]:.3f}" for x in range(4)], fontsize=7.0)
    ax1.set_xlabel("$y$", fontsize=8.5, labelpad=1)
    ax1.grid(False)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_title("(a) $p(y\\mid x)$; row means at left", fontsize=8.8, pad=6)

    # (b) variance waterfall
    var_x = t["var_x"]
    two_cov = 2 * t["cov"]
    var_s = t["var_s"]
    base = var_x + var_x
    bars = [
        (0, 0, var_x, STEEL, r"$\mathrm{Var}(X)$"),
        (1, var_x, base, BLUE, r"$\mathrm{Var}(Y)$"),
        (2, base + two_cov, base, CORAL, r"$2\mathrm{Cov}(X,Y)$"),
        (3, 0, var_s, TEAL, r"$\mathrm{Var}(S)$"),
    ]
    for xpos, bottom, top, colour, label in bars:
        ax2.bar(xpos, top - bottom, bottom=bottom, width=0.62, color=colour,
                edgecolor=NAVY, linewidth=0.6, alpha=0.88)
    ax2.plot([0.31, 0.69], [var_x, var_x], color=GRAY, lw=0.8, ls=":")
    ax2.plot([1.31, 1.69], [base, base], color=GRAY, lw=0.8, ls=":")
    ax2.plot([2.31, 2.69], [var_s, var_s], color=GRAY, lw=0.8, ls=":")
    ax2.axhline(base, color=LINE_GRAY, lw=0.9, ls="--")
    ax2.text(0.02, base + 0.10, "if independent: $2.153$", ha="left", va="bottom",
             fontsize=7.0, color=GRAY)
    ax2.text(0, var_x - 0.08, f"{var_x:.3f}", ha="center", va="top",
             fontsize=7.3, color="white", fontweight="bold")
    ax2.text(1, base - 0.08, f"{base:.3f}", ha="center", va="top",
             fontsize=7.3, color="white", fontweight="bold")
    ax2.text(2, base - 0.08, f"$-${abs(two_cov):.3f}", ha="center", va="top",
             fontsize=7.3, color="white", fontweight="bold")
    ax2.text(3, var_s - 0.08, f"{var_s:.3f}", ha="center", va="top",
             fontsize=7.3, color="white", fontweight="bold")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([r"$\mathrm{Var}X$", r"$\mathrm{Var}Y$", r"$2\mathrm{Cov}$", r"$\mathrm{Var}S$"],
                        fontsize=7.3)
    ax2.set_ylim(0, 2.65)
    ax2.set_ylabel("variance", fontsize=8.5)
    ax2.set_title("(b) Variance budget of $S=X+Y$", fontsize=8.8, pad=6)
    polish_axes(ax2, grid_axis="y")

    # (c) correlation as a function of grid maximum k
    ks = np.arange(1, 41)
    corrs = -(ks + 2.0) ** 2 / (11.0 * ks**2 + 20.0 * ks - 4.0)
    ax3.plot(ks, corrs, color=NAVY, lw=1.8, zorder=4)
    ax3.axhline(-1 / 11, color=LINE_GRAY, lw=0.9, ls="--", zorder=1)
    ax3.text(40, -1 / 11 + 0.012, "limit $-1/11$", ha="right", va="bottom",
             fontsize=7.2, color=GRAY)
    ax3.plot([3], [-5 / 31], "o", color=CORAL, ms=5.0, zorder=5)
    ax3.annotate("$k=3$: $-5/31$", xy=(3, -5 / 31), xytext=(10, -0.30),
                 fontsize=7.2, color=CORAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8, shrinkA=1, shrinkB=2))
    ax3.set_xlim(0.5, 40.5)
    ax3.set_ylim(-0.36, -0.07)
    ax3.set_xlabel("grid maximum $k$", fontsize=8.5)
    ax3.set_ylabel("$\\mathrm{Corr}(X,Y)$", fontsize=8.5)
    ax3.set_title("(c) Correlation across grid sizes", fontsize=8.8, pad=6)
    polish_axes(ax3)

    save_figure(fig, "lesson14-conditionals.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: seeded Monte Carlo convergence and S distribution
# ---------------------------------------------------------------------------
def sampling(t: dict, mc: dict) -> None:
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.85))
    s = mc["s"]
    checkpoints = np.unique(
        np.round(np.logspace(np.log10(20), np.log10(N_MC), 28)).astype(int)
    )
    checkpoints = checkpoints[checkpoints <= N_MC]
    if checkpoints[-1] != N_MC:
        checkpoints = np.append(checkpoints, N_MC)
    est_s3 = np.array([np.mean(s[:n] == 3) for n in checkpoints])
    est_le2 = np.array([np.mean(s[:n] <= 2) for n in checkpoints])

    for p_exact, colour, fill, label in [
        (0.25, STEEL, LIGHT_BLUE, r"$P(S=3)$"),
        (1 / 6, CORAL, LIGHT_RED, r"$P(S\leq2)$"),
    ]:
        se = np.sqrt(p_exact * (1 - p_exact) / checkpoints)
        ax1.fill_between(checkpoints, p_exact - 1.96 * se, p_exact + 1.96 * se,
                         color=fill, alpha=0.7, lw=0, zorder=1)
        ax1.axhline(p_exact, color=colour, lw=1.0, ls="--", zorder=2)
    ax1.semilogx(checkpoints, est_s3, "o-", color=STEEL, ms=2.1, lw=1.1,
                 label=r"$P(S=3)$ estimate", zorder=4)
    ax1.semilogx(checkpoints, est_le2, "o-", color=CORAL, ms=2.1, lw=1.1,
                 label=r"$P(S\leq2)$ estimate", zorder=4)
    ax1.text(0.985, 0.04,
             f"final: {est_s3[-1]:.5f}, {est_le2[-1]:.5f}",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.1,
             color=NAVY,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.88))
    ax1.set_xlabel("number of draws $N$ (log scale)", fontsize=8.5)
    ax1.set_ylabel("probability", fontsize=8.5)
    ax1.set_title("(a) Running estimates; bands are 95% MC error", fontsize=8.8, pad=6)
    ax1.legend(loc="upper right", fontsize=7.2, handlelength=1.4, borderaxespad=0.2)
    ax1.set_ylim(0.04, 0.46)
    polish_axes(ax1)

    exact = t["p_s"]
    empirical = np.bincount(s, minlength=7) / N_MC
    xs = np.arange(7)
    ax2.bar(xs, exact, width=0.62, color=STEEL, alpha=0.55, edgecolor=NAVY,
            linewidth=0.6, label="exact $p_S(s)$", zorder=2)
    ax2.plot(xs, empirical, "o", color=CORAL, ms=5.0, label=f"empirical ($N={N_MC:,}$)", zorder=5)
    ax2.plot(xs, empirical, color=CORAL, lw=0.8, zorder=4)
    for s_value in (3, 4):
        ax2.text(s_value, exact[s_value] + 0.018, f"{exact[s_value]:.3f}",
                 ha="center", va="bottom", fontsize=7.2, color=NAVY)
    ax2.text(0.02, 0.96,
             f"max $|\\hat p_S-p_S|$ = {mc['max_s_dev']:.4f}",
             transform=ax2.transAxes, ha="left", va="top", fontsize=7.2, color=GRAY)
    ax2.set_xticks(xs)
    ax2.set_xlabel("$s=x+y$", fontsize=8.5)
    ax2.set_ylabel("probability", fontsize=8.5)
    ax2.set_ylim(0, 0.33)
    ax2.set_title("(b) $S=X+Y$: exact table vs sampled draws", fontsize=8.8, pad=6)
    ax2.legend(loc="upper right", fontsize=7.2, handlelength=1.2, borderaxespad=0.3)
    polish_axes(ax2, grid_axis="y")

    save_figure(fig, "lesson14-sampling.pdf")
    plt.close(fig)


def main() -> None:
    t = exact_table()
    check_exact(t)
    mc = monte_carlo(t)

    print("Lesson 14 exact enumeration checks")
    print(f"  W = {t['total_weight']:.0f}, c = 1/{t['total_weight']:.0f}")
    print(f"  diagonal counts = {t['counts']}")
    print(f"  P(S=3) = {t['p_s'][3]:.6f}, P(S<=2) = {t['p_s'][:3].sum():.6f}")
    print(f"  p_X = {t['p_x']}, p_Y = {t['p_y']}")
    print(f"  E[X] = {t['e_x']:.6f}, Var(X) = {t['var_x']:.6f}, E[XY] = {t['e_xy']:.6f}")
    print(f"  Cov = {t['cov']:.6f}, Corr = {t['corr']:.6f}, Var(S) = {t['var_s']:.6f}")
    print(f"  TV(p, p_X p_Y) = {t['tv']:.6f}")
    print(f"  E[XY] via P=XY table = {float(t['e_product']):.6f}, Var(P) = {float(t['var_product']):.6f}")
    print("Lesson 14 seeded Monte Carlo checks")
    print(f"  N = {N_MC}, seed = {SEED}")
    print(f"  P(S=3) estimate = {mc['p_s3']:.6f}")
    print(f"  P(S<=2) estimate = {mc['p_le2']:.6f}")
    print(f"  E[XY] estimate = {mc['e_xy']:.6f}")
    print(f"  Corr estimate = {mc['corr']:.6f}")
    print(f"  max |empirical p_S - exact p_S| = {mc['max_s_dev']:.6f}")

    worked(t)
    marginals(t)
    conditionals_covariance(t)
    sampling(t, mc)


if __name__ == "__main__":
    main()
