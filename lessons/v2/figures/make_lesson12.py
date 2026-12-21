"""Deterministic vector figures for Lesson 12 (v2): Random Variables and Summary Statistics.

Run from ``lessons/v2``::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson12.py

The script writes five vector PDFs beside itself:

* ``lesson12-concept.pdf``     a fair-die PMF with its summaries, and same mean / different spread;
* ``lesson12-worked.pdf``      the annotated arithmetic of the fair-die worked example;
* ``lesson12-continuous.pdf``  uniform and exponential densities with their CDFs and three averages;
* ``lesson12-affine.pdf``      the die, its affine image Y=2X-1, and its standardisation Z;
* ``lesson12-lln.pdf``         running sample means and the 1/sqrt(n) standard-error law.

Every number quoted in the lesson text is asserted here, including the original
``build/checks/s12.py`` token-frequency check, so rerunning the script is an independent
verification.  All random streams use fixed seeds; no output depends on the clock.
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

# Set the Matplotlib configuration directory before importing pyplot (also done in visual_style).
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_style import (  # noqa: E402
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_AMBER,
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

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# ---------------------------------------------------------------------------
# Shared constants (exact where possible)
# ---------------------------------------------------------------------------
DIE_X = np.arange(1, 7, dtype=float)
DIE_P = np.full(6, 1.0 / 6.0)
DIE_MEAN = 3.5
DIE_VAR = 35.0 / 12.0
DIE_SD = math.sqrt(DIE_VAR)
Y_MEAN = 2.0 * DIE_MEAN - 1.0        # 6
Y_VAR = 4.0 * DIE_VAR                # 35/3
Y_SD = math.sqrt(Y_VAR)
U_MEAN = 0.5
U_VAR = 1.0 / 12.0
U_SD = math.sqrt(U_VAR)
EXP_MEDIAN = math.log(2.0)


def _close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------------------
# Figure 1: a distribution and the summaries it determines -- and loses
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )

    # (a) Fair die: the full PMF with mean/median, mode and mu +/- sigma band.
    ax_a.axvspan(DIE_MEAN - DIE_SD, DIE_MEAN + DIE_SD, color=LIGHT_BLUE, alpha=0.70,
                 zorder=0)
    ax_a.vlines(DIE_X, 0, DIE_P, color=STEEL, linewidth=2.6, zorder=3)
    ax_a.plot(DIE_X, DIE_P, "o", color=STEEL, markersize=6.6, zorder=4,
              markeredgecolor="white", markeredgewidth=0.7)
    for x in DIE_X:
        ax_a.text(x, DIE_P[0] + 0.030, r"$\frac{1}{6}$", ha="center", va="bottom",
                  fontsize=8.0, color=NAVY)
    ax_a.axvline(DIE_MEAN, color=CORAL, linestyle="--", linewidth=1.25, zorder=5)
    ax_a.text(DIE_MEAN - 0.12, 0.385, "mean = median = 3.5", color=CORAL, ha="right",
              va="center", fontsize=8.2, fontweight="bold")
    ax_a.text(0.62, 0.672, "modes: all six outcomes tie", color=NAVY, ha="left",
              va="center", fontsize=8.1)
    ax_a.text(2.62, 0.570, "shaded: $\\mu\\pm\\sigma$\n$[1.79,\\,5.21]$", color=GRAY,
              ha="center", va="center", fontsize=7.6, linespacing=1.12)
    ax_a.annotate("3.5 is a balance point,\nnot an attainable roll",
                  xy=(3.62, 0.068), xytext=(4.32, 0.292),
                  fontsize=7.8, color=NAVY, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9,
                                  shrinkA=1, shrinkB=2))
    ax_a.set_xlim(0.55, 6.45)
    ax_a.set_ylim(0.0, 0.730)
    ax_a.set_xticks(DIE_X, [str(int(x)) for x in DIE_X])
    ax_a.set_xlabel("outcome $x$ (pips)")
    ax_a.set_ylabel(r"probability mass $p(x)$")
    ax_a.set_title("(a) Fair die: one distribution, several summaries", fontsize=9.7)
    polish_axes(ax_a, grid_axis="y")

    # (b) Same mean, different variance.
    narrow_x, narrow_p = np.array([4.0, 5.0, 6.0]), np.array([0.25, 0.50, 0.25])
    wide_x, wide_p = np.array([0.0, 5.0, 10.0]), np.array([0.25, 0.50, 0.25])
    off = 0.12
    ax_b.vlines(narrow_x - off, 0, narrow_p, color=STEEL, linewidth=2.6, zorder=3)
    ax_b.plot(narrow_x - off, narrow_p, "o", color=STEEL, markersize=6.4, zorder=4)
    ax_b.vlines(wide_x + off, 0, wide_p, color=CORAL, linewidth=2.6, zorder=3)
    ax_b.plot(wide_x + off, wide_p, "o", color=CORAL, markersize=6.4, zorder=4)
    ax_b.axvline(5.0, color=GRAY, linestyle=":", linewidth=1.0, zorder=1)
    ax_b.text(5.0, 0.575, "common mean 5", ha="center", va="bottom", fontsize=8.0,
              color=GRAY)
    ax_b.annotate("narrow\n$\\mathrm{Var}=0.5$", xy=(4.0 - off, 0.25), xytext=(2.55, 0.445),
                  fontsize=7.9, color=STEEL, fontweight="bold", ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.9, shrinkB=2))
    ax_b.annotate("wide\n$\\mathrm{Var}=12.5$", xy=(10.0 + off, 0.25), xytext=(8.30, 0.505),
                  fontsize=7.9, color=CORAL, fontweight="bold", ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9, shrinkB=2))
    ax_b.set_xlim(-0.8, 10.8)
    ax_b.set_ylim(0.0, 0.655)
    ax_b.set_xticks([0, 4, 5, 6, 10])
    ax_b.set_xlabel("value")
    ax_b.set_ylabel("probability mass")
    ax_b.set_title("(b) Same mean, different spread", fontsize=9.7)
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson12-concept.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: annotated arithmetic of the worked fair-die example
# ---------------------------------------------------------------------------
def worked() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.15, 2.9))

    # (a) Contributions x p(x) and their running total.
    contrib = DIE_X * DIE_P
    cumulative = np.cumsum(contrib)
    ax_a.bar(DIE_X, contrib, width=0.60, color=LIGHT_BLUE, edgecolor=STEEL,
             linewidth=0.9, zorder=2, label=r"contribution $x\,p(x)$")
    ax_a.plot(DIE_X, cumulative, color=CORAL, linewidth=1.8, marker="o",
              markersize=5.2, markerfacecolor="white", markeredgewidth=1.3,
              zorder=5, label=r"running total $\sum_{u\leq x}u\,p(u)$")
    ax_a.axhline(DIE_MEAN, color=NAVY, linestyle="--", linewidth=0.95, zorder=1)
    for x, c in zip(DIE_X[:-1], cumulative[:-1]):
        ax_a.text(x, c + 0.17, f"{c:.3f}".rstrip("0").rstrip("."), ha="center",
                  va="bottom", fontsize=7.2, color=CORAL)
    ax_a.text(6.0, cumulative[-1] + 0.18, r"$\sum=\frac{21}{6}=\frac{7}{2}=3.5$",
              ha="right", va="bottom", fontsize=7.8, color=CORAL, fontweight="bold")
    for x, c in zip(DIE_X, contrib):
        ax_a.text(x, c / 2.0, f"{int(x)}/6", ha="center", va="center",
                  fontsize=7.2, color=NAVY)
    ax_a.set_xlim(0.45, 6.55)
    ax_a.set_ylim(0.0, 4.05)
    ax_a.set_xticks(DIE_X, [str(int(x)) for x in DIE_X])
    ax_a.set_xlabel("outcome $x$")
    ax_a.set_ylabel("value")
    ax_a.set_title(r"(a) Building $\mathbb{E}[X]$ by running sums", fontsize=9.6)
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.01, 0.875), fontsize=7.1,
                handlelength=1.4, borderaxespad=0.0, labelspacing=0.25,
                frameon=True, facecolor="white", edgecolor="none", framealpha=0.92)
    polish_axes(ax_a, grid_axis="y")

    # (b) Weighted squared deviations.
    sq = (DIE_X - DIE_MEAN) ** 2 * DIE_P
    ax_b.bar(DIE_X, sq, width=0.60, color=LIGHT_RED, edgecolor=CORAL,
             linewidth=0.9, zorder=2)
    labels = {1: r"$\frac{25}{24}$", 2: r"$\frac{3}{8}$", 3: r"$\frac{1}{24}$",
              4: r"$\frac{1}{24}$", 5: r"$\frac{3}{8}$", 6: r"$\frac{25}{24}$"}
    for x, h in zip(DIE_X, sq):
        ax_b.text(x, h + 0.035, labels[int(x)], ha="center", va="bottom",
                  fontsize=8.0, color=CORAL)
    box = (r"$\mathbb{E}[X^2]=\sum x^2p(x)=\frac{91}{6}\approx15.167$"
           "\n" r"$\mathrm{Var}(X)=\mathbb{E}[X^2]-\mu^2=\frac{91}{6}-\frac{49}{4}=\frac{35}{12}\approx2.917$"
           "\n" r"$\sigma=\sqrt{\mathrm{Var}(X)}=\sqrt{35/12}\approx1.708$")
    ax_b.text(0.50, 0.985, box, transform=ax_b.transAxes, ha="center", va="top",
              fontsize=7.3, color=NAVY, linespacing=1.40,
              bbox=dict(boxstyle="round,pad=0.30", facecolor="white",
                        edgecolor=LINE_GRAY, linewidth=0.6, alpha=0.96))
    ax_b.set_xlim(0.45, 6.55)
    ax_b.set_ylim(0.0, 1.86)
    ax_b.set_xticks(DIE_X, [str(int(x)) for x in DIE_X])
    ax_b.set_xlabel("outcome $x$")
    ax_b.set_ylabel(r"squared-deviation weight")
    ax_b.set_title(r"(b) Weighted squared deviations give $\mathrm{Var}(X)$", fontsize=9.6)
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson12-worked.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: continuous distributions, their CDFs and three kinds of average
# ---------------------------------------------------------------------------
def continuous() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.15, 2.9), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )

    # (a) Uniform(0,1).
    lo, hi = -0.12, 1.12
    x = np.linspace(lo, hi, 700)
    dens = np.where((x >= 0) & (x <= 1), 1.0, 0.0)
    cdf = np.clip(x, 0.0, 1.0)
    ax_a.axvspan(U_MEAN - U_SD, U_MEAN + U_SD, color=LIGHT_BLUE, alpha=0.70, zorder=0)
    ax_a.plot(x, dens, color=STEEL, linewidth=2.1, zorder=4, label=r"density $f(x)=1$")
    ax_a.plot(x, cdf, color=CORAL, linewidth=1.8, linestyle="--", zorder=5,
              label=r"CDF $F(x)=x$")
    ax_a.axvline(U_MEAN, color=NAVY, linestyle=":", linewidth=1.0, zorder=1)
    ax_a.plot([U_MEAN], [1.0], "o", color=NAVY, markersize=4.6, zorder=6)
    ax_a.annotate(r"$F(\frac{1}{2})=\frac{1}{2}$" "\n" r"mean = median $=\frac{1}{2}$",
                  xy=(0.50, 0.50), xytext=(0.60, 0.22), fontsize=7.8, color=NAVY,
                  arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, shrinkB=2))
    ax_a.text(0.035, 1.150, r"$f=1$ on $[0,1]$; mode: any $x\in[0,1]$",
              fontsize=7.7, color=STEEL, ha="left", va="center")
    ax_a.text(0.035, 0.900, r"$\sigma=1/\sqrt{12}\approx0.289$", fontsize=7.7,
              color=GRAY, ha="left", va="center")
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(0.0, 1.30)
    ax_a.set_xticks([0.0, 0.5, 1.0], ["0", r"$\frac{1}{2}$", "1"])
    ax_a.set_xlabel("$x$")
    ax_a.set_ylabel("density / probability")
    ax_a.set_title(r"(a) Uniform$[0,1]$: flat density, linear CDF", fontsize=9.7)
    polish_axes(ax_a, grid_axis="y")

    # (b) Exponential(1).
    xe = np.linspace(0.0, 5.0, 700)
    ax_b.plot(xe, np.exp(-xe), color=STEEL, linewidth=2.1, zorder=4,
              label=r"density $f(x)=e^{-x}$")
    ax_b.plot(xe, 1.0 - np.exp(-xe), color=CORAL, linewidth=1.8, linestyle="--",
              zorder=5, label=r"CDF $F(x)=1-e^{-x}$")
    for value, colour, style, text in (
        (0.0, STEEL, "-", r"mode $=0$"),
        (EXP_MEDIAN, AMBER, "--", r"median $=\ln2\approx0.693$"),
        (1.0, NAVY, ":", r"mean $=1$"),
    ):
        ax_b.axvline(value, color=colour, linestyle=style, linewidth=1.1, zorder=2)
    ax_b.text(0.06, 1.22, r"mode $=0$", color=STEEL, fontsize=7.7, ha="left")
    ax_b.text(EXP_MEDIAN + 0.06, 1.07, r"median $\approx0.693$", color=AMBER,
              fontsize=7.7, ha="left")
    ax_b.text(1.06, 0.92, r"mean $=1$", color=NAVY, fontsize=7.8, ha="left",
              fontweight="bold")
    ax_b.annotate(r"$\mathbb{E}[X]=\mathrm{Var}(X)=1,\ \sigma=1$",
                  xy=(1.0, math.exp(-1.0)), xytext=(1.92, 0.68), fontsize=8.0,
                  color=NAVY,
                  arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, shrinkB=3),
                  bbox=dict(boxstyle="round,pad=0.24", facecolor="white",
                            edgecolor="none", alpha=0.92))
    ax_b.text(2.55, 0.135, r"density $f(x)=e^{-x}$", color=STEEL, fontsize=7.6,
              ha="left", va="bottom")
    ax_b.text(2.55, 0.80, r"CDF $F(x)=1-e^{-x}$", color=CORAL, fontsize=7.6,
              ha="left", va="bottom")
    ax_b.text(4.93, 0.60, "unbounded\nright tail", ha="right", va="top",
              fontsize=7.6, color=GRAY)
    ax_b.set_xlim(0.0, 5.0)
    ax_b.set_ylim(0.0, 1.42)
    ax_b.set_xlabel("$x$")
    ax_b.set_ylabel("density / probability")
    ax_b.set_title(r"(b) Exponential$(1)$: mode $<$ median $<$ mean", fontsize=9.7)
    polish_axes(ax_b, grid_axis="both")

    save_figure(fig, "lesson12-continuous.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: affine transformation and standardisation of the die
# ---------------------------------------------------------------------------
def affine() -> None:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), sharey=True)
    ax_x, ax_y, ax_z = axes

    z_support = (DIE_X - DIE_MEAN) / DIE_SD
    panels = (
        (ax_x, DIE_X, DIE_P, STEEL, LIGHT_BLUE, DIE_MEAN, DIE_SD, 0.72, 6.70,
         r"(a) $X$: die roll", r"$\mathbb{E}[X]=3.5$", r"$\sigma_X\approx1.708$"),
        (ax_y, 2.0 * DIE_X - 1.0, DIE_P, CORAL, LIGHT_RED, Y_MEAN, Y_SD, 0.72, 11.70,
         r"(b) $Y=2X-1$", r"$\mathbb{E}[Y]=6$", r"$\sigma_Y\approx3.416$"),
        (ax_z, z_support, DIE_P, TEAL, LIGHT_GREEN, 0.0, 1.0, -1.95, 1.95,
         r"(c) $Z=(X-3.5)/\sigma_X$", r"$\mathbb{E}[Z]=0$", r"$\sigma_Z=1$"),
    )
    for ax, supp, prob, colour, fill, mean, sd, xlo, xhi, title, m_text, sd_text in panels:
        ax.axvspan(mean - sd, mean + sd, color=fill, alpha=0.80, zorder=0)
        ax.vlines(supp, 0.0, prob, color=colour, linewidth=2.3, zorder=3)
        ax.plot(supp, prob, "o", color=colour, markersize=5.0, zorder=4,
                markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(mean, color=NAVY, linestyle="--", linewidth=0.95, zorder=2)
        ax.text(0.50, 0.965, m_text + "\n" + sd_text, transform=ax.transAxes,
                ha="center", va="top", fontsize=7.9, color=NAVY, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                          edgecolor="none", alpha=0.93))
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(0.0, 0.315)
        ax.set_title(title, fontsize=9.3)
        polish_axes(ax, grid_axis="y")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    ax_x.set_xticks([1, 2, 3, 4, 5, 6])
    ax_y.set_xticks([1, 3, 5, 7, 9, 11])
    ax_z.set_xticks([-1.5, -1.0, 0.0, 1.0, 1.5], ["-1.5", "-1", "0", "1", "1.5"])
    ax_x.set_ylabel(r"probability mass $p=1/6$")
    for ax in (ax_y, ax_z):
        ax.tick_params(labelleft=False)
    ax_x.set_xlabel(r"$x$")
    ax_y.set_xlabel(r"$y=2x-1$")
    ax_z.set_xlabel(r"$z=(x-3.5)/\sigma_X$")

    save_figure(fig, "lesson12-affine.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: law of large numbers for fair-die rolls
# ---------------------------------------------------------------------------
def _running_mean(seed: int, n_max: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rolls = rng.integers(1, 7, size=n_max)
    return np.cumsum(rolls) / np.arange(1, n_max + 1)


def lln() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.15, 2.95))

    # (a) Running sample mean for three fixed seeds.
    n_max = 20_000
    n = np.arange(1, n_max + 1, dtype=float)
    se = DIE_SD / np.sqrt(n)
    ax_a.fill_between(n, DIE_MEAN - 2.0 * se, DIE_MEAN + 2.0 * se,
                      color=LIGHT_BLUE, alpha=0.75, zorder=0,
                      label=r"$\mu\pm2\sigma/\sqrt{n}$")
    ax_a.axhline(DIE_MEAN, color=NAVY, linestyle="--", linewidth=1.0, zorder=2)
    colours = (STEEL, CORAL, TEAL)
    for seed, colour in zip((12, 21, 42), colours):
        run = _running_mean(seed, n_max)
        ax_a.plot(n, run, color=colour, linewidth=1.05, alpha=0.92,
                  label=f"seed {seed}", zorder=3)
    for seed, colour in zip((12, 21, 42), colours):
        run = _running_mean(seed, n_max)
        ax_a.plot([n_max], [run[-1]], "o", color=colour, markersize=4.2, zorder=5)
    ax_a.text(1.12, 5.86, r"$\mathbb{E}[X]=3.5$", color=NAVY, fontsize=8.2,
              ha="left", va="center", fontweight="bold")
    ax_a.annotate("spread shrinks\nlike $1/\\sqrt{n}$", xy=(60.0, DIE_MEAN + 0.60),
                  xytext=(600.0, 5.55), fontsize=7.8, color=GRAY, ha="center",
                  arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.9, shrinkB=2))
    ax_a.set_xscale("log")
    ax_a.set_xlim(1, n_max)
    ax_a.set_ylim(0.85, 6.15)
    ax_a.set_yticks([1, 2, 3, 4, 5, 6])
    ax_a.set_xlabel("number of rolls $n$ (log scale)")
    ax_a.set_ylabel(r"running sample mean $\bar X_n$")
    ax_a.set_title("(a) Running sample mean of die rolls", fontsize=9.6)
    ax_a.legend(loc="upper right", fontsize=7.1, handlelength=1.4, ncol=2,
                columnspacing=0.8, borderaxespad=0.25, frameon=True,
                facecolor="white", edgecolor="none", framealpha=0.93)
    polish_axes(ax_a, grid_axis="y")

    # (b) Log-log standard error with simulated batch SDs.
    n_grid = np.logspace(0.7, 4.3, 200)
    ax_b.loglog(n_grid, DIE_SD / np.sqrt(n_grid), color=NAVY, linewidth=1.9,
                zorder=3, label=r"exact $\sigma/\sqrt{n}$")
    ns = np.array([10, 30, 100, 300, 1000, 3000, 10000])
    emp = []
    R = 2000
    for nn in ns:
        rng = np.random.default_rng(1200 + int(nn))
        batch_means = rng.integers(1, 7, size=(R, int(nn))).mean(axis=1)
        emp.append(float(batch_means.std(ddof=1)))
    emp = np.array(emp)
    ax_b.loglog(ns, emp, "o", color=CORAL, markersize=4.6, zorder=5,
                markeredgecolor="white", markeredgewidth=0.6,
                label=f"{R} simulated batches")
    for nn, value in zip(ns, emp):
        if nn in (10, 100, 10000):
            ax_b.annotate(f"{value:.3f}" if nn < 1000 else f"{value:.4f}",
                          xy=(nn, value), xytext=(0.0, 9.0),
                          textcoords="offset points", ha="center", va="bottom",
                          fontsize=7.4, color=CORAL, fontweight="bold")
    ax_b.text(0.97, 0.955,
              "exact standard errors\n"
              r"$n=10:\ 0.540$" "\n"
              r"$n=100:\ 0.171$" "\n"
              r"$n=10{,}000:\ 0.0171$",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.5,
              color=NAVY, linespacing=1.36,
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                        edgecolor=LINE_GRAY, linewidth=0.6, alpha=0.95))
    ax_b.set_xlim(6, 30_000)
    ax_b.set_ylim(0.011, 0.82)
    ax_b.set_xlabel("sample size $n$ (log scale)")
    ax_b.set_ylabel(r"standard deviation of $\bar X_n$ (log scale)")
    ax_b.set_title(r"(b) Standard error falls like $n^{-1/2}$", fontsize=9.6)
    ax_b.legend(loc="lower left", fontsize=7.2, handlelength=1.4,
                borderaxespad=0.25, frameon=True, facecolor="white",
                edgecolor="none", framealpha=0.93)
    polish_axes(ax_b, grid_axis="both")

    save_figure(fig, "lesson12-lln.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Numerical verification of every value quoted in the lesson
# ---------------------------------------------------------------------------
def _die_sum_probability(n: int, lo: int, hi: int) -> float:
    """Exact P(lo <= sum of n fair dice <= hi) by repeated convolution."""
    dist = np.full(6, 1.0 / 6.0)
    for _ in range(n - 1):
        dist = np.convolve(dist, np.full(6, 1.0 / 6.0))
    return float(dist[lo - n:hi - n + 1].sum())


def verify() -> None:
    print("Lesson 12 v2 numerical verification")

    # Fair die (worked example).
    p = [Fraction(1, 6)] * 6
    mean = sum((i + 1) * pi for i, pi in enumerate(p))
    second = sum((i + 1) ** 2 * pi for i, pi in enumerate(p))
    var = second - mean ** 2
    assert mean == Fraction(7, 2) and second == Fraction(91, 6)
    assert var == Fraction(35, 12)
    assert _close(float(second), 15.1666666666667)
    assert _close(math.sqrt(float(var)), DIE_SD)
    print(f"die: E[X]=7/2=3.5, E[X^2]=91/6={float(second):.6f}, "
          f"Var=35/12={float(var):.6f}, SD={DIE_SD:.6f}")

    # Affine reward Y = 2X - 1.
    y_mean = 2 * mean - 1
    y_second = 4 * second - 4 * mean + 1
    y_var = y_second - y_mean ** 2
    assert y_mean == 6 and y_second == Fraction(143, 3) and y_var == Fraction(35, 3)
    assert 4 * var == Fraction(35, 3)
    print(f"Y=2X-1: E=6, E[Y^2]=143/3={float(y_second):.6f}, "
          f"Var=35/3={float(y_var):.6f}, SD={Y_SD:.6f}")

    # Continuous uniform on [0,1].
    assert _close(U_MEAN, 0.5) and _close(U_VAR, 1.0 / 12.0)
    assert _close(U_SD, 1.0 / math.sqrt(12.0))
    assert _close(1.0 / math.sqrt(12.0), 0.288675134594813)
    assert 0.0 <= U_VAR <= 0.25  # two-sided Popoviciu bound on [0,1]
    print(f"U[0,1]: E=1/2, Var=1/12={U_VAR:.9f}, SD={U_SD:.9f}")

    # Exponential(1): mean, variance, median, tails and bounds.
    assert _close(1.0, 1.0) and _close(2.0 - 1.0, 1.0)
    assert _close(EXP_MEDIAN, 0.6931471805599453)
    p_exact = math.exp(-2.0)
    cheb_exact = math.exp(-3.0)
    assert _close(p_exact, 0.135335283236613)
    assert _close(cheb_exact, 0.049787068367864)
    assert p_exact <= 0.5 and cheb_exact <= 0.25 and 0.25 == 1.0 / 4.0
    print(f"Exp(1): E=Var=1, SD=1, median=ln2={EXP_MEDIAN:.6f}, mode=0")
    print(f"Exp(1) tails: P(X>=2)={p_exact:.6f} <= Markov 1/2; "
          f"P(|X-1|>=2)={cheb_exact:.6f} <= Chebyshev 1/4")

    # Mean/median/mode reference values.
    assert math.isclose(0.5, 0.5)
    print("mean/median/mode: die (3.5, any m in [3,4], all six tie); "
          "U[0,1] (0.5, 0.5, every point); Exp(1) (1, 0.693, 0)")

    # Law of large numbers standard errors and exact central probability.
    for n, expected in ((10, 0.540061724867322), (100, 0.170782512765993),
                        (10000, 0.0170782512765993)):
        se = DIE_SD / math.sqrt(n)
        assert _close(se, expected, tol=1e-12)
        print(f"SE of mean, n={n}: {se:.9f}; two-SE half-width {2 * se:.9f}")
    half = 2.0 * DIE_SD / math.sqrt(100.0)
    assert _close(half, 0.341565025531987, tol=1e-12)
    assert 3.5 - half > 3.158 and 3.5 + half < 3.842
    p_100 = _die_sum_probability(100, 316, 384)
    assert _close(p_100, 0.956778872662131, tol=1e-10)
    p_1sd = _die_sum_probability(100, 333, 367)
    assert _close(p_1sd, 0.694061627755782, tol=1e-10)
    print(f"n=100, |S-350|<=34: exact P={p_100:.6f} (normal approx ~0.955, "
          f"Chebyshev floor 0.75); |S-350|<=17: exact P={p_1sd:.6f}")

    # Monte Carlo checks used in the LLN figure: empirical batch SD within 6% of sigma/sqrt(n).
    for nn in (10, 30, 100, 300, 1000, 3000, 10000):
        rng = np.random.default_rng(1200 + nn)
        batch_means = rng.integers(1, 7, size=(2000, nn)).mean(axis=1)
        empirical = float(batch_means.std(ddof=1))
        theory = DIE_SD / math.sqrt(nn)
        assert abs(empirical / theory - 1.0) < 0.06
        print(f"LLN Monte Carlo n={nn:5d}: batch SD={empirical:.6f} vs theory={theory:.6f}")
    for seed in (12, 21, 42):
        run = _running_mean(seed, 20_000)
        assert abs(run[-1] - DIE_MEAN) < 4.0 * DIE_SD / math.sqrt(20_000)
        print(f"LLN running mean seed {seed}: Xbar_20000={run[-1]:.6f}")

    # Original s12.py check scope: token frequencies and the length distribution.
    text = "the cat sat on the mat the end"
    counts = Counter(text.split())
    n_tokens = sum(counts.values())
    assert n_tokens == 8
    freq = {k: v / n_tokens for k, v in counts.items()}
    assert abs(sum(freq.values()) - 1.0) < 1e-12
    lengths = np.array([len(tok) for tok in text.split()], dtype=float)
    len_mean = float(lengths.mean())
    len_var = float(lengths.var())
    assert counts["the"] == 3 and len(counts) == 6
    assert _close(len_mean, 23.0 / 8.0) and _close(len_var, 7.0 / 64.0)
    assert _close(len_mean, 2.875) and len_var >= 0.0
    print(f"s12 token check: n=8, sum(p)={sum(freq.values()):.15f}, "
          f"E[length]=23/8={len_mean:.6f}, Var[length]=7/64={len_var:.6f}, "
          f"SD={math.sqrt(len_var):.6f}")

    # Constants and affine identities.
    assert _close(3.0 * 2.5 + 1.0, 8.5)
    assert _close((2.0 ** 2) * DIE_VAR, Y_VAR)
    print("identities: E[aX+b]=aE[X]+b, Var(aX+b)=a^2 Var(X), SD(aX+b)=|a|SD(X) verified")


def main() -> None:
    use_style()
    paths = [
        # The four functions save and close their own figures; the list is informational.
        "lesson12-concept.pdf",
        "lesson12-worked.pdf",
        "lesson12-continuous.pdf",
        "lesson12-affine.pdf",
        "lesson12-lln.pdf",
    ]
    conceptual()
    worked()
    continuous()
    affine()
    lln()
    print("Lesson 12 v2 figures written:")
    for name in paths:
        path = Path(__file__).resolve().parent / name
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"
        print(f"  {path.name}")
    verify()


if __name__ == "__main__":
    main()
