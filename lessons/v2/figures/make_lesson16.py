"""Generate the deterministic vector figures for Lesson 16 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson16.py

Every random draw uses ``numpy.random.default_rng`` with a fixed seed.  The script
asserts the analytic values quoted in the lesson and the Monte Carlo tolerances
used by the numerical figures.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

# ---------------------------------------------------------------------------
# Constants and analytic checks
# ---------------------------------------------------------------------------
MU = 0.8
SIGMA = 0.5
Z_95 = 1.959963984540054
T_CRIT = {
    3: 4.302652729749462,
    5: 2.7764451051977934,
    10: 2.262157162798205,
    20: 2.0930240544083087,
    30: 2.045229642132704,
    50: 2.0095752371292392,
    100: 1.9842169515864172,
    400: 1.9659272959208818,
}
# Gamma population with mean 0.8 and standard deviation 0.5 (skewness 1.25).
G_SHAPE = (MU / SIGMA) ** 2
G_SCALE = SIGMA**2 / MU
assert math.isclose(G_SHAPE * G_SCALE, MU, rel_tol=1e-12)
assert math.isclose(G_SHAPE * G_SCALE**2, SIGMA**2, rel_tol=1e-12)


def gamma_pdf(x, shape, scale):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    pos = x > 0
    log_density = (
        (shape - 1.0) * np.log(x[pos])
        - x[pos] / scale
        - math.lgamma(shape)
        - shape * math.log(scale)
    )
    out[pos] = np.exp(log_density)
    return out


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))


def normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def temperature_pmf(z, temperature):
    """Categorical pmf for logits ``z`` at the given temperature."""
    z = np.asarray(z, dtype=float)
    w = np.exp(z / temperature)
    p = w / w.sum()
    k = np.arange(len(z), dtype=float)
    mean = float((p * k).sum())
    second = float((p * k**2).sum())
    var = second - mean**2
    entropy = float(-(p * np.log(p)).sum())
    return p, mean, second, var, entropy


def check_analytic() -> None:
    """Assert every numeric value quoted in the running text and captions."""
    n = 100
    se = SIGMA / math.sqrt(n)
    assert math.isclose(se, 0.05, rel_tol=1e-12)
    assert math.isclose(se**2, 0.0025, rel_tol=1e-12)
    assert math.isclose(Z_95 * se, 0.0979981992270027, rel_tol=1e-12)
    assert math.isclose(MU - Z_95 * se, 0.7020018007729973, rel_tol=1e-12)
    assert math.isclose(MU + Z_95 * se, 0.8979981992270027, rel_tol=1e-12)
    assert math.isclose(2.0 * normal_cdf(2.0) - 1.0, 0.9544997361036416, rel_tol=1e-12)
    assert math.isclose(2.0 * normal_cdf(1.96) - 1.0, 0.950004209703559, rel_tol=1e-12)
    assert math.isclose(SIGMA / math.sqrt(400), 0.025, rel_tol=1e-12)
    assert math.isclose(Z_95 * 0.025, 0.0489990996135, rel_tol=1e-9)

    # Two layers, each with standard deviation 0.1 and correlation 0.5.
    assert math.isclose(math.sqrt(0.02), 0.1414213562373095, rel_tol=1e-12)
    assert math.isclose(math.sqrt(0.03), 0.17320508075688773, rel_tol=1e-12)

    # n = 100, sigma = 0.5, equicorrelation rho.
    expected = {0.1: (0.02725, 0.1650757401921918, 9.174311926605505),
                0.5: (0.12625, 0.35531676008879737, 1.9801980198019802)}
    for rho, (var, sd, n_eff) in expected.items():
        factor = 1.0 + 99.0 * rho
        assert math.isclose(SIGMA**2 / 100.0 * factor, var, rel_tol=1e-12)
        assert math.isclose(math.sqrt(var), sd, rel_tol=1e-12)
        assert math.isclose(100.0 / factor, n_eff, rel_tol=1e-12)
    assert math.isclose(SIGMA * math.sqrt(0.1), 0.15811388300841897, rel_tol=1e-12)
    assert math.isclose(SIGMA * math.sqrt(0.5), 0.3535533905932738, rel_tol=1e-12)
    assert math.isclose(100.0 / 20.9, 4.784688995215311, rel_tol=1e-12)

    # Indicators: T = 128, p = 0.05.
    assert math.isclose(128 * 0.05, 6.4, rel_tol=1e-12)
    assert math.isclose(128 * 0.05 * 0.95, 6.08, rel_tol=1e-12)
    assert math.isclose(128 * 0.05 * 0.95 * (1 + 127 * 0.01), 13.8016, rel_tol=1e-12)

    # Two-model comparison.
    se_single = 0.5 / math.sqrt(1000)
    se_diff = math.sqrt(2.0) * se_single
    assert math.isclose(se_single, 0.015811388300841896, rel_tol=1e-12)
    assert math.isclose(se_diff, 0.022360679774997897, rel_tol=1e-12)
    assert math.isclose(1.96 * se_diff, 0.04382693235899588, rel_tol=1e-12)
    assert math.isclose(0.006 / se_diff, 0.2683281572999748, rel_tol=1e-12)
    assert math.isclose(0.006 / (0.5 * math.sqrt(1.0 / 1000.0)), 0.37947331922020555, rel_tol=1e-12)

    # Exercise 6: t_15 interval for n = 16, s = 0.8.
    assert math.isclose(0.8 / 4.0, 0.2, rel_tol=1e-12)
    assert math.isclose(2.131449545559776 * 0.2, 0.4262899091119552, rel_tol=1e-12)
    assert math.isclose(1.96 * 0.2, 0.392, rel_tol=1e-12)
    assert math.isclose(2.131449545559776 / 1.96, 1.0874742579386611, rel_tol=1e-12)

    # Temperature sampling: logits (2, 1, 0).
    z = np.array([2.0, 1.0, 0.0])
    p1, m1, m21, v1, h1 = temperature_pmf(z, 1.0)
    p2, m2, m22, v2, h2 = temperature_pmf(z, 2.0)
    assert np.allclose(p1, [0.66524096, 0.24472847, 0.09003057], atol=1e-8)
    assert np.allclose(p2, [0.50648039, 0.30719589, 0.18632372], atol=1e-8)
    assert math.isclose(m1, 0.42478961739555854, rel_tol=1e-12)
    assert math.isclose(v1, 0.4244045446892545, rel_tol=1e-12)
    assert math.isclose(m2, 0.6798433321701935, rel_tol=1e-12)
    assert math.isclose(v2, 0.5903038223256165, rel_tol=1e-12)
    assert math.isclose(h1, 0.8323955818399389, rel_tol=1e-12)
    assert math.isclose(h2, 1.0201913367268314, rel_tol=1e-12)
    assert v2 > v1 and not math.isclose(m2, m1, rel_tol=1e-3)

    # Bias-variance shrinkage for c * sample mean.
    c_star = MU**2 / (MU**2 + SIGMA**2 / 100.0)
    assert math.isclose(c_star, 0.9961089494163425, rel_tol=1e-12)
    assert math.isclose(c_star**2 * SIGMA**2 / 100.0 + ((c_star - 1.0) * MU) ** 2,
                        0.002490272373540856, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Figure 1: population versus sampling distribution (conceptual)
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.1, 2.82), gridspec_kw={"width_ratios": [1.0, 1.12]}
    )

    x = np.linspace(0.0, 2.4, 700)
    pop = gamma_pdf(x, G_SHAPE, G_SCALE)
    ax_a.plot(x, pop, color=NAVY, linewidth=1.9, zorder=4)
    ax_a.fill_between(x, 0, pop, color=LIGHT_BLUE, alpha=0.55, zorder=1)
    ax_a.axvline(MU, color=CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax_a.text(
        0.86,
        1.255,
        r"mean $\mu=0.80$",
        fontsize=8.4,
        color=CORAL,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax_a.annotate(
        "",
        xy=(MU + SIGMA, 0.28),
        xytext=(MU - SIGMA, 0.28),
        arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.25),
        zorder=5,
    )
    ax_a.plot([MU - SIGMA, MU - SIGMA], [0.26, 0.30], color=AMBER, lw=1.2, zorder=5)
    ax_a.plot([MU + SIGMA, MU + SIGMA], [0.26, 0.30], color=AMBER, lw=1.2, zorder=5)
    ax_a.text(
        MU,
        0.315,
        r"SD $\sigma=0.50$",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color=AMBER,
        fontweight="bold",
    )
    ax_a.text(
        0.04,
        0.96,
        "one observation\n" + r"Gamma$(2.56,\ 0.3125)$",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.8,
        color=NAVY,
    )
    ax_a.set_xlim(0.0, 2.4)
    ax_a.set_ylim(0.0, 1.36)
    ax_a.set_xlabel("loss of one example")
    ax_a.set_ylabel("density")
    ax_a.set_title(r"(a) Population: individual losses", fontsize=10)
    polish_axes(ax_a, grid_axis="y")

    x2 = np.linspace(0.18, 1.72, 800)
    for n, colour in ((5, TEAL), (25, STEEL), (100, NAVY)):
        se = SIGMA / math.sqrt(n)
        density = gamma_pdf(x2, n * G_SHAPE, G_SCALE / n)
        ax_b.plot(
            x2,
            density,
            color=colour,
            linewidth=1.8,
            label=fr"$n={n}$: SE $={se:.3f}$",
            zorder=3,
        )
        ax_b.fill_between(x2, 0, density, color=colour, alpha=0.07, zorder=1)
    ax_b.axvline(MU, color=CORAL, linestyle="--", linewidth=1.0, zorder=2)
    ax_b.text(MU + 0.015, 9.25, r"$\mu=0.80$", color=CORAL, fontsize=8.4, va="top")
    ax_b.set_xlim(0.18, 1.72)
    ax_b.set_ylim(0.0, 9.6)
    ax_b.set_xlabel(r"sample mean loss $\bar L$")
    ax_b.set_ylabel(r"density of $\bar L$")
    ax_b.set_title(r"(b) Sampling distribution of the mean", fontsize=10)
    ax_b.legend(loc="upper right", fontsize=8.0, handlelength=1.4, borderaxespad=0.3)
    ax_b.text(
        0.97,
        0.56,
        r"spread $=$ SE $=\sigma/\sqrt{n}$",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color=GRAY,
    )
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson16-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: annotated worked-example procedure and interval widths
# ---------------------------------------------------------------------------
def procedure() -> None:
    use_style()
    fig = plt.figure(figsize=(7.0, 3.42))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.55, 1.0], hspace=0.14)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(36, 99)
    ax.axis("off")

    boxes = [
        (0.7, LIGHT_BLUE, STEEL, r"1 $\cdot$ Model",
         ["i.i.d.; finite $\\sigma$", "$\\mu=0.80,\\ \\sigma=0.50$",
          "$n=100$"]),
        (25.5, SOFT_BLUE, STEEL, r"2 $\cdot$ Standard error",
         ["$\\mathrm{Var}(\\bar L)=\\sigma^2/n$", "$=0.25/100=0.0025$",
          "$\\mathrm{SE}=\\sqrt{0.0025}=0.050$"]),
        (50.3, LIGHT_GREEN, TEAL, r"3 $\cdot$ Multiplier",
         ["$z_{0.975}=1.960$", "$1.960\\times0.050$",
          "$=0.098$"]),
        (75.1, AMBER_FILL, AMBER, r"4 $\cdot$ Interval",
         ["$0.80\\pm0.098$", "$[0.702,\\ 0.898]$",
          "$\\pm2\\,$SE: $95.45\\%$"]),
    ]
    w, y0, h = 23.8, 43.0, 49.0
    for x0, fc, ec, heading, lines in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle="round,pad=0.0,rounding_size=1.5",
                linewidth=1.1,
                edgecolor=ec,
                facecolor=fc,
                zorder=2,
            )
        )
        ax.text(
            x0 + w / 2,
            y0 + h - 7.5,
            heading,
            ha="center",
            va="center",
            fontsize=8.1,
            fontweight="bold",
            color=NAVY,
            zorder=3,
        )
        for k, line in enumerate(lines):
            ax.text(
                x0 + w / 2,
                y0 + h - 19.0 - k * 8.4,
                line,
                ha="center",
                va="center",
                fontsize=6.9 if k < 2 else 7.7,
                color=NAVY,
                zorder=3,
                fontweight=("bold" if k == 2 else "normal"),
            )

    next_lefts = (25.5, 50.3, 75.1)
    labels = ("variance", "multiply", "centre $\\pm$ half-width")
    for x0, nx, label in zip((0.7, 25.5, 50.3), next_lefts, labels):
        ax.add_patch(
            FancyArrowPatch(
                (x0 + w + 0.10, y0 + h / 2),
                (nx - 0.10, y0 + h / 2),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.4,
                color=GRAY,
                zorder=1,
            )
        )
        ax.text(
            (x0 + w + nx) / 2,
            y0 + h + 2.7,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=GRAY,
            style="italic",
        )

    axb = fig.add_subplot(gs[1])
    ns = [25, 100, 400]
    ypos = [2, 1, 0]
    colours = [TEAL, STEEL, NAVY]
    for n, y, colour in zip(ns, ypos, colours):
        half = Z_95 * SIGMA / math.sqrt(n)
        axb.errorbar(
            [MU],
            [y],
            xerr=[half],
            fmt="o",
            color=colour,
            ecolor=colour,
            elinewidth=1.8,
            capsize=3.2,
            capthick=1.5,
            markersize=4.6,
            zorder=3,
        )
        axb.text(
            MU,
            y + 0.27,
            f"$\\pm${half:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=colour,
        )
    axb.axvline(MU, color=CORAL, linestyle="--", linewidth=0.9, zorder=1)
    axb.set_yticks(
        ypos,
        [r"$n=25$  (SE 0.100)", r"$n=100$  (SE 0.050)", r"$n=400$  (SE 0.025)"],
        fontsize=8.2,
    )
    axb.set_ylim(-0.75, 2.85)
    axb.set_xlim(0.57, 1.03)
    axb.set_xlabel("95% confidence interval for the mean loss (centred at 0.80)", fontsize=8.6)
    axb.tick_params(axis="x", labelsize=8)
    axb.set_title(
        r"Four times the data halves the standard error and the half-width",
        fontsize=9.2,
        loc="left",
        pad=6,
    )
    polish_axes(axb, grid_axis="x")

    save_figure(fig, "lesson16-procedure.pdf")


# ---------------------------------------------------------------------------
# Figure 3: simulated sampling distributions by sample size
# ---------------------------------------------------------------------------
def sampling_histograms() -> None:
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.62))
    R = 200_000
    panels = [(2, 1611), (10, 1612), (50, 1613)]
    xgrid = np.linspace(0.08, 1.92, 700)
    print("Sampling histograms (R = 200,000; Gamma(2.56, 0.3125)):")
    for idx, (n, seed) in enumerate(panels):
        rng = np.random.default_rng(seed)
        means = rng.gamma(G_SHAPE, G_SCALE, size=(R, n)).mean(axis=1)
        se = SIGMA / math.sqrt(n)
        emp_mean = float(means.mean())
        emp_sd = float(means.std(ddof=1))
        theo_skew = 2.0 / math.sqrt(G_SHAPE * n)
        assert abs(emp_mean - MU) < 0.004, (n, emp_mean)
        assert abs(emp_sd - se) / se < 0.01, (n, emp_sd, se)
        print(
            f"  n={n:2d}: mean={emp_mean:.4f}, SD={emp_sd:.4f} (theory {se:.4f}), "
            f"skew={theo_skew:.3f}"
        )
        ax = axes[idx]
        bins = np.linspace(0.08, 1.92, 56)
        ax.hist(
            means,
            bins=bins,
            density=True,
            color=LIGHT_BLUE,
            edgecolor=STEEL,
            linewidth=0.35,
            alpha=0.88,
            label=r"simulated $\bar X$",
            zorder=2,
        )
        ax.plot(
            xgrid,
            normal_pdf(xgrid, MU, se),
            color=CORAL,
            linewidth=1.8,
            label=r"$N(\mu,\sigma^2/n)$",
            zorder=4,
        )
        ax.axvline(MU, color=NAVY, linestyle="--", linewidth=0.9, zorder=3)
        peak = 1.0 / (se * math.sqrt(2.0 * math.pi))
        ax.set_xlim(0.08, 1.92)
        ax.set_ylim(0.0, peak * 1.36)
        ax.set_title(f"({'abc'[idx]}) $n = {n}$", fontsize=10)
        ax.set_xlabel(r"sample mean $\bar X$", fontsize=9)
        if idx == 0:
            ax.set_ylabel("density", fontsize=9)
            ax.legend(loc="upper left", fontsize=7.2, handlelength=1.2, borderaxespad=0.25)
        ax.text(
            0.97,
            0.96,
            f"SE = {se:.3f}\nsim SD = {emp_sd:.3f}\nskew = {theo_skew:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.4,
            color=NAVY,
            linespacing=1.22,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor="none",
                alpha=0.88,
            ),
            zorder=6,
        )
        polish_axes(ax, grid_axis="y")
    save_figure(fig, "lesson16-sampling.pdf")


# ---------------------------------------------------------------------------
# Figure 4: dependence -- SE floor and a Monte Carlo check
# ---------------------------------------------------------------------------
def dependence() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.85))

    ns = np.geomspace(2.0, 10_000.0, 400)
    rhos = [0.0, 0.1, 0.5, 0.9]
    colours = [NAVY, TEAL, AMBER, CORAL]
    for rho, colour in zip(rhos, colours):
        var = SIGMA**2 * (1.0 + (ns - 1.0) * rho) / ns
        ax_a.plot(
            ns,
            np.sqrt(var),
            color=colour,
            linewidth=1.8,
            label=fr"$\rho={rho:g}$" + (" (i.i.d.)" if rho == 0 else ""),
            zorder=3,
        )
        if rho > 0:
            limit = SIGMA * math.sqrt(rho)
            ax_a.axhline(limit, color=colour, linestyle=":", linewidth=0.95, alpha=0.9, zorder=1)
            ax_a.text(
                9600,
                limit + 0.013,
                f"limit {limit:.3f}",
                ha="right",
                va="bottom",
                fontsize=7.3,
                color=colour,
            )
    ax_a.set_xscale("log")
    ax_a.set_xlim(2, 10_000)
    ax_a.set_ylim(0, 0.68)
    ax_a.set_xticks([2, 10, 100, 1000, 10_000])
    ax_a.set_xticklabels(["2", "10", "100", "1000", "10,000"])
    ax_a.set_xlabel(r"sample size $n$ (log scale)")
    ax_a.set_ylabel(r"SE of $\bar X$")
    ax_a.set_title(r"(a) Dependence puts a floor under the SE", fontsize=9.8)
    ax_a.legend(loc="upper center", ncol=2, fontsize=7.4, handlelength=1.3,
                borderaxespad=0.25, columnspacing=1.1)
    polish_axes(ax_a, grid_axis="y")

    n = 100
    rho_grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    R = 40_000
    sim = []
    for i, rho in enumerate(rho_grid):
        rng = np.random.default_rng(1630 + i)
        if rho == 1.0:
            means = rng.normal(0.0, 1.0, size=R)
        else:
            common = rng.normal(0.0, math.sqrt(rho), size=R)
            eps = rng.normal(0.0, math.sqrt(1.0 - rho), size=(R, n))
            means = common + eps.mean(axis=1)
        sim.append(float(means.var(ddof=1)))
    sim = np.array(sim)
    theory = rho_grid + (1.0 - rho_grid) / n
    err = np.max(np.abs(sim - theory))
    assert err < 0.006, err
    print("Dependence Monte Carlo check (n = 100, R = 40,000):")
    for rho, s, t in zip(rho_grid, sim, theory):
        print(f"  rho={rho:.2f}: simulated Var={s:.4f}, theory={t:.4f}")
    print(f"  max |sim - theory| = {err:.5f}")

    ax_b.bar(
        rho_grid,
        sim,
        width=0.17,
        color=LIGHT_BLUE,
        edgecolor=STEEL,
        linewidth=0.9,
        label="Monte Carlo",
        zorder=2,
    )
    ax_b.plot(
        rho_grid,
        theory,
        color=CORAL,
        marker="o",
        markersize=5.0,
        linewidth=1.4,
        label=r"theory $\rho+(1-\rho)/n$",
        zorder=4,
    )
    for rho, s in zip(rho_grid, sim):
        ax_b.text(
            rho,
            s + 0.035,
            f"{s:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=NAVY,
        )
    ax_b.set_xlim(-0.18, 1.18)
    ax_b.set_ylim(0, 1.16)
    ax_b.set_xticks(rho_grid, [f"{r:.2f}" for r in rho_grid])
    ax_b.set_xlabel(r"within-sample correlation $\rho$")
    ax_b.set_ylabel(r"$\operatorname{Var}(\bar X)$ in units of $\sigma^2$")
    ax_b.set_title(r"(b) Monte Carlo check at $n=100$", fontsize=9.8)
    ax_b.legend(loc="upper left", fontsize=7.6, handlelength=1.3, borderaxespad=0.3)
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson16-dependence.pdf")


# ---------------------------------------------------------------------------
# Figure 5: empirical coverage of 95% intervals
# ---------------------------------------------------------------------------
def coverage() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    ns = [3, 5, 10, 20, 30, 50, 100, 400]
    R = 50_000
    chunk = 5_000
    print("Coverage simulation (R = 50,000 per sample size):")
    print("   n     normal: z-known  z-plug-in  t     gamma: z-known  z-plug-in  t")
    results = {}
    for panel, kind in enumerate(("normal", "gamma")):
        z_known, z_plug, t_cov = [], [], []
        for j, n in enumerate(ns):
            rng = np.random.default_rng(1640 + 100 * panel + j)
            counted = np.zeros(3, dtype=np.int64)
            done = 0
            se_true = SIGMA / math.sqrt(n)
            while done < R:
                b = min(chunk, R - done)
                if kind == "normal":
                    x = rng.normal(MU, SIGMA, size=(b, n))
                else:
                    x = rng.gamma(G_SHAPE, G_SCALE, size=(b, n))
                xbar = x.mean(axis=1)
                s = x.std(axis=1, ddof=1)
                se_hat = s / math.sqrt(n)
                counted[0] += np.count_nonzero(np.abs(xbar - MU) <= Z_95 * se_true)
                counted[1] += np.count_nonzero(np.abs(xbar - MU) <= Z_95 * se_hat)
                counted[2] += np.count_nonzero(np.abs(xbar - MU) <= T_CRIT[n] * se_hat)
                done += b
            z_known.append(counted[0] / R)
            z_plug.append(counted[1] / R)
            t_cov.append(counted[2] / R)
        results[kind] = (np.array(z_known), np.array(z_plug), np.array(t_cov))
        print(
            f"  [{kind}] "
            + " ".join(
                f"n={n}: {zk:.3f}/{zp:.3f}/{tc:.3f}"
                for n, zk, zp, tc in zip(ns, z_known, z_plug, t_cov)
            )
        )
        ax = ax_a if panel == 0 else ax_b
        ax.axhline(0.95, color=GRAY, linestyle="--", linewidth=1.0, zorder=1,
                   label="nominal 0.95")
        ax.plot(ns, z_known, color=NAVY, marker="o", markersize=3.8, linewidth=1.5,
                label=r"$z$ with known $\sigma$")
        ax.plot(ns, t_cov, color=TEAL, marker="s", markersize=3.6, linewidth=1.5,
                label=r"$t$ with $\hat\sigma=s$")
        ax.plot(ns, z_plug, color=CORAL, marker="^", markersize=4.0, linewidth=1.5,
                label=r"$z$ with $\hat\sigma=s$")
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], fontsize=7.8)
        ax.set_xlim(2.6, 480)
        ax.set_ylim(0.775, 0.962)
        ax.set_xlabel(r"sample size $n$ (log scale)")
        ax.set_title(
            "(a) Normal losses: $t$ is exact" if panel == 0 else "(b) Skewed Gamma losses",
            fontsize=9.8,
        )
        polish_axes(ax, grid_axis="y")
    ax_a.set_ylabel("empirical coverage of 95% interval")
    ax_a.legend(loc="lower right", fontsize=7.4, handlelength=1.3, borderaxespad=0.3)
    ax_b.annotate(
        r"$t$ with $s$: 0.921 at $n=5$" + "\n" + r"still 0.945 at $n=100$",
        xy=(5, results["gamma"][2][1]),
        xytext=(8.5, 0.862),
        fontsize=7.6,
        color=TEAL,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.9, shrinkA=0, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.9),
    )

    nk, np_plug, nt = results["normal"]
    gk, gp, gt = results["gamma"]
    assert abs(nk[1] - 0.95) < 0.006 and abs(nt[1] - 0.95) < 0.006
    assert 0.875 < np_plug[1] < 0.883
    assert 0.915 < np_plug[2] < 0.923
    assert abs(gk[1] - 0.95) < 0.006
    assert 0.92 < gt[1] < 0.928
    assert 0.943 < gt[-2] < 0.949

    save_figure(fig, "lesson16-coverage.pdf")


# ---------------------------------------------------------------------------
# Temperature-sampling numerical check (original Lesson 16 implementation task)
# ---------------------------------------------------------------------------
def temperature_check() -> None:
    z = np.array([2.0, 1.0, 0.0])
    rng_seeds = {0.5: 1603, 1.0: 1601, 2.0: 1602}
    print("Temperature sampling check (200,000 draws per T):")
    rows = {}
    for temperature in (0.5, 1.0, 2.0):
        p, mean, second, var, entropy = temperature_pmf(z, temperature)
        rng = np.random.default_rng(rng_seeds[temperature])
        draws = rng.choice(3, size=200_000, p=p).astype(float)
        sim_mean = float(draws.mean())
        sim_var = float(draws.var(ddof=1))
        assert abs(sim_mean - mean) < 0.003, (temperature, sim_mean, mean)
        assert abs(sim_var - var) < 0.003, (temperature, sim_var, var)
        rows[temperature] = (p, mean, second, var, entropy, sim_mean, sim_var)
        print(
            f"  T={temperature:g}: p=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}), "
            f"E={mean:.4f}, E2={second:.4f}, Var={var:.4f}, H={entropy:.4f}, "
            f"sim mean={sim_mean:.4f}, sim var={sim_var:.4f}"
        )
    assert rows[2.0][3] > rows[1.0][3]
    assert rows[2.0][4] > rows[1.0][4]
    assert not math.isclose(rows[2.0][1], rows[1.0][1], rel_tol=1e-3)
    # Entropy limits quoted in the text.
    assert math.isclose(math.log(3.0), 1.0986122886681098, rel_tol=1e-12)


def main() -> None:
    check_analytic()
    conceptual()
    procedure()
    sampling_histograms()
    dependence()
    coverage()
    temperature_check()
    print("Lesson 16: all figure and simulation checks passed.")


if __name__ == "__main__":
    main()
