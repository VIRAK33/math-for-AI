"""Deterministic vector figures and numerical checks for Lesson 19 (v2).

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson19.py

The script writes five vector PDFs beside itself:

* ``lesson19-concept.pdf``       tangent-step geometry and an anisotropic valley;
* ``lesson19-procedure.pdf``     the worked update loop and its iterate ladder;
* ``lesson19-regimes.pdf``       loss trajectories and the per-step error factor;
* ``lesson19-conditioning.pdf``  two-dimensional orbits and condition-number cost;
* ``lesson19-stochastic.pdf``    the noise floor, batch size and finite-time plateau.

Every quoted numerical value is printed and key claims are asserted.  The only
randomness is a fixed-seed NumPy generator used to cross-check the analytic
stationary formulas; rerunning the script reproduces the PDFs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

BOWL_CMAP = LinearSegmentedColormap.from_list(
    "lesson19_bowl", ["#F5F8FD", LIGHT_BLUE, STEEL, NAVY]
)


def _save(fig, filename: str, scale: float = 1.25) -> Path:
    """Enlarge all figure text for print legibility, then save as a vector PDF."""
    for artist in fig.findobj(match=Text):
        size = artist.get_fontsize()
        if size > 0:
            artist.set_fontsize(size * scale)
    return save_figure(fig, filename)


# ---------------------------------------------------------------------------
# Analytic helpers and numerical audit
# ---------------------------------------------------------------------------
def error_1d(eta: float, k: int) -> float:
    """Signed error e_k = w_k - 3 for f(w)=(w-3)^2, w_0=0."""
    return -3.0 * (1.0 - 2.0 * eta) ** k


def kappa_iterations(kappa: float, epsilon: float = 1e-3) -> int:
    """Exact worst-case iteration count for the minimax step on [1, kappa]."""
    if kappa <= 1.0:
        return 1
    rho = (kappa - 1.0) / (kappa + 1.0)
    return int(math.ceil(math.log(epsilon) / math.log(rho)))


def stationary_noise_floor(
    eta: float, mu: float = 1.0, sigma2: float = 1.0, batch: int = 1
) -> tuple[float, float]:
    """Return (stationary variance of w, expected excess loss) for SGD on mu*w^2/2."""
    sigma2_b = sigma2 / batch
    v = eta * sigma2_b / (mu * (2.0 - eta * mu))
    return v, 0.5 * mu * v


def check_arithmetic() -> dict[str, float]:
    """Reproduce every headline number and assert the lesson's key claims."""
    # Worked example, eta=0.1: first values and the stopping counts.
    w_expected = np.array([0.0, 0.6, 1.08, 1.464, 1.7712, 2.01696,
                           2.213568, 2.3708544, 2.49668352,
                           2.597346816, 2.6778774528])
    w = 0.0
    for k, expected in enumerate(w_expected):
        assert abs(w - expected) < 1e-12, (k, w, expected)
        assert abs(error_1d(0.1, k) - (w - 3.0)) < 1e-12
        w -= 0.1 * 2.0 * (w - 3.0)
    assert abs(w_expected[10] - 2.6778774528) < 1e-12
    e9, e10 = abs(error_1d(0.1, 9)), abs(error_1d(0.1, 10))
    e20, e21 = abs(error_1d(0.1, 20)), abs(error_1d(0.1, 21))
    assert e9 > 0.4 and e10 < 0.4
    assert e20 > 0.03 and e21 < 0.03

    # Divergence at eta=1.1: alternating signs and no overflow at step 50.
    w11 = [0.0, 6.6, -1.32, 8.184, -3.2208, 10.46496, -5.957952]
    for k, expected in enumerate(w11):
        actual = 3.0 + error_1d(1.1, k)
        assert abs(actual - expected) < 1e-10, (k, actual, expected)
    w50 = 3.0 - 3.0 * 1.2**50
    w100 = 3.0 - 3.0 * 1.2**100
    assert abs(w50 - (-27298.3144500064)) < 1e-6
    assert abs(w100 - (-248453920.56604272)) < 1e-3
    assert np.isfinite(w50) and w50 < 1e5
    overflow_step = None
    for k_over in range(1, 5000):
        try:
            value = 3.0 - 3.0 * (-1.0) ** k_over * 1.2**k_over
        except OverflowError:
            value = float("inf")
        if not np.isfinite(value):
            overflow_step = k_over
            break
    assert overflow_step == 3888, overflow_step

    # Original S19 check, starting at w=2 for f(w)=w^2, g=2w.
    s19 = {}
    for eta, steps, relation, bound in [
        (0.1, 60, "lt", 1e-3),
        (1.0, 60, "gt", 1e-2),
        (1.1, 120, "gt", 1e4),
    ]:
        wv = 2.0
        for _ in range(steps):
            wv = wv - eta * (2.0 * wv)
            if abs(wv) > 1e12:
                wv = float("inf")
                break
        if relation == "lt":
            assert abs(wv) < bound
        else:
            assert abs(wv) > bound
        s19[eta] = abs(wv)

    # Two-direction bowl at eta=0.1 and 0.19, and the condition-number counts.
    assert np.allclose([1 - 0.1, 1 - 10 * 0.1], [0.9, 0.0])
    assert np.allclose([1 - 0.19, 1 - 10 * 0.19], [0.81, -0.9])
    eta_star = 2.0 / 11.0
    assert np.allclose([1 - eta_star, 1 - 10 * eta_star], [9 / 11, -9 / 11])
    assert kappa_iterations(10) == 35
    assert kappa_iterations(100) == 346
    assert kappa_iterations(1000) == 3454
    k_eta_01 = int(math.ceil(math.log(1e-3) / math.log(0.9)))
    assert k_eta_01 == 66

    # Stochastic stationary formulas and the former one-step heuristic.
    floors = {}
    for eta in (0.05, 0.1, 0.2, 0.5):
        v, ex = stationary_noise_floor(eta)
        v_direct = eta**2 / (1.0 - (1.0 - eta) ** 2)
        ex_direct = 0.5 * v_direct
        assert abs(v - v_direct) < 1e-13
        assert abs(ex - ex_direct) < 1e-13
        floors[eta] = ex
    assert abs(floors[0.05] - 0.0128205128205128) < 1e-12
    assert abs(floors[0.1] - 0.0263157894736842) < 1e-12
    assert abs(floors[0.2] - 0.0555555555555556) < 1e-12
    assert abs(floors[0.5] - 0.1666666666666667) < 1e-12
    assert abs(0.1**2 / 2.0 - 0.005) < 1e-15
    # mu=2, sigma^2=1 examples, and a batch of 32.
    checks = {
        "mu2_eta005": stationary_noise_floor(0.05, mu=2.0),
        "mu2_eta02": stationary_noise_floor(0.2, mu=2.0),
        "mu2_eta01_b32": stationary_noise_floor(0.1, mu=2.0, batch=32),
    }
    assert abs(checks["mu2_eta005"][1] - 0.0131578947368421) < 1e-12
    assert abs(checks["mu2_eta02"][1] - 0.0625) < 1e-12
    assert abs(checks["mu2_eta01_b32"][1] - 0.0008680555555556) < 1e-12
    batch_eta01 = {
        8: stationary_noise_floor(0.1, batch=8)[1],
        64: stationary_noise_floor(0.1, batch=64)[1],
    }
    assert abs(batch_eta01[8] - 0.0032894736842105) < 1e-12
    assert abs(batch_eta01[64] - 0.0004111842105263) < 1e-12

    print("AUDIT  eta=0.1, k=0..10:")
    for k in range(11):
        w = w_expected[k]
        e = w - 3.0
        print(
            f"  k={k:2d}  w={w:.10g}  e={e:.10g}  g={2*e:.10g}  "
            f"step={-0.1*2*e:.10g}  f={e*e:.10g}"
        )
    print(
        f"STOP   |e_9|={e9:.9f}>0.4; |e_10|={e10:.9f}<0.4; "
        f"|e_20|={e20:.9f}>0.03; |e_21|={e21:.9f}<0.03"
    )
    print(f"DIVERGE eta=1.1 first w: {w11}")
    print(
        f"DIVERGE w_50={w50:.6f}, w_100={w100:.6f} (finite); "
        f"first binary64 overflow at k={overflow_step}"
    )
    print(
        "S19    eta=0.1: %.9e; eta=1: %.6f; eta=1.1: %.6e"
        % (s19[0.1], s19[1.0], s19[1.1])
    )
    print(f"ETA*   two-direction step={eta_star:.12f}, rho*=9/11={9/11:.12f}")
    print(
        "KAPPA  iterations to 1e-3: kappa=10 -> 35, 100 -> 346, "
        "1000 -> 3454; eta=0.1 on kappa=10 -> 66"
    )
    print(
        f"NOISE  eta=.05: {floors[0.05]:.9f}; eta=.1: {floors[0.1]:.9f}; "
        f"eta=.2: {floors[0.2]:.9f}; eta=.5: {floors[0.5]:.9f}"
    )
    print(
        "NOISE  naive one-step eta^2/(2mu): .00125, .005, .02, .125; "
        "mu=2 eta=.05: %.9f; eta=.2: %.9f; B=32 eta=.1: %.9f"
        % (checks["mu2_eta005"][1], checks["mu2_eta02"][1], checks["mu2_eta01_b32"][1])
    )
    print(
        "NOISE  eta=.1, B=8: %.9f; B=64: %.9f"
        % (batch_eta01[8], batch_eta01[64])
    )
    return {"w50": w50, **{f"s19_{k}": v for k, v in s19.items()}}


# ---------------------------------------------------------------------------
# Figure 1: local step geometry and anisotropic valley
# ---------------------------------------------------------------------------
def _contour_axes(ax, lim: float, ticks: tuple[int, ...] = (-1, 0, 1)) -> None:
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks(list(ticks))
    ax.set_yticks(list(ticks))
    ax.tick_params(labelsize=7.5, colors=GRAY, length=2.5, pad=1.5)
    ax.set_xlabel("$w_1$", fontsize=9, labelpad=1)
    ax.set_ylabel("$w_2$", fontsize=9, labelpad=1)
    polish_axes(ax, grid_axis=None)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure_concept() -> Path:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.2, 3.35),
        gridspec_kw={"width_ratios": [1.0, 1.06], "wspace": 0.16},
    )

    # (a) One step on f(w)=(w-3)^2 from w_0=0 with eta=0.1.
    w = np.linspace(-0.45, 6.45, 500)
    ax_a.plot(w, (w - 3.0) ** 2, color=NAVY, lw=2.0, zorder=2)
    wt = np.linspace(-0.32, 1.08, 80)
    ax_a.plot(wt, 9.0 - 6.0 * wt, color=AMBER, lw=1.35, ls="--", zorder=1)
    ax_a.scatter([0.0, 0.6], [9.0, 5.76], s=[34, 36], color=[NAVY, CORAL], zorder=6)
    ax_a.annotate(
        "", xy=(0.6, 9.0), xytext=(0.0, 9.0),
        arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.35,
                        shrinkA=0, shrinkB=0, mutation_scale=9),
        zorder=5,
    )
    ax_a.text(0.66, 9.55, r"$\Delta w=-\eta g_0=+0.6$", ha="left",
              fontsize=8.0, color=CORAL)
    ax_a.annotate(
        "", xy=(0.55, 5.70), xytext=(0.04, 8.76),
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.25,
                        shrinkA=0, shrinkB=0, mutation_scale=8),
        zorder=4,
    )
    ax_a.text(1.02, 7.70, "tangent slope\n$g_0=-6$", ha="left", va="center",
              fontsize=8.0, color="#8A5A12")
    ax_a.annotate(
        r"$w_0=0$", xy=(0.0, 9.0), xytext=(0.06, 10.35),
        fontsize=8.3, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.6),
    )
    ax_a.annotate(
        r"$w_1=0.6$", xy=(0.6, 5.76), xytext=(1.22, 6.1),
        fontsize=8.3, color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
    )
    ax_a.plot([0.6, 0.6], [5.4, 5.76], color=GRAY, lw=0.8)
    ax_a.text(
        0.99, 0.965,
        r"$f(w_0)=9.00$" + "\n" + r"$f(w_1)=5.76$"
        + "\n" + r"tangent: $9-3.60=5.40$",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=7.5,
        color=NAVY, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=LINE_GRAY,
                  lw=0.5, alpha=0.93),
    )
    ax_a.set_xlim(-0.5, 6.5)
    ax_a.set_ylim(0.0, 12.8)
    ax_a.set_xlabel("parameter $w$")
    ax_a.set_ylabel("loss $f(w)=(w-3)^2$")
    ax_a.set_title("(a) A local step: direction and distance", fontsize=9.9)
    polish_axes(ax_a)

    # (b) Anisotropic bowl f = (w_1^2 + 10 w_2^2)/2.
    lim = 1.22
    x = np.linspace(-lim, lim, 301)
    X, Y = np.meshgrid(x, x)
    Z = 0.5 * (X**2 + 10.0 * Y**2)
    levels = np.linspace(0.0, 8.0, 24)
    ax_b.contourf(X, Y, Z, levels=levels, cmap=BOWL_CMAP, extend="max")
    ax_b.contour(X, Y, Z, levels=[0.25, 0.5, 1, 2, 3, 4, 5, 6, 7, 8],
                 colors="white", linewidths=0.55, alpha=0.9)
    # Error direction to the minimiser.
    ax_b.annotate(
        "", xy=(0.0, 0.0), xytext=(1.0, 1.0),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.0, ls="--",
                        shrinkA=3, shrinkB=2, mutation_scale=8),
        zorder=7,
    )
    # First step: eta=0.1 sends (1,1) to (0.9,0).
    ax_b.add_patch(FancyArrowPatch(
        (1.0, 1.0), (0.9, 0.0), arrowstyle="-|>", mutation_scale=9,
        lw=1.7, color=CORAL, zorder=9, shrinkA=2.5, shrinkB=2.5,
    ))
    ks = np.arange(1, 8)
    ax_b.plot(
        0.9**ks, np.zeros_like(ks), color=AMBER, lw=1.7, marker="o",
        ms=4.0, mfc="white", mec=AMBER, mew=1.0, zorder=8,
    )
    ax_b.scatter([1.0], [1.0], s=34, color=NAVY, zorder=11)
    ax_b.scatter([0.0], [0.0], marker="*", s=90, color=NAVY, zorder=11)
    ax_b.annotate(
        r"$w^*=0$", xy=(0.0, 0.0), xytext=(-0.96, -0.93),
        fontsize=8.0, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
        arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.6),
    )
    ax_b.text(
        0.02, 0.965,
        r"$\eta=0.1$, $w_0=(1,1)$" + "\n"
        + r"$\Delta w=(-0.10,-1.00)$" + "\n"
        + r"$w_2$ killed; $w_1\times0.9$",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.35,
        color=NAVY, linespacing=1.34,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=LINE_GRAY,
                  lw=0.5, alpha=0.93),
        zorder=20,
    )
    _contour_axes(ax_b, lim)
    ax_b.set_title("(b) A curved valley: $-\\nabla f$ is not along $w-w^*$",
                   fontsize=9.9)

    return _save(fig, "lesson19-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: procedure and iterate ladder for the worked example
# ---------------------------------------------------------------------------
def figure_procedure() -> Path:
    fig = plt.figure(figsize=(10.2, 4.25))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.38, 1.0], hspace=0.08)

    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(42, 98)
    ax.axis("off")
    ax.text(50, 95.0, r"One update at $\eta=0.1$: from $w_0=0$ to $w_1=0.6$",
            ha="center", va="center", fontsize=9.7, color=NAVY, fontweight="bold")

    boxes = [
        (0.5, LIGHT_BLUE, STEEL, "1 · State",
         [r"$w_k$", r"start $w_0=0$", r"target $w^*=3$"]),
        (20.9, SOFT_BLUE, STEEL, "2 · Signed error",
         [r"$e_k=w_k-3$", r"$e_0=-3$", "signed gap"]),
        (41.3, LIGHT_AMBER, AMBER, "3 · Gradient",
         [r"$g_k=2e_k$", r"$g_0=-6$", "uphill direction"]),
        (61.7, AMBER_FILL, AMBER, "4 · Descent step",
         [r"$\Delta w_k=-\eta g_k$", r"$=-0.2\,e_k$", r"$\Delta w_0=+0.6$"]),
        (82.1, LIGHT_GREEN, TEAL, "5 · Update",
         [r"$w_{k+1}=w_k+\Delta w_k$", r"$w_1=0.6$", r"$e_{k+1}=0.8\,e_k$"]),
    ]
    x0w, y0, w, h = 0.5, 47.0, 17.2, 40.0
    for x0, fc, ec, heading, lines in boxes:
        ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=1.4",
            linewidth=1.15, edgecolor=ec, facecolor=fc, zorder=2,
        ))
        ax.text(x0 + w / 2, y0 + h - 6.0, heading, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=NAVY, zorder=3)
        for j, line in enumerate(lines):
            ax.text(x0 + w / 2, y0 + h - 15.0 - 7.2 * j, line,
                    ha="center", va="center", fontsize=7.3 if j == 0 else 7.1,
                    color=NAVY, zorder=3,
                    fontweight=("bold" if j == 0 else "normal"))

    arrows = [
        ("subtract 3", 17.7, 20.9),
        ("differentiate", 38.1, 41.3),
        ("multiply by $-\\eta$", 58.5, 61.7),
        ("add", 78.9, 82.1),
    ]
    for label, xa, xb in arrows:
        ax.add_patch(FancyArrowPatch(
            (xa + 0.10, y0 + h / 2), (xb - 0.10, y0 + h / 2),
            arrowstyle="-|>", mutation_scale=9.5, lw=1.3, color=GRAY, zorder=1,
        ))
        ax.text((xa + xb) / 2, y0 + h + 2.7, label, ha="center", va="bottom",
                fontsize=6.7, color=GRAY, style="italic")

    # (b) Iterate ladder.
    ax_b = fig.add_subplot(gs[1])
    ks = np.arange(0, 11)
    wk = 3.0 - 3.0 * 0.8**ks
    ax_b.fill_between(ks, wk, 3.0, color=LIGHT_BLUE, alpha=0.38, zorder=1)
    ax_b.axhline(3.0, color=CORAL, lw=1.0, ls="--", zorder=2)
    ax_b.plot(ks, wk, color=NAVY, lw=1.7, marker="o", ms=4.1,
              mfc="white", mec=NAVY, mew=1.0, zorder=4)
    ax_b.annotate(
        "", xy=(0.0, 3.0), xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="<->", color=GRAY, lw=0.8, mutation_scale=6),
        zorder=3,
    )
    ax_b.text(0.20, 1.42, r"gap $=3$", fontsize=7.6, color=GRAY, ha="left")
    ax_b.text(9.45, 3.105, r"$w^*=3$", fontsize=8.0, color=CORAL, ha="right")
    ax_b.annotate(
        r"$w_1=0.600$", xy=(1, wk[1]), xytext=(1.05, 0.26),
        fontsize=7.6, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.55),
    )
    ax_b.annotate(
        r"$w_{10}=2.678$", xy=(10, wk[10]), xytext=(8.35, 2.10),
        fontsize=7.6, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.55),
    )
    ax_b.text(
        4.70, 0.42,
        r"each step: gap $\times0.8$; $w_{k+1}=3+0.8(w_k-3)$",
        fontsize=8.1, color=NAVY, ha="left",
    )
    ax_b.set_xlim(-0.45, 10.65)
    ax_b.set_ylim(-0.12, 3.48)
    ax_b.set_xticks(ks)
    ax_b.set_xlabel("iteration $k$")
    ax_b.set_ylabel("iterate $w_k$")
    ax_b.set_title("(b) Iterates approach $w^*=3$ geometrically: $w_k=3-3(0.8)^k$",
                   fontsize=9.3, loc="left", pad=5)
    polish_axes(ax_b)

    return _save(fig, "lesson19-procedure.pdf")


# ---------------------------------------------------------------------------
# Figure 3: loss trajectories and the per-step error factor
# ---------------------------------------------------------------------------
def figure_regimes() -> Path:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.2, 3.55),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.22},
    )

    k = np.arange(0, 29)
    cases = [
        (0.05, STEEL, "-", 1.7),
        (0.10, NAVY, "-", 1.9),
        (0.90, AMBER, "--", 1.35),
        (0.30, TEAL, "-", 1.6),
        (1.00, GRAY, "-", 1.6),
        (1.10, CORAL, "-", 1.7),
    ]
    for eta, color, ls, lw in cases:
        r = 1.0 - 2.0 * eta
        loss = 9.0 * r ** (2.0 * k)
        ax_a.semilogy(k, loss, color=color, ls=ls, lw=lw, zorder=4)
    ax_a.axvline(9, color=LINE_GRAY, lw=0.65, ls=":", zorder=1)
    ax_a.axvline(21, color=LINE_GRAY, lw=0.65, ls=":", zorder=1)
    ax_a.set_xlim(0, 36)
    ax_a.set_ylim(1e-5, 1e6)
    ax_a.set_xlabel("iteration $k$")
    ax_a.set_ylabel("loss $f(w_k)$ (log scale)")
    ax_a.set_title("(a) Loss trajectories from $w_0=0$", fontsize=9.8)
    polish_axes(ax_a, grid_axis="y")
    ax_a.text(29.8, 0.024, r"$\eta=0.05$", fontsize=7.6, color=STEEL, va="center")
    ax_a.text(29.8, 8.0, r"$\eta=1.0$: constant $9$", fontsize=7.6, color=GRAY, va="center")
    ax_a.text(25.2, 80000, r"$\eta=1.1$", fontsize=7.6, color=CORAL, va="center")
    ax_a.text(29.8, 4.0e-5, r"$\eta=0.1$ (solid)" + "\n" + r"$\eta=0.9$ (dashed)",
              fontsize=7.3, color=NAVY, va="center", linespacing=1.25)
    ax_a.annotate(
        r"$\eta=0.3$", xy=(5.0, 9.0 * 0.16**5), xytext=(2.2, 2.0e-3),
        fontsize=7.6, color=TEAL, ha="left",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.55),
    )
    ax_a.text(14.0, 1.32e-5, r"$\eta=0.5$: $f(w_1)=0$",
              fontsize=7.4, color=NAVY, ha="left", va="bottom")

    # Per-step error multiplier r=1-eta L for L=2.
    eta = np.linspace(0.0, 1.38, 500)
    r = 1.0 - 2.0 * eta
    ax_b.axvspan(0.0, 1.0, color=LIGHT_GREEN, alpha=0.42, lw=0, zorder=0)
    ax_b.axvspan(1.0, 1.38, color=LIGHT_RED, alpha=0.42, lw=0, zorder=0)
    ax_b.axhline(1.0, color=GRAY, lw=0.8, ls=":", zorder=1)
    ax_b.axhline(-1.0, color=GRAY, lw=0.8, ls=":", zorder=1)
    ax_b.axhline(0.0, color=GRAY, lw=0.8, zorder=1)
    ax_b.axvline(1.0, color=CORAL, lw=0.9, ls="--", zorder=1)
    ax_b.plot(eta, r, color=NAVY, lw=1.9, zorder=4)
    pts = [(0.1, 0.8, CORAL), (0.5, 0.0, AMBER), (0.9, -0.8, STEEL),
           (1.0, -1.0, CORAL), (1.1, -1.2, CORAL)]
    for ex, ey, col in pts:
        ax_b.scatter([ex], [ey], s=28, color=col, zorder=6, edgecolor="white", linewidth=0.6)
    ax_b.text(0.23, 0.34, "stable:\n$|r|<1$", fontsize=7.6, color=GREEN,
              ha="center", va="center", linespacing=1.2,
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.72))
    ax_b.annotate(
        r"$\eta=0.5$: $r=0$" + "\n" + "one-step exact", xy=(0.5, 0.0),
        xytext=(0.56, 0.30), fontsize=7.2, color="#8A5A12",
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.55),
    )
    ax_b.annotate(
        r"$\eta=1$: $r=-1$" + "\n" + "boundary: no decay", xy=(1.0, -1.0),
        xytext=(0.33, -1.38), fontsize=7.2, color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.55),
    )
    ax_b.annotate(
        r"$\eta=1.1$: $|r|=1.2$" + "\n" + "grows", xy=(1.1, -1.2),
        xytext=(1.105, -0.88), fontsize=7.2, color=CORAL, ha="left",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.55),
    )
    ax_b.set_xlim(0.0, 1.38)
    ax_b.set_ylim(-1.55, 1.22)
    ax_b.set_xlabel(r"learning rate $\eta$")
    ax_b.set_ylabel(r"error factor $r=1-\eta L$")
    ax_b.set_title(r"(b) Per-step factor for $L=2$", fontsize=9.8)
    polish_axes(ax_b)

    return _save(fig, "lesson19-regimes.pdf")


# ---------------------------------------------------------------------------
# Figure 4: two-dimensional orbits, worst-case factor and condition number
# ---------------------------------------------------------------------------
def figure_conditioning() -> Path:
    fig, axes = plt.subplots(
        1, 3, figsize=(10.5, 3.55),
        gridspec_kw={"width_ratios": [1.05, 1.02, 1.10], "wspace": 0.34},
    )
    ax_a, ax_b, ax_c = axes

    # (a) Orbits on f = (w_1^2 + 10 w_2^2)/2.
    lim = 1.18
    x = np.linspace(-lim, lim, 301)
    X, Y = np.meshgrid(x, x)
    Z = 0.5 * (X**2 + 10.0 * Y**2)
    ax_a.contourf(X, Y, Z, levels=np.linspace(0.0, 8.0, 22),
                  cmap=BOWL_CMAP, extend="max")
    ax_a.contour(X, Y, Z, levels=[0.5, 1, 2, 3, 4, 5, 6, 7],
                 colors="white", linewidths=0.55, alpha=0.9)

    ks = np.arange(0, 9)
    pts1 = np.column_stack((0.9**ks, np.zeros_like(ks)))
    pts1[0] = [1.0, 1.0]
    ax_a.plot(pts1[:, 0], pts1[:, 1], color=AMBER, lw=1.5, marker="o",
              ms=3.2, mfc="white", mec=AMBER, mew=0.8, zorder=7)
    eta_star = 2.0 / 11.0
    pts_star = np.column_stack(
        ((1.0 - eta_star) ** ks, (1.0 - 10.0 * eta_star) ** ks)
    )
    ax_a.plot(pts_star[:, 0], pts_star[:, 1], color=STEEL, lw=1.5,
              marker="s", ms=3.1, mfc="white", mec=STEEL, mew=0.8, zorder=8)
    pts_19 = np.column_stack(((0.81) ** ks, (-0.9) ** ks))
    ax_a.plot(pts_19[:, 0], pts_19[:, 1], color=CORAL, lw=1.5, ls="--",
              marker="o", ms=3.1, mfc="white", mec=CORAL, mew=0.8, zorder=7)
    ax_a.scatter([1.0], [1.0], s=30, color=NAVY, zorder=10)
    ax_a.scatter([0.0], [0.0], marker="*", s=75, color=NAVY, zorder=11)
    ax_a.text(
        0.025, 0.035,
        r"start $(1,1)$" + "\n"
        + r"$\eta=0.10$: $\rho=0.90$" + "\n"
        + r"$\eta=0.19$: $0.81,-0.90$" + "\n"
        + r"$\eta^*=2/11$: $\pm0.818$",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=6.55,
        color=NAVY, linespacing=1.3,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=LINE_GRAY,
                  lw=0.5, alpha=0.92),
        zorder=20,
    )
    _contour_axes(ax_a, lim)
    ax_a.set_title(r"(a) Orbits on $f=\frac{1}{2}(w_1^2+10w_2^2)$", fontsize=9.4)

    # (b) Worst-case contraction rho(eta).
    et = np.linspace(0.0, 0.25, 500)
    rho = np.maximum(np.abs(1.0 - et), np.abs(1.0 - 10.0 * et))
    ax_b.axvspan(0.0, 0.20, color=LIGHT_GREEN, alpha=0.38, lw=0, zorder=0)
    ax_b.axvspan(0.20, 0.25, color=LIGHT_RED, alpha=0.38, lw=0, zorder=0)
    ax_b.axhline(1.0, color=GRAY, lw=0.8, ls=":", zorder=1)
    ax_b.axvline(0.20, color=CORAL, lw=0.9, ls="--", zorder=1)
    ax_b.plot(et, rho, color=NAVY, lw=1.9, zorder=4)
    for ex, ey, col in [(0.10, 0.90, AMBER), (0.19, 0.90, CORAL),
                        (2 / 11, 9 / 11, STEEL), (0.20, 1.0, CORAL)]:
        ax_b.scatter([ex], [ey], s=26, color=col, zorder=6,
                     edgecolor="white", linewidth=0.6)
    ax_b.axhline(0.90, color=LINE_GRAY, lw=0.70, ls=":", zorder=1)
    ax_b.annotate(
        r"$0.10$", xy=(0.10, 0.90), xytext=(0.042, 0.948),
        fontsize=6.9, color="#8A5A12",
        arrowprops=dict(arrowstyle="-", color=AMBER, lw=0.50),
    )
    ax_b.annotate(
        r"$0.19$", xy=(0.19, 0.90), xytext=(0.207, 0.855),
        fontsize=6.9, color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.50),
    )
    ax_b.annotate(
        r"$2/11$", xy=(2 / 11, 9 / 11), xytext=(0.095, 0.792),
        fontsize=6.9, color=STEEL,
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.50),
    )
    ax_b.text(0.207, 1.36, r"$\eta=0.20$" + "\n" + "boundary",
              fontsize=6.8, color=CORAL, ha="left", va="center", linespacing=1.2)
    ax_b.text(0.012, 1.19, "stable: $0<\\eta<0.2$", fontsize=7.1, color=GREEN)
    ax_b.text(0.008, 0.885, r"$\rho=0.90$", fontsize=6.7, color=GRAY)
    ax_b.set_xlim(0.0, 0.25)
    ax_b.set_ylim(0.77, 1.52)
    ax_b.set_xlabel(r"learning rate $\eta$")
    ax_b.set_ylabel(r"worst-case factor $\rho(\eta)$")
    ax_b.set_title(r"(b) Minimax step balances both extremes", fontsize=9.4)
    polish_axes(ax_b)

    # (c) Exact worst-case iterations to relative error 1e-3 versus kappa.
    kappas = np.unique(np.concatenate((
        np.linspace(1.08, 12.0, 120),
        np.logspace(np.log10(12.0), np.log10(1200.0), 140),
    )))
    counts = np.array([kappa_iterations(float(kap), 1e-3) for kap in kappas])
    ax_c.loglog(kappas, counts, color=NAVY, lw=1.8, zorder=4)
    kk = np.logspace(np.log10(1.08), np.log10(1200.0), 100)
    ax_c.loglog(kk, 0.5 * kk * math.log(1e3), color=AMBER, lw=1.35,
                ls="--", zorder=3)
    marks = [(3, 10), (10, 35), (100, 346), (1000, 3454)]
    for kx, ky in marks:
        ax_c.scatter([kx], [ky], s=27, color=CORAL, zorder=6,
                     edgecolor="white", linewidth=0.6)
        ax_c.annotate(
            str(ky), xy=(kx, ky), xytext=(-4, 7) if kx != 1000 else (-16, 7),
            textcoords="offset points", fontsize=7.0, color=CORAL,
        )
    ax_c.set_xlim(1.05, 1400)
    ax_c.set_ylim(2.0, 5500)
    ax_c.set_xticks([1, 3, 10, 30, 100, 1000])
    ax_c.set_xticklabels(["1", "3", "10", "30", "100", "1000"])
    ax_c.set_yticks([3, 10, 30, 100, 300, 1000, 3000])
    ax_c.set_yticklabels(["3", "10", "30", "100", "300", "1000", "3000"])
    ax_c.set_xlabel(r"condition number $\kappa=L/\mu$")
    ax_c.set_ylabel(r"iterations to worst-case $10^{-3}$")
    ax_c.set_title(r"(c) Exact count grows linearly in $\kappa$", fontsize=9.4)
    ax_c.text(1.45, 2100, "exact\n" + r"$\lceil\ln(10^{-3})/\ln\rho^*\rceil$",
              fontsize=7.0, color=NAVY, linespacing=1.2)
    ax_c.text(120, 80, r"$\frac{\kappa}{2}\ln 10^3$", fontsize=7.4, color="#8A5A12")
    polish_axes(ax_c, grid_axis="both")

    return _save(fig, "lesson19-conditioning.pdf")


# ---------------------------------------------------------------------------
# Figure 5: stationary noise floor, batch size and finite-time plateau
# ---------------------------------------------------------------------------
def _simulate_stationary(
    rng: np.random.Generator,
    eta: float,
    batch: int,
    *,
    mu: float = 1.0,
    sigma2: float = 1.0,
    n_paths: int = 16_000,
    burn: int = 500,
    collect: int = 300,
) -> float:
    """Monte Carlo estimate of E[f(w_inf)] for mu*w^2/2 under batch-mean SGD."""
    a = 1.0 - eta * mu
    sd = math.sqrt(sigma2 / batch)
    w = np.zeros(n_paths, dtype=float)
    for _ in range(burn):
        w = a * w - eta * sd * rng.standard_normal(n_paths)
    acc = np.zeros(n_paths, dtype=float)
    for _ in range(collect):
        w = a * w - eta * sd * rng.standard_normal(n_paths)
        acc += w * w
    return 0.5 * mu * float(acc.mean() / collect)


def _simulate_expected_path(
    rng: np.random.Generator,
    eta: float,
    batch: int,
    steps: int,
    *,
    mu: float = 1.0,
    sigma2: float = 1.0,
    n_paths: int = 20_000,
) -> np.ndarray:
    """Ensemble mean of f(w_k) from w_0=0 for k=0,...,steps."""
    a = 1.0 - eta * mu
    sd = math.sqrt(sigma2 / batch)
    w = np.zeros(n_paths, dtype=float)
    means = [0.5 * mu * float(np.mean(w * w))]
    for _ in range(steps):
        w = a * w - eta * sd * rng.standard_normal(n_paths)
        means.append(0.5 * mu * float(np.mean(w * w)))
    return np.asarray(means)


def figure_stochastic() -> Path:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.2, 3.55),
        gridspec_kw={"width_ratios": [1.10, 1.0], "wspace": 0.24},
    )
    eta = np.linspace(0.03, 1.85, 500)
    batches = [(1, NAVY), (8, STEEL), (64, AMBER)]
    for B, color in batches:
        floor = eta / (2.0 * B * (2.0 - eta))
        ax_a.semilogy(eta, floor, color=color, lw=1.8,
                      label=f"$B={B}$ (exact)", zorder=4)
    ax_a.semilogy(eta, eta / 4.0, color=GRAY, lw=1.15, ls="--", zorder=2,
                  label=r"small-$\eta$ ($B=1$): $\eta\sigma^2/4$")
    ax_a.semilogy(eta, eta**2 / 2.0, color=CORAL, lw=1.15, ls=":", zorder=2,
                  label=r"one-step ($B=1$): $\eta^2\sigma^2/(2\mu)$")
    # Seeded Monte Carlo markers.
    rng = np.random.default_rng(190019)
    marker_etas = (0.05, 0.20, 0.50, 1.00)
    sim_checks = []
    for B, color in batches:
        sims = []
        for et in marker_etas:
            sim = _simulate_stationary(rng, et, B)
            exact = et / (2.0 * B * (2.0 - et))
            rel = abs(sim - exact) / exact
            sim_checks.append((B, et, sim, exact, rel))
            sims.append(sim)
            ax_a.scatter([et], [sim], s=22, facecolor="white", edgecolor=color,
                         linewidth=0.9, zorder=7)
        # (markers for each batch are already colour-coded above)
    worst_rel = max(row[-1] for row in sim_checks)
    assert worst_rel < 0.08, worst_rel

    ax_a.set_xlim(0.0, 1.9)
    ax_a.set_ylim(8e-5, 20.0)
    ax_a.set_xlabel(r"learning rate $\eta$")
    ax_a.set_ylabel(r"stationary $\mathbb{E}[f(w_\infty)-f^*]$")
    ax_a.set_title(r"(a) Noise floor for $\mu=\sigma^2=1$", fontsize=9.8)
    polish_axes(ax_a, grid_axis="y")
    ax_a.legend(loc="upper left", fontsize=6.6, ncol=2, frameon=True,
                facecolor="white", edgecolor="none", framealpha=0.88,
                handlelength=1.7, columnspacing=0.9, labelspacing=0.28,
                borderaxespad=0.25)

    # (b) Finite-time ensemble mean for eta=0.2, B=1 and B=8.
    eta_b = 0.2
    steps = 80
    ks = np.arange(steps + 1)
    a = 1.0 - eta_b
    rng_b = np.random.default_rng(190020)
    path_checks = []
    for B, color in [(1, NAVY), (8, STEEL)]:
        _, limit = stationary_noise_floor(eta_b, batch=B)
        analytic = limit * (1.0 - a ** (2.0 * ks))
        sim = _simulate_expected_path(rng_b, eta_b, B, steps)
        rel_end = abs(sim[-1] - analytic[-1]) / analytic[-1]
        assert rel_end < 0.05, (B, rel_end)
        path_checks.append((B, float(sim[-1]), float(analytic[-1]), rel_end))
        ax_b.plot(ks, analytic, color=color, lw=1.7, zorder=3)
        idx = np.array([0, 3, 6, 10, 16, 24, 40, 60, 80])
        ax_b.scatter(ks[idx], sim[idx], s=17, facecolor="white",
                     edgecolor=color, linewidth=0.85, zorder=6)
        if B == 1:
            ax_b.text(82.5, 0.0558, r"$B=1$", fontsize=7.7, color=color, va="center")
        else:
            ax_b.text(82.5, 0.0081, r"$B=8$", fontsize=7.7, color=STEEL, va="center")
    ax_b.axhline(0.02, color=CORAL, lw=1.1, ls=":", zorder=2)
    ax_b.text(43, 0.0225,
              r"one-step heuristic: $\eta^2\sigma^2/(2\mu)=0.020$",
              fontsize=7.0, color=CORAL, va="bottom")
    ax_b.set_xlim(0, 98)
    ax_b.set_ylim(0.0, 0.066)
    ax_b.set_xlabel("iteration $k$")
    ax_b.set_ylabel(r"ensemble mean $\mathbb{E}[f(w_k)]$")
    ax_b.set_title(r"(b) Approach to the plateau ($\eta=0.2$)", fontsize=9.8)
    polish_axes(ax_b, grid_axis="y")

    print(
        "STOCH  stationary simulation (hollow markers) vs exact: "
        f"max relative error {worst_rel * 100:.2f}% over {len(sim_checks)} checks"
    )
    for B, sim, exact, rel in path_checks:
        print(
            f"PATH   eta=0.2 B={B}: simulated mean at k=80 {sim:.6f}, "
            f"analytic {exact:.6f} (relative error {rel * 100:.2f}%)"
        )
    return _save(fig, "lesson19-stochastic.pdf")


def main() -> None:
    use_style()
    check_arithmetic()
    outputs = [
        figure_concept(),
        figure_procedure(),
        figure_regimes(),
        figure_conditioning(),
        figure_stochastic(),
    ]
    for path in outputs:
        print(f"SAVED  {path.name}  ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
