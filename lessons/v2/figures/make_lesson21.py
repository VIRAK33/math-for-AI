"""Deterministic numerical and conceptual figures for Lesson 21 (v2).

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson21.py

The script writes five vector PDFs beside itself:

* ``lesson21-concept.pdf``      bowls, saddles and caps: surfaces and contours;
* ``lesson21-worked.pdf``       the worked example and its principal parabolas;
* ``lesson21-orbits.pdf``       gradient descent on the original pair of quadratics;
* ``lesson21-convergence.pdf``  condition number versus gradient-descent iterations;
* ``lesson21-diagnostics.pdf``  stylised training-loss patterns and their reading.

Every number quoted in the lesson is printed to stdout as well, and key
statements are asserted, so rerunning the script is an independent check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_style import (  # noqa: E402
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_BLUE,
    LIGHT_RED,
    LINE_GRAY,
    NAVY,
    PURPLE,
    STEEL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

# Sequential and diverging maps built only from the shared v2 palette.
MIN_CMAP = LinearSegmentedColormap.from_list(
    "l21_min", ["#F4F8FD", LIGHT_BLUE, STEEL, NAVY]
)
MAX_CMAP = LinearSegmentedColormap.from_list(
    "l21_max", ["#FDF5F3", LIGHT_RED, CORAL, "#8E3D39"]
)
SADDLE_CMAP = LinearSegmentedColormap.from_list(
    "l21_saddle", [CORAL, LIGHT_RED, "#FFFFFF", LIGHT_BLUE, STEEL, NAVY]
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _grid(lim: float, n: int = 181):
    x = np.linspace(-lim, lim, n)
    return np.meshgrid(x, x)


def _style_3d(ax, lim: float, zlim: tuple[float, float], elev: float = 24, azim: float = -58) -> None:
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.0, 1.0, 0.56))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(*zlim)
    ticks = [-1.0, 0.0, 1.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(np.linspace(zlim[0], zlim[1], 3))
    ax.tick_params(labelsize=6.5, pad=-2, colors=GRAY)
    ax.set_xlabel("$w_1$", fontsize=8, labelpad=-7)
    ax.set_ylabel("$w_2$", fontsize=8, labelpad=-7)
    ax.set_zlabel("$f$", fontsize=8, labelpad=-8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor("#DDE3EA")
        axis.pane.set_alpha(1.0)
        axis._axinfo["grid"]["color"] = "#E6EBF1"
        axis._axinfo["grid"]["linewidth"] = 0.5


def _style_contour(ax, lim: float, ticks=(-1, 0, 1)) -> None:
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks(list(ticks))
    ax.set_yticks(list(ticks))
    ax.tick_params(labelsize=7, colors=GRAY)
    ax.set_xlabel("$w_1$", fontsize=8, labelpad=1)
    ax.set_ylabel("$w_2$", fontsize=8, labelpad=1)
    polish_axes(ax, grid_axis=None)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _eig_arrows(ax, eig_dirs, lim: float) -> None:
    """Draw double-headed arrows along eigenvectors with eigenvalue labels."""
    for u, label, label_xy in eig_dirs:
        u = np.asarray(u, dtype=float)
        u = u / np.linalg.norm(u)
        a = 0.92 * lim
        # White underlay keeps the arrows visible on dark contour regions.
        ax.add_patch(
            FancyArrowPatch(
                (-a * u[0], -a * u[1]),
                (a * u[0], a * u[1]),
                arrowstyle="<|-|>",
                mutation_scale=8,
                lw=3.2,
                color="white",
                alpha=0.85,
                zorder=7.6,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (-a * u[0], -a * u[1]),
                (a * u[0], a * u[1]),
                arrowstyle="<|-|>",
                mutation_scale=8,
                lw=1.0,
                color=NAVY,
                zorder=8,
            )
        )
        ax.text(
            label_xy[0],
            label_xy[1],
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            color=NAVY,
            zorder=9,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.82),
        )


# ---------------------------------------------------------------------------
# Figure 1: conceptual surfaces and contours
# ---------------------------------------------------------------------------
def figure_concept() -> Path:
    fig = plt.figure(figsize=(10.4, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.06, wspace=0.10)

    cases = [
        (
            "Minimum: all $\\lambda_i>0$",
            lambda x, y: x**2 + 2.0 * y**2,
            [((1, 0), "$\\lambda_1=2$", (0.72, -0.30)), ((0, 1), "$\\lambda_2=4$", (0.38, 0.88))],
            MIN_CMAP,
            None,
            (0.0, 6.75),
        ),
        (
            "Saddle: mixed signs",
            lambda x, y: x**2 - y**2,
            [((1, 0), "$\\lambda_1=2$", (0.72, -0.30)), ((0, 1), "$\\lambda_2=-2$", (0.38, 0.88))],
            SADDLE_CMAP,
            TwoSlopeNorm(vmin=-2.25, vcenter=0.0, vmax=2.25),
            (-2.25, 2.25),
        ),
        (
            "Maximum: all $\\lambda_i<0$",
            lambda x, y: -(x**2) - 2.0 * y**2,
            [((1, 0), "$\\lambda_1=-2$", (0.78, -0.30)), ((0, 1), "$\\lambda_2=-4$", (0.44, 0.88))],
            MAX_CMAP,
            None,
            (-6.75, 0.0),
        ),
    ]

    lim = 1.5
    Xs, Ys = _grid(lim, 141)
    Xc, Yc = _grid(lim, 301)
    for j, (title, f, eig, cmap, norm, zlim) in enumerate(cases):
        ax = fig.add_subplot(gs[0, j], projection="3d")
        Zs = f(Xs, Ys)
        if norm is not None:
            ax.plot_surface(
                Xs, Ys, Zs, cmap=cmap, norm=norm, linewidth=0, antialiased=True,
                rstride=2, cstride=2,
            )
        else:
            ax.plot_surface(
                Xs, Ys, Zs, cmap=cmap, vmin=zlim[0], vmax=zlim[1], linewidth=0,
                antialiased=True, rstride=2, cstride=2,
            )
        _style_3d(ax, lim, zlim)
        ax.set_title(title, fontsize=10.5, pad=0)

        axc = fig.add_subplot(gs[1, j])
        Zc = f(Xc, Yc)
        levels = np.linspace(zlim[0], zlim[1], 25)
        axc.contourf(Xc, Yc, Zc, levels=levels, cmap=cmap, norm=norm, extend="both")
        axc.contour(Xc, Yc, Zc, levels=9, colors="white", linewidths=0.45, alpha=0.85)
        if norm is not None:
            axc.contour(Xc, Yc, Zc, levels=[0], colors=[NAVY], linewidths=1.1, linestyles="--")
        _style_contour(axc, lim)
        _eig_arrows(axc, eig, lim)

    return save_figure(fig, "lesson21-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: worked example, surface and contours
# ---------------------------------------------------------------------------
def figure_worked() -> Path:
    fig = plt.figure(figsize=(10.2, 4.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.10)

    def f(x, y):
        return x**2 + 4.0 * x * y + y**2

    lim = 1.35
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    X, Y = _grid(lim, 151)
    Z = f(X, Y)
    norm3 = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    ax.plot_surface(
        X, Y, Z, cmap=SADDLE_CMAP, norm=norm3, linewidth=0, antialiased=True,
        rstride=2, cstride=2,
    )
    t = np.linspace(-0.68, 0.68, 121)
    up = np.array([1.0, 1.0]) / np.sqrt(2.0)
    un = np.array([1.0, -1.0]) / np.sqrt(2.0)
    ax.plot(t * up[0], t * up[1], 6.0 * t**2, color=NAVY, lw=2.4, zorder=10)
    ax.plot(t * un[0], t * un[1], -2.0 * t**2, color="#8E3D39", lw=2.4, zorder=10)
    _style_3d(ax, lim, (-2.6, 3.2), elev=26, azim=-56)
    ax.set_title("(a) Surface and principal parabolas", fontsize=10.5, pad=2)
    ax.text2D(
        0.02, 0.90, "up along $u_+$: $6t^2$", transform=ax.transAxes,
        color=NAVY, fontsize=8.5,
    )
    ax.text2D(
        0.02, 0.82, "down along $u_-$: $-2t^2$", transform=ax.transAxes,
        color="#8E3D39", fontsize=8.5,
    )

    axc = fig.add_subplot(gs[0, 1])
    Xc, Yc = _grid(lim, 301)
    Zc = f(Xc, Yc)
    norm2 = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=4.0)
    axc.contourf(
        Xc, Yc, Zc, levels=np.linspace(-4.0, 4.0, 25), cmap=SADDLE_CMAP,
        norm=norm2, extend="both",
    )
    axc.contour(
        Xc, Yc, Zc, levels=[-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], colors="white",
        linewidths=0.5, alpha=0.8,
    )
    axc.contour(Xc, Yc, Zc, levels=[0], colors=[NAVY], linewidths=1.3, linestyles="--")
    _style_contour(axc, lim)
    _eig_arrows(
        axc,
        [
            ((1, 1), "$\\lambda=6$", (0.58, 0.82)),
            ((1, -1), "$\\lambda=-2$", (0.84, -0.62)),
        ],
        lim,
    )
    axc.text(
        0.03, 0.96,
        "$\\det H=-12<0$\n$\\lambda_+=6,\\ \\lambda_-=-2$\nzero set: $w_2=(-2\\pm\\sqrt{3})\\,w_1$",
        transform=axc.transAxes, va="top", fontsize=8.1, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=LINE_GRAY, lw=0.5, alpha=0.9),
    )
    axc.set_title("(b) Contours, eigenvectors and asymptotes", fontsize=10.5)

    return save_figure(fig, "lesson21-worked.pdf")


# ---------------------------------------------------------------------------
# Figure 3: gradient descent on the original pair
# ---------------------------------------------------------------------------
def figure_orbits() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    lim = 1.9
    X, Y = _grid(lim, 301)

    # (a) f = w1^2 + 3 w2^2
    ax = axes[0]
    Zf = X**2 + 3.0 * Y**2
    ax.contourf(X, Y, Zf, levels=np.linspace(0.0, float(Zf.max()), 25), cmap=MIN_CMAP)
    ax.contour(X, Y, Zf, levels=10, colors="white", linewidths=0.5, alpha=0.85)
    _style_contour(ax, lim)
    pts = [np.array([0.9, 0.5])]
    for _ in range(10):
        pts.append(pts[-1] * np.array([0.8, 0.4]))
    pts = np.array(pts)
    ax.plot(
        pts[:, 0], pts[:, 1], color=AMBER, lw=1.8, marker="o", ms=3.8,
        markerfacecolor="white", markeredgecolor=AMBER, markeredgewidth=1.0, zorder=9,
    )
    ax.scatter(*pts[0], s=36, color=AMBER, zorder=10)
    ax.annotate(
        "$w_0$", xy=pts[0], xytext=(7, 6), textcoords="offset points",
        fontsize=8.5, color="#8A5A12",
    )
    ax.scatter([0], [0], marker="*", s=95, color=NAVY, zorder=11)
    ax.annotate(
        "minimum", xy=(0, 0), xytext=(12, -17), textcoords="offset points",
        fontsize=8.5, color=NAVY,
    )
    ax.set_title("(a) $f=w_1^2+3w_2^2$: factors $0.8,\\ 0.4$", fontsize=10.2)
    ax.text(
        0.03, 0.04, "both $|1-\\eta\\lambda_i|<1$\nconverges to the origin",
        transform=ax.transAxes, fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none", alpha=0.86),
    )

    # (b) g = w1^2 - w2^2
    ax = axes[1]
    Zg = X**2 - Y**2
    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    ax.contourf(
        X, Y, Zg, levels=np.linspace(-3.0, 3.0, 25), cmap=SADDLE_CMAP,
        norm=norm, extend="both",
    )
    ax.contour(X, Y, Zg, levels=[-2.0, -1.0, 1.0, 2.0], colors="white", linewidths=0.5, alpha=0.85)
    ax.contour(X, Y, Zg, levels=[0], colors=[NAVY], linewidths=1.1, linestyles="--")
    _style_contour(ax, lim)
    pts = [np.array([0.9, 0.5])]
    for _ in range(7):
        pts.append(pts[-1] * np.array([0.8, 1.2]))
    pts = np.array(pts)
    ax.plot(
        pts[:, 0], pts[:, 1], color=AMBER, lw=1.8, marker="o", ms=3.8,
        markerfacecolor="white", markeredgecolor=AMBER, markeredgewidth=1.0, zorder=9,
    )
    ax.scatter(*pts[0], s=36, color=AMBER, zorder=10)
    ax.annotate(
        "$w_0$", xy=pts[0], xytext=(7, 6), textcoords="offset points",
        fontsize=8.5, color="#8A5A12",
    )
    ax.annotate(
        "$k=7$", xy=pts[-1], xytext=(-8, -10), textcoords="offset points",
        fontsize=8.5, color="#8A5A12", ha="right", va="top",
    )
    ax.scatter([0], [0], marker="*", s=95, color=NAVY, zorder=11)
    ax.annotate(
        "saddle", xy=(0, 0), xytext=(10, -17), textcoords="offset points",
        fontsize=8.5, color=NAVY,
    )
    ax.set_title("(b) $g=w_1^2-w_2^2$: factors $0.8,\\ 1.2$", fontsize=10.2)
    ax.text(
        0.03, 0.04, "$1.2>1$: escapes along $w_2$\n(negative curvature)",
        transform=ax.transAxes, fontsize=8.3, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="none", alpha=0.86),
    )

    return save_figure(fig, "lesson21-orbits.pdf")


# ---------------------------------------------------------------------------
# Figure 4: condition number and convergence
# ---------------------------------------------------------------------------
def _counts(kappa: float, target: float) -> int:
    """Iterations for the worst-case error to fall below ``target``."""
    rho = (kappa - 1.0) / (kappa + 1.0)
    return int(np.ceil(np.log(target) / np.log(rho)))


def figure_convergence() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))

    ax = axes[0]
    k = np.arange(0, 401)
    for kap, color in [(3, NAVY), (10, STEEL), (100, AMBER), (1000, CORAL)]:
        rho = (kap - 1.0) / (kap + 1.0)
        ax.semilogy(k, rho**k, color=color, lw=1.8, label=f"$\\kappa={kap}$")
    ax.axhline(1e-3, color=GRAY, lw=0.9, ls="--")
    ax.text(396, 1.22e-3, "$10^{-3}$", ha="right", va="bottom", fontsize=8, color=GRAY)
    ax.set_xlim(0, 400)
    ax.set_ylim(1e-8, 1.2)
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel("relative error $\\rho^{*k}$")
    ax.legend(title="$\\kappa$", loc="lower left", handlelength=1.6, borderaxespad=0.4)
    polish_axes(ax)
    ax.set_title("(a) Worst-case error at the optimal step", fontsize=10.5)

    ax = axes[1]
    kappas = np.array([1.5, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000])
    ks = np.array([_counts(float(kap), 1e-3) for kap in kappas])
    ax.loglog(kappas, ks, "o-", color=NAVY, ms=4.2, lw=1.5, label="exact count")
    kk = np.logspace(np.log10(2.0), np.log10(3000.0), 200)
    ax.loglog(kk, kk / 2.0 * np.log(1e3), "--", color=AMBER, lw=1.5, label=r"$\frac{\kappa}{2}\ln 10^3$")
    for kap in (3, 100, 1000):
        val = _counts(kap, 1e-3)
        dx, dy = {3: (7, -12), 100: (4, -14), 1000: (-7, 8)}[kap]
        ax.annotate(
            f"{val}", xy=(kap, val), xytext=(dx, dy), textcoords="offset points",
            fontsize=8, color=NAVY,
        )
    ax.set_xlabel("condition number $\\kappa$")
    ax.set_ylabel("iterations to reach $10^{-3}$")
    ax.legend(loc="upper left")
    polish_axes(ax)
    ax.set_title("(b) Iterations grow linearly with $\\kappa$", fontsize=10.5)

    return save_figure(fig, "lesson21-convergence.pdf")


# ---------------------------------------------------------------------------
# Figure 5: stylised training curves
# ---------------------------------------------------------------------------
def figure_diagnostics() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 4.5), sharex=True)
    t = np.linspace(0.0, 300.0, 601)
    panels = [
        ("(a) Smooth descent", "keep the schedule", 0.15 + 1.8 * np.exp(-t / 55.0) + 0.012 * np.sin(t / 8.0) * np.exp(-t / 90.0), BLUE),
        ("(b) Plateau", "check LR, capacity, saddle", 0.25 + 1.4 * np.exp(-t / 16.0) + 0.018 * np.cos(t / 7.0), AMBER),
        ("(c) Oscillation", "reduce LR, warm up, clip", 0.60 + 0.30 * np.sin(0.55 * t) + 0.08 * np.sin(1.3 * t), CORAL),
        ("(d) Divergence", "reduce LR, normalise", 0.20 + 0.8 * np.exp(0.018 * t), PURPLE),
    ]
    for ax, (title, action, loss, color) in zip(axes.flat, panels):
        ax.plot(t, loss, color=color, lw=1.8)
        ax.set_title(title, loc="left", fontsize=10.3)
        ax.text(
            0.97, 0.93, action, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, color=color, zorder=12,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=1.0),
        )
        polish_axes(ax)
        ax.set_ylabel("loss")
    axes[1, 0].set_xlabel("training step")
    axes[1, 1].set_xlabel("training step")
    axes[0, 0].set_ylim(0.0, 2.1)
    axes[0, 1].set_ylim(0.0, 1.9)
    axes[1, 0].set_ylim(0.1, 1.1)
    axes[1, 1].set_ylim(0.0, 6.0)
    return save_figure(fig, "lesson21-diagnostics.pdf")


# ---------------------------------------------------------------------------
# Numerical checks printed for the lesson text
# ---------------------------------------------------------------------------
def _goe_probabilities(ns=(2, 3, 4), draws: int = 200_000, seed: int = 21):
    """Monte Carlo P(all eigenvalues positive) for the standard GOE."""
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        m = rng.standard_normal((draws, n, n))
        a = (m + np.swapaxes(m, 1, 2)) / np.sqrt(2.0)
        ev = np.linalg.eigvalsh(a)
        out[n] = float(np.mean(np.all(ev > 0.0, axis=1)))
    return out


def main() -> None:
    use_style()
    paths = [
        figure_concept(),
        figure_worked(),
        figure_orbits(),
        figure_convergence(),
        figure_diagnostics(),
    ]

    print("Lesson 21 v2 figures written:")
    for path in paths:
        print(f"  {path.name}")

    # Worked example
    H = np.array([[2.0, 4.0], [4.0, 2.0]])
    ev = np.linalg.eigvalsh(H)
    assert np.allclose(ev, [-2.0, 6.0])
    assert np.isclose(np.trace(H), 4.0)
    assert np.isclose(np.linalg.det(H), -12.0)
    print(f"Worked example eigenvalues: {ev[0]:.6f}, {ev[1]:.6f}")
    print(f"Worked example trace/determinant: {np.trace(H):.1f}, {np.linalg.det(H):.1f}")

    # Original pair and the lesson check
    ev_f = np.linalg.eigvalsh(np.diag([2.0, 6.0]))
    ev_g = np.linalg.eigvalsh(np.diag([2.0, -2.0]))
    ev_min = np.linalg.eigvalsh(np.diag([2.0, 0.5]))
    assert ev_f.min() > 0.0
    assert ev_g.min() < 0.0 < ev_g.max()
    assert ev_min.min() > 0.0
    print(f"Original pair eigenvalues: f {ev_f}, g {ev_g}")
    print(f"Check H_min eigenvalues: {ev_min}")

    # Condition-number counts
    for kap in (3, 10, 100, 1000):
        rho = (kap - 1.0) / (kap + 1.0)
        print(
            f"kappa={kap}: eta*={2.0 / (1.0 + kap):.9f}, rho={rho:.9f}, "
            f"k(1e-3)={_counts(kap, 1e-3)}, k(1e-6)={_counts(kap, 1e-6)}"
        )
    assert _counts(3, 1e-3) == 10
    assert _counts(100, 1e-3) == 346
    assert _counts(1000, 1e-6) == 6908

    # Naive largest stable step for the 1 and 100 pair
    eta_big = 2.0 / 100.0
    print(
        f"At eta=2/lambda_max for (1,100): factors "
        f"{1.0 - eta_big * 1.0:.6f}, {1.0 - eta_big * 100.0:.6f}"
    )

    # GOE sign probabilities
    exact_n2 = 0.5 - 1.0 / (2.0 * np.sqrt(2.0))
    print(f"GOE n=2 exact P(all positive) = {exact_n2:.6f}")
    probs = _goe_probabilities()
    for n, p in probs.items():
        print(f"GOE Monte Carlo n={n} (200000 draws, seed 21): P(all positive) = {p:.6f}")


if __name__ == "__main__":
    main()
