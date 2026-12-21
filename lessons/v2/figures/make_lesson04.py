"""Deterministic numerical and conceptual figures for Lesson 04 (v2).

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson04.py

The script writes four vector PDFs beside itself:

* ``lesson04-geometry.pdf``  unit circle, image ellipse and eigen-directions;
* ``lesson04-cases.pdf``     defective shear, complex rotation, non-normal growth;
* ``lesson04-power.pdf``     power iteration: directions and error decay;
* ``lesson04-training.pdf``  covariance/PCA and spectral radius versus norm.

Every number quoted in the lesson is printed to stdout and key identities are
asserted, so rerunning the script is an independent check.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_style import (  # noqa: E402
    AMBER,
    CORAL,
    GRAY,
    LIGHT_BLUE,
    LINE_GRAY,
    NAVY,
    STEEL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

A = np.array([[2.0, 1.0], [1.0, 2.0]])
S_SHEAR = np.array([[1.0, 1.0], [0.0, 1.0]])
THETA = np.pi / 3.0
R60 = np.array(
    [[np.cos(THETA), -np.sin(THETA)], [np.sin(THETA), np.cos(THETA)]]
)
N_NONNORMAL = np.array([[0.9, 5.0], [0.0, 0.9]])
SIGMA = np.array([[2.0, 0.8], [0.8, 0.5]])


def _arrow(ax, start, end, color, lw=1.6, ms=10, zorder=6, alpha=1.0, ls="-") -> None:
    """An arrow from ``start`` to ``end`` in data coordinates."""
    ax.add_patch(
        FancyArrowPatch(
            tuple(float(v) for v in start),
            tuple(float(v) for v in end),
            arrowstyle="-|>",
            mutation_scale=ms,
            lw=lw,
            color=color,
            linestyle=ls,
            alpha=alpha,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=zorder,
        )
    )


def _arc(ax, radius: float, color: str, lw: float = 1.1, ls: str = "--", zorder: int = 1) -> None:
    th = np.linspace(0.0, 2.0 * np.pi, 500)
    ax.plot(
        radius * np.cos(th), radius * np.sin(th),
        color=color, lw=lw, ls=ls, zorder=zorder,
    )


# ---------------------------------------------------------------------------
# Figure 1: conceptual geometry of A = [[2, 1], [1, 2]]
# ---------------------------------------------------------------------------
def figure_geometry() -> Path:
    up = np.array([1.0, 1.0]) / np.sqrt(2.0)
    um = np.array([1.0, -1.0]) / np.sqrt(2.0)

    fig = plt.figure(figsize=(10.4, 4.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.0], wspace=0.14)

    # (a) original coordinates
    ax = fig.add_subplot(gs[0, 0])
    _arc(ax, 1.0, GRAY, lw=1.1, ls="--", zorder=2)
    th = np.linspace(0.0, 2.0 * np.pi, 500)
    circle = np.vstack([np.cos(th), np.sin(th)])
    ellipse = A @ circle
    ax.fill(ellipse[0], ellipse[1], color=LIGHT_BLUE, alpha=0.50, zorder=1)
    ax.plot(ellipse[0], ellipse[1], color=STEEL, lw=1.8, zorder=3)

    # the two invariant lines
    for u, col in ((up, NAVY), (um, AMBER)):
        ext = 2.95 * u
        ax.plot(
            [-ext[0], ext[0]], [-ext[1], ext[1]],
            color=col, lw=0.85, ls=":", zorder=2, alpha=0.9,
        )

    # eigenvector arrows: A u_+ = 3 u_+ and A u_- = 1 u_-
    _arrow(ax, (0, 0), 3.0 * up, NAVY, lw=2.0, ms=12, zorder=7)
    _arrow(ax, (0, 0), um, AMBER, lw=2.0, ms=12, zorder=7)
    ax.plot([1.0 * up[0]], [1.0 * up[1]], marker="o", ms=4.5, color=NAVY, zorder=8)
    ax.plot([0.0], [0.0], marker="o", ms=3.0, color=NAVY, zorder=9)

    # generic unit vector v at 60 degrees and its image Av
    v = np.array([0.5, np.sqrt(3.0) / 2.0])
    Av = A @ v
    ray = 2.75 * v
    ax.plot(
        [0.0, ray[0]], [0.0, ray[1]],
        color=GRAY, lw=0.85, ls=":", zorder=2, alpha=0.9,
    )
    _arrow(ax, (0, 0), v, GRAY, lw=1.5, ms=10, zorder=6)
    _arrow(ax, (0, 0), Av, CORAL, lw=1.8, ms=11, zorder=6)

    ax.text(0.32, 0.95, "$v$", color=GRAY, fontsize=11, ha="right", va="center")
    ax.text(
        1.88, 2.37, "$Av$", color=CORAL, fontsize=11, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
    )
    ax.text(
        1.25, 2.62, "$u_+$: $\\lambda=3$", color=NAVY, fontsize=9.5,
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
    )
    ax.text(
        1.02, -1.62, "$u_-$: $\\lambda=1$", color="#8A5A12", fontsize=9.5,
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
    )
    ax.text(
        0.02, 0.03, "unit circle (dashed)\nimage ellipse $A(\\mathbb{S}^1)$",
        transform=ax.transAxes, fontsize=8.2, color=GRAY, va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
    )
    ax.set_xlim(-2.95, 2.95)
    ax.set_ylim(-2.95, 2.95)
    ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=1)
    ax.grid(True, color="#E6EBF1", lw=0.5)
    ax.set_axisbelow(True)
    polish_axes(ax, grid_axis=None)
    ax.set_title("(a) Original coordinates: only $u_\\pm$ keep their line", fontsize=10.2, pad=5)

    # (b) eigen-coordinates c = Q^T x; the map is D = diag(3, 1)
    ax2 = fig.add_subplot(gs[0, 1])
    _arc(ax2, 1.0, GRAY, lw=1.1, ls="--", zorder=2)
    ell2 = np.vstack([3.0 * np.cos(th), np.sin(th)])
    ax2.fill(ell2[0], ell2[1], color=LIGHT_BLUE, alpha=0.50, zorder=1)
    ax2.plot(ell2[0], ell2[1], color=STEEL, lw=1.8, zorder=3)

    _arrow(ax2, (0, 0), (3.0, 0.0), NAVY, lw=2.0, ms=12, zorder=7)
    _arrow(ax2, (0, 0), (0.0, 1.0), AMBER, lw=2.0, ms=12, zorder=7)
    ax2.plot([0.0], [0.0], marker="o", ms=3.0, color=NAVY, zorder=9)

    c = np.array([0.5, np.sqrt(3.0) / 2.0])
    Dc = np.diag([3.0, 1.0]) @ c
    _arrow(ax2, (0, 0), c, GRAY, lw=1.5, ms=10, zorder=6)
    _arrow(ax2, (0, 0), Dc, CORAL, lw=1.8, ms=11, zorder=6)
    ax2.text(0.50, 1.02, "$c$", color=GRAY, fontsize=11, ha="right", va="center")
    ax2.text(
        1.55, 0.98, "$Dc$", color=CORAL, fontsize=11, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8),
    )
    ax2.text(
        2.94, -0.30, "$(1,0)\\mapsto(3,0)$", color=NAVY, fontsize=8.8,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
    )
    ax2.text(
        0.13, 1.08, "$(0,1)\\mapsto(0,1)$", color="#8A5A12", fontsize=8.8,
        ha="left", va="bottom",
    )
    ax2.text(
        0.02, 0.03, "eigen-coordinates $c=Q^\\top x$\n$D=\\mathrm{diag}(3,1)$",
        transform=ax2.transAxes, fontsize=8.2, color=GRAY, va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.82),
    )
    ax2.set_xlim(-3.55, 3.55)
    ax2.set_ylim(-1.85, 1.85)
    ax2.set_aspect("equal")
    ax2.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax2.set_yticks([-1, 0, 1])
    ax2.set_xlabel("$c_+$ (along $u_+$)", labelpad=1)
    ax2.set_ylabel("$c_-$ (along $u_-$)", labelpad=1)
    ax2.grid(True, color="#E6EBF1", lw=0.5)
    ax2.set_axisbelow(True)
    polish_axes(ax2, grid_axis=None)
    ax2.set_title("(b) Eigen-coordinates: $A$ becomes $D=\\mathrm{diag}(3,1)$", fontsize=10.2, pad=5)

    return save_figure(fig, "lesson04-geometry.pdf")


# ---------------------------------------------------------------------------
# Figure 3: defective shear, complex rotation and non-normal transient growth
# ---------------------------------------------------------------------------
def figure_cases() -> Path:
    fig, axes = plt.subplots(
        1, 3, figsize=(10.8, 3.85),
        gridspec_kw={"width_ratios": [1.18, 1.0, 1.22], "wspace": 0.27},
    )

    # (a) S = [[1, 1], [0, 1]]: unit square mapped for k = 0, 1, 2, 3
    ax = axes[0]
    unit_square = np.array(
        [[0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0]]
    )
    shade = [LINE_GRAY, "#8FB8E3", STEEL, NAVY]
    for k, col in zip(range(4), shade):
        Pk = np.linalg.matrix_power(S_SHEAR, k) @ unit_square
        ax.plot(
            Pk[0], Pk[1], color=col, lw=1.35, ls="--" if k == 0 else "-",
            zorder=2 + k, alpha=0.95,
        )
        ax.text(
            Pk[0, 2] + 0.06, Pk[1, 2] + 0.05, f"$S^{k}$",
            color=col if k > 0 else GRAY, fontsize=8.2, ha="left", va="bottom",
        )
    _arrow(ax, (0, 0), (1.0, 0.0), AMBER, lw=2.0, ms=11, zorder=8)
    _arrow(ax, (0, 0), (3.0, 1.0), CORAL, lw=1.7, ms=10, zorder=7)
    ax.text(
        0.58, -0.12, "$e_1$ (fixed)", color="#8A5A12", fontsize=8.6,
        ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
    )
    ax.set_xlim(-0.35, 4.55)
    ax.set_ylim(-0.55, 2.55)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=1)
    polish_axes(ax, grid_axis=None)
    ax.set_title("(a) Defective shear: one eigenvector", fontsize=9.6, pad=5)
    ax.text(
        0.02, 0.97, "$\\lambda=1$ (double), $\\dim E_1=1$\n$S^k e_2=(k,1)$: linear growth",
        transform=ax.transAxes, fontsize=8.2, color=NAVY, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
    )

    # (b) rotation by 60 degrees: a regular hexagon orbit, no real eigenvector
    ax = axes[1]
    _arc(ax, 1.0, GRAY, lw=1.0, ls="--", zorder=1)
    orbit = np.array([np.linalg.matrix_power(R60, k) @ np.array([1.0, 0.0]) for k in range(6)])
    closed = np.vstack([orbit, orbit[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color=STEEL, lw=1.2, alpha=0.55, zorder=2)
    for k in range(6):
        start = orbit[k] * 0.985
        end = orbit[(k + 1) % 6] * 0.985
        _arrow(ax, start, end, AMBER if k == 0 else STEEL, lw=1.5, ms=9, zorder=4)
    ax.scatter(orbit[:, 0], orbit[:, 1], s=16, color=NAVY, zorder=6)
    ax.scatter([0.0], [0.0], s=18, color=NAVY, marker="+", zorder=7)
    ax.text(1.06, 0.10, "$v_0$", fontsize=9.2, color=NAVY, ha="left", va="bottom")
    ax.text(0.50, 0.98, "$Rv_0$", fontsize=9.2, color="#8A5A12", ha="center", va="bottom")
    ax.text(
        0.02, 0.03,
        "$\\lambda=e^{\\pm i\\pi/3}$\n$|\\lambda|=1$, $R^6=I$",
        transform=ax.transAxes, fontsize=8.2, color=NAVY, va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
    )
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=1)
    polish_axes(ax, grid_axis=None)
    ax.set_title("(b) Rotation $60^\\circ$: no real eigenvector", fontsize=9.6, pad=5)

    # (c) N = 0.9 I + 5 E: rho = 0.9 < 1 but transient growth
    ax = axes[2]
    ks = np.arange(0, 61)
    norms = np.array(
        [np.linalg.norm(np.linalg.matrix_power(N_NONNORMAL, int(k)), 2) for k in ks]
    )
    ax.semilogy(ks, norms, color=CORAL, lw=2.0, label="$\\|N^k\\|_2$")
    ax.semilogy(ks, 0.9**ks, color=NAVY, lw=1.3, ls="--", label="$0.9^k$")
    ax.axhline(1.0, color=GRAY, lw=0.8, ls=":", zorder=1)
    peak = int(np.argmax(norms))
    ax.annotate(
        f"peak $k={ks[peak]}$: $\\|N^{{k}}\\|_2={norms[peak]:.2f}$",
        xy=(ks[peak], norms[peak]), xytext=(19, 33), textcoords="data",
        fontsize=8.2, color=CORAL,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9),
    )
    ax.set_xlim(0, 60)
    ax.set_ylim(1e-3, 80)
    ax.set_xlabel("iteration $k$", labelpad=1)
    ax.set_ylabel("spectral norm (log scale)", labelpad=1)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.set_title("(c) Non-normal: $\\rho(N)=0.9$, yet growth", fontsize=9.6, pad=5)

    return save_figure(fig, "lesson04-cases.pdf")


# ---------------------------------------------------------------------------
# Figure 4: power iteration on A = [[2, 1], [1, 2]]
# ---------------------------------------------------------------------------
def _power_iterate(k: int) -> np.ndarray:
    """u_k = A^k e_1 / ||A^k e_1|| from the closed form."""
    p = 3.0**k
    return np.array([p + 1.0, p - 1.0]) / np.sqrt(2.0 * (9.0**k + 1.0))


def figure_power() -> Path:
    up = np.array([1.0, 1.0]) / np.sqrt(2.0)
    um = np.array([1.0, -1.0]) / np.sqrt(2.0)

    fig, axes = plt.subplots(
        1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [0.95, 1.25], "wspace": 0.22}
    )

    # (a) directions on the unit circle
    ax = axes[0]
    _arc(ax, 1.0, GRAY, lw=0.9, ls="--", zorder=1)
    ax.plot(
        [-1.15 * up[0], 1.15 * up[0]], [-1.15 * up[1], 1.15 * up[1]],
        color=NAVY, lw=1.0, ls=":", zorder=2,
    )
    ax.plot(
        [-1.15 * um[0], 1.15 * um[0]], [-1.15 * um[1], 1.15 * um[1]],
        color=AMBER, lw=1.0, ls=":", zorder=2,
    )
    orbit = np.array([_power_iterate(k) for k in range(8)])
    ax.plot(orbit[:, 0], orbit[:, 1], color=STEEL, lw=0.9, alpha=0.55, zorder=3)
    for k in range(5):
        _arrow(ax, orbit[k] * 1.0, orbit[k + 1] * 1.0, AMBER, lw=1.25, ms=8, zorder=4)
    ax.scatter(orbit[:6, 0], orbit[:6, 1], s=20, color=NAVY, zorder=6)
    ax.scatter(orbit[0, 0], orbit[0, 1], s=28, color=AMBER, zorder=7)
    # failed start: the other eigenvector u_- (eigenvalue 1)
    ax.scatter(
        [um[0]], [um[1]], s=42, color=CORAL, marker="D", zorder=7,
        edgecolor="white", linewidth=0.6,
    )
    ax.text(1.07, 0.06, "$u_0$", fontsize=9.2, color="#8A5A12", ha="left", va="center")
    ax.text(0.95, 0.41, "$u_1$", fontsize=8.6, color=NAVY, ha="left", va="top")
    ax.text(0.76, 0.555, "$u_2$", fontsize=8.6, color=NAVY, ha="right", va="top")
    ax.text(0.59, 0.84, "$u_+$", fontsize=9.2, color=NAVY, ha="right", va="center")
    ax.text(
        0.80, -0.78, "start $(1,-1)/\\sqrt{2}$\nstuck at $\\lambda=1$",
        fontsize=7.9, color=CORAL, ha="left", va="top",
    )
    ax.set_xlim(-1.25, 1.95)
    ax.set_ylim(-1.35, 1.25)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("first coordinate", labelpad=1)
    ax.set_ylabel("second coordinate", labelpad=1)
    polish_axes(ax, grid_axis=None)
    ax.set_title("(a) Iterates turn towards $u_+$", fontsize=10.0, pad=5)

    # (b) direction and Rayleigh errors on a log scale
    ax = axes[1]
    k = np.arange(1, 11)
    delta = np.arctan(3.0 ** (-k))
    rerr = 2.0 / (9.0**k + 1.0)
    ax.semilogy(k, delta, "o-", color=NAVY, ms=3.6, lw=1.6, label="direction error $\\delta_k$ (rad)")
    ax.semilogy(k, rerr, "s-", color=AMBER, ms=3.3, lw=1.6, label="Rayleigh error $3-R_k$")
    d_guide = (1.0 / 3.0) ** (k - 1) * delta[0]
    r_guide = (1.0 / 9.0) ** (k - 1) * rerr[0]
    ax.semilogy(k, d_guide, color=GRAY, lw=0.9, ls=":", zorder=1)
    ax.semilogy(k, r_guide, color=GRAY, lw=0.9, ls=":", zorder=1)
    ax.semilogy(
        [1, 10], [np.pi / 2, np.pi / 2], color=CORAL, lw=1.5, ls="--",
        label="start $(1,-1)/\\sqrt{2}$: fixed at $\\lambda=1$",
    )
    ax.set_xlim(0.7, 10.4)
    ax.set_ylim(1e-9, 6.0)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("iteration $k$", labelpad=1)
    ax.set_ylabel("error (log scale)", labelpad=1)
    ax.legend(loc="lower left", fontsize=8.0, frameon=False)
    ax.set_title("(b) Direction error $\\propto 3^{-k}$, Rayleigh error $\\propto 9^{-k}$", fontsize=10.0, pad=5)

    return save_figure(fig, "lesson04-power.pdf")


# ---------------------------------------------------------------------------
# Figure 5: training uses -- covariance/PCA and spectral radius versus norm
# ---------------------------------------------------------------------------
def _pca_sample():
    rng = np.random.default_rng(4)
    L = np.linalg.cholesky(SIGMA)
    X = (L @ rng.normal(size=(2, 2000))).T
    Xc = X - X.mean(axis=0, keepdims=True)
    C = np.cov(Xc.T)
    evals, evecs = np.linalg.eigh(C)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    if evecs[0, 0] < 0:
        evecs[:, 0] *= -1.0
    if evecs[0, 1] < 0:
        evecs[:, 1] *= -1.0
    return Xc, evals, evecs


def figure_training() -> Path:
    Xc, evals, evecs = _pca_sample()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.6, 4.15), gridspec_kw={"width_ratios": [1.02, 1.0], "wspace": 0.24}
    )

    # (a) PCA scatter, covariance ellipse and principal axes
    ax = axes[0]
    ax.scatter(
        Xc[:900, 0], Xc[:900, 1], s=5, color=STEEL, alpha=0.30,
        edgecolors="none", zorder=2, rasterized=False,
    )
    th = np.linspace(0.0, 2.0 * np.pi, 400)
    circ = np.vstack([np.cos(th), np.sin(th)])
    ell = evecs @ np.diag(2.0 * np.sqrt(evals)) @ circ
    ax.plot(ell[0], ell[1], color=NAVY, lw=1.3, ls="--", zorder=4)
    ax.scatter([0.0], [0.0], marker="+", s=50, color=NAVY, zorder=8)
    for i, col in enumerate((NAVY, AMBER)):
        tip = 2.0 * np.sqrt(evals[i]) * evecs[:, i]
        _arrow(ax, (0, 0), tip, col, lw=2.0, ms=11, zorder=7)
    ax.text(
        2.9, 1.45,
        "$q_1$: $\\hat\\lambda_1=2.300$\n(93.7% of variance)",
        fontsize=8.6, color=NAVY, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax.text(
        3.95, -2.32,
        "$q_2$: $\\hat\\lambda_2=0.155$\n(6.3%)",
        fontsize=8.6, color="#8A5A12", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-3.3, 3.3)
    ax.set_aspect("equal")
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("$x_1$", labelpad=1)
    ax.set_ylabel("$x_2$", labelpad=1)
    polish_axes(ax, grid_axis=None)
    ax.grid(True, color="#E6EBF1", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title("(a) PCA: covariance eigenvectors are principal axes", fontsize=9.8, pad=5)

    # (b) spectral radius versus spectral norm for three matrices
    ax = axes[1]
    H = np.array([[3.0, 1.0], [1.0, 3.0]])
    mats = [A, H, N_NONNORMAL]
    rho = np.array([np.max(np.abs(np.linalg.eigvals(M))) for M in mats])
    sig = np.array([np.linalg.svd(M, compute_uv=False)[0] for M in mats])
    x = np.arange(3)
    width = 0.34
    bars1 = ax.bar(
        x - width / 2, rho, width, color=NAVY,
        label="$\\rho(A)=\\max_i|\\lambda_i|$", zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2, sig, width, color=CORAL,
        label="$\\|A\\|_2=\\sigma_{\\max}(A)$", zorder=3,
    )
    for bars, vals in ((bars1, rho), (bars2, sig)):
        for rect, val in zip(bars, vals):
            label = f"{val:.2f}" if abs(val - round(val, 1)) > 1e-9 else f"{val:.1f}"
            ax.text(
                rect.get_x() + rect.get_width() / 2, val + 0.09, label,
                ha="center", va="bottom", fontsize=8.3, color=NAVY,
            )
    ax.axhline(1.0, color=GRAY, lw=0.8, ls=":", zorder=1)
    ax.set_xticks(x, ["symmetric\n$A$", "Hessian\n$H$", "non-normal\n$N$"])
    ax.set_ylim(0.0, 6.25)
    ax.set_ylabel("magnitude", labelpad=1)
    ax.legend(loc="upper left", fontsize=8.2, frameon=False)
    polish_axes(ax, grid_axis="y")
    ax.set_title("(b) Spectral radius vs spectral norm", fontsize=9.8, pad=5)
    return save_figure(fig, "lesson04-training.pdf")


# ---------------------------------------------------------------------------
# Ledger, assertions and generation
# ---------------------------------------------------------------------------
def _ledger() -> None:
    print("Lesson 04 v2 numerical ledger")
    print("-----------------------------")

    vals = np.linalg.eigvalsh(A)
    assert np.allclose(vals, [1.0, 3.0])
    print(f"A = [[2,1],[1,2]]: eigenvalues {vals[0]:.0f}, {vals[1]:.0f}")
    A10 = np.linalg.matrix_power(A, 10)
    assert np.allclose(A10, [[29525.0, 29524.0], [29524.0, 29525.0]])
    print(f"A^10 = [[{A10[0,0]:.0f},{A10[0,1]:.0f}],[{A10[1,0]:.0f},{A10[1,1]:.0f}]]")
    print(f"A^10 e1 = ({A10[0,0]:.0f}, {A10[1,0]:.0f})")

    # power iteration: closed forms, errors and rates
    print("power iteration from u0 = (1, 0):")
    u = np.array([1.0, 0.0])
    for k in range(1, 8):
        u = A @ u
        u = u / np.linalg.norm(u)
        uk = _power_iterate(k)
        assert np.allclose(u, uk, atol=1e-14)
        ray = float(u @ A @ u)
        ray_formula = (3.0 ** (2 * k + 1) + 1.0) / (3.0 ** (2 * k) + 1.0)
        assert abs(ray - ray_formula) < 1e-13
        delta = np.arctan(3.0 ** (-k))
        assert abs(np.cos(np.arctan(3.0 ** (-k))) - float(u @ np.array([1.0, 1.0]) / np.sqrt(2.0))) < 1e-14
        print(
            f"  k={k}: u=({u[0]:.6f},{u[1]:.6f})  R={ray:.9f}  "
            f"Rayleigh err={3.0 - ray:.4e}  dir err={delta:.4e} rad"
        )
    delta8, delta9 = np.arctan(3.0**-8), np.arctan(3.0**-9)
    r8 = 2.0 / (9.0**8 + 1.0)
    r9 = 2.0 / (9.0**9 + 1.0)
    assert abs(delta9 / delta8 - 1.0 / 3.0) < 1e-4
    assert abs(r9 / r8 - 1.0 / 9.0) < 1e-4
    print(f"  asymptotic error ratios: direction {delta9/delta8:.6f} (1/3), Rayleigh {r9/r8:.6f} (1/9)")

    # shear
    assert np.allclose(np.linalg.matrix_power(S_SHEAR, 5), [[1.0, 5.0], [0.0, 1.0]])
    assert np.linalg.matrix_rank(S_SHEAR - np.eye(2)) == 1
    print("shear S = [[1,1],[0,1]]: lambda=1 double, rank(S-I)=1, S^5=[[1,5],[0,1]]")

    # rotation
    ev = np.linalg.eigvals(R60)
    assert np.allclose(sorted(ev, key=lambda z: z.imag), [np.exp(-1j * THETA), np.exp(1j * THETA)])
    assert np.allclose(np.linalg.matrix_power(R60, 3), -np.eye(2), atol=1e-14)
    assert np.allclose(np.linalg.matrix_power(R60, 6), np.eye(2), atol=1e-14)
    assert not np.allclose(ev.imag, 0.0)
    print("R(60 deg): eigenvalues exp(+- i pi/3), R^3=-I, R^6=I (complex pair)")

    # non-normal growth
    neig = np.linalg.eigvals(N_NONNORMAL)
    assert np.allclose(neig, [0.9, 0.9])
    nsig = np.linalg.svd(N_NONNORMAL, compute_uv=False)
    assert abs(nsig[0] - 5.157066051117285) < 1e-12
    norms = np.array(
        [np.linalg.norm(np.linalg.matrix_power(N_NONNORMAL, k), 2) for k in range(61)]
    )
    peak = int(np.argmax(norms))
    assert peak == 9 and abs(norms[9] - 19.37876976289311) < 1e-9
    offdiag9 = 45.0 * 0.9**8
    assert abs(offdiag9 - 19.37102445) < 1e-9
    assert np.allclose(np.linalg.matrix_power(N_NONNORMAL, 3), [[0.729, 12.15], [0.0, 0.729]], atol=1e-12)
    print(
        "N = 0.9I + 5E: eigenvalues 0.9,0.9; ||N||_2="
        f"{nsig[0]:.4f}; peak ||N^k||_2 at k={peak}: {norms[peak]:.4f} "
        f"(N^9 off-diagonal {offdiag9:.4f}); "
        f"||N^100||_2={np.linalg.norm(np.linalg.matrix_power(N_NONNORMAL, 100), 2):.5f}"
    )
    print(f"0.9^100 = {0.9**100:.6e}; 1.1^100 = {1.1**100:.4f}; ratio = {(1.1/0.9)**100:.4e}")

    # PCA sample
    Xc, evals, evecs = _pca_sample()
    assert np.allclose(evals, [2.30022104, 0.15463058], atol=1e-6)
    assert abs(evals[0] / evals.sum() - 0.9370) < 5e-4
    pop = np.linalg.eigvalsh(SIGMA)
    assert np.allclose(pop, [0.15341439, 2.34658561], atol=1e-7)
    print(
        f"PCA sample (seed 4, n=2000): eigenvalues {evals[0]:.4f}, {evals[1]:.4f}; "
        f"variance shares {evals[0]/evals.sum():.4f}, {evals[1]/evals.sum():.4f}"
    )
    print(f"population covariance eigenvalues: {pop[0]:.4f}, {pop[1]:.4f}")
    print(f"tr(Sigma) = {np.trace(SIGMA):.2f}")


def main() -> None:
    _ledger()
    use_style()
    paths = [
        figure_geometry(),
        figure_cases(),
        figure_power(),
        figure_training(),
    ]
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
