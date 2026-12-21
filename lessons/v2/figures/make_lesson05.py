"""Generate the deterministic vector figures for Lesson 05 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson05.py

Every plotted quantity is recomputed from a small, seeded numerical model and
checked with assertions before it is drawn.  The PDFs carry no timestamps, so
reruns are byte-for-byte reproducible.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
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

OUTDIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Shared numerical objects (all checked in verify_numbers)
# ---------------------------------------------------------------------------
A_WORKED = np.array([[3.0, 0.0], [4.0, 5.0]])
V1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
V2 = np.array([1.0, -1.0]) / np.sqrt(2.0)
SIGMA = np.array([np.sqrt(45.0), np.sqrt(5.0)])
U1 = A_WORKED @ V1 / SIGMA[0]
U2 = A_WORKED @ V2 / SIGMA[1]
V_WORKED = np.column_stack([V1, V2])
U_WORKED = np.column_stack([U1, U2])
T1 = SIGMA[0] * np.outer(U1, V1)
T2 = SIGMA[1] * np.outer(U2, V2)

# Two PCA data clouds on the same scale.
P_COLLINEAR = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
P_NOISY = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.4], [3.0, 2.6]])

# 32 x 32 matrix with geometric singular values for the Eckart--Young plot.
N_ERR = 32
R_GEOM = 0.72
M_ERR, D_ERR = 32, 32


def _pca(X: np.ndarray) -> dict[str, np.ndarray | float]:
    """Population-convention PCA (divide the covariance by n)."""
    n = X.shape[0]
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = Xc.T @ Xc / n
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    # Deterministic sign: largest-magnitude entry of the first PC is positive.
    for j in range(2):
        idx = int(np.argmax(np.abs(evecs[:, j])))
        if evecs[idx, j] < 0:
            evecs[:, j] *= -1.0
    scores = Xc @ evecs
    sv = np.linalg.svd(Xc, compute_uv=False)
    return {
        "mean": mean,
        "Xc": Xc,
        "cov": cov,
        "evals": evals,
        "evecs": evecs,
        "scores": scores,
        "sv": sv,
    }


PCA_COLLINEAR = _pca(P_COLLINEAR)
PCA_NOISY = _pca(P_NOISY)


def _error_experiment() -> dict[str, np.ndarray | float]:
    """Seeded 32 x 32 matrix with geometric singular values 10 * 0.72**(i-1)."""
    rng = np.random.default_rng(42)
    Um, _ = np.linalg.qr(rng.normal(size=(M_ERR, M_ERR)))
    Vm, _ = np.linalg.qr(rng.normal(size=(D_ERR, D_ERR)))
    sv = 10.0 * R_GEOM ** np.arange(D_ERR)
    A = Um @ np.diag(sv) @ Vm.T
    s = np.linalg.svd(A, compute_uv=False)
    norm_a = float(np.linalg.norm(A))
    ks = np.arange(1, 17)
    ey = np.array(
        [np.linalg.norm(A - (Um[:, :k] * s[:k]) @ Vm[:, :k].T) / norm_a for k in ks]
    )
    rng_r = np.random.default_rng(2025)
    rand_min, rand_med, rand_max = [], [], []
    for k in ks:
        vals = []
        for _ in range(60):
            P, _ = np.linalg.qr(rng_r.normal(size=(M_ERR, int(k))))
            Q, _ = np.linalg.qr(rng_r.normal(size=(D_ERR, int(k))))
            R = P @ (P.T @ A @ Q) @ Q.T
            vals.append(np.linalg.norm(A - R) / norm_a)
        assert min(vals) >= ey[k - 1] - 1e-12, "SVD must be the lower envelope"
        rand_min.append(min(vals))
        rand_med.append(float(np.median(vals)))
        rand_max.append(max(vals))
    return {
        "A": A,
        "s": s,
        "ks": ks,
        "ey": ey,
        "rand_min": np.array(rand_min),
        "rand_med": np.array(rand_med),
        "rand_max": np.array(rand_max),
    }


ERROR_EXP = _error_experiment()


def _spectra() -> dict[str, np.ndarray]:
    """Four 64 x 64 spectra: fast decay, power law, isotropic, Gaussian."""
    n = 64
    # Fast decay: four planted singular values 8, 4, 2, 1 plus small seeded noise.
    rng = np.random.default_rng(11)
    Uf, _ = np.linalg.qr(rng.normal(size=(n, n)))
    Vf, _ = np.linalg.qr(rng.normal(size=(n, n)))
    target = np.zeros(n)
    target[:4] = 8.0 * 0.5 ** np.arange(4)
    A_fast = Uf @ np.diag(target) @ Vf.T + 1e-3 * rng.normal(size=(n, n))
    s_fast = np.linalg.svd(A_fast, compute_uv=False)

    s_power = 1.0 / np.arange(1, n + 1)

    rng_iso = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng_iso.normal(size=(n, n)))
    s_iso = np.linalg.svd(Q, compute_uv=False)

    rng_g = np.random.default_rng(0)
    s_gauss = np.linalg.svd(rng_g.normal(size=(n, n)), compute_uv=False)

    return {
        "fast": s_fast,
        "power": s_power,
        "iso": s_iso,
        "gauss": s_gauss,
    }


SPECTRA = _spectra()


def _energy(s: np.ndarray) -> np.ndarray:
    return np.cumsum(s**2) / np.sum(s**2)


def _k_for(energy: np.ndarray, level: float) -> int:
    return int(np.searchsorted(energy, level) + 1)


# ---------------------------------------------------------------------------
# Assertions: every number used in the lesson text
# ---------------------------------------------------------------------------
def verify_numbers() -> None:
    """Assert all numerical claims made in lesson-05-v2.tex."""
    s = SIGMA
    assert np.allclose(A_WORKED.T @ A_WORKED, [[25.0, 20.0], [20.0, 25.0]], atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(A_WORKED.T @ A_WORKED), [5.0, 45.0], atol=1e-12)
    assert np.allclose(s**2, [45.0, 5.0], atol=1e-12)
    assert np.allclose(U_WORKED.T @ U_WORKED, np.eye(2), atol=1e-12)
    assert np.allclose(V_WORKED.T @ V_WORKED, np.eye(2), atol=1e-12)
    assert np.allclose(U_WORKED @ np.diag(s) @ V_WORKED.T, A_WORKED, atol=1e-12)
    assert np.allclose(T1, [[1.5, 1.5], [4.5, 4.5]], atol=1e-12)
    assert np.allclose(T2, [[1.5, -1.5], [-0.5, 0.5]], atol=1e-12)
    assert np.allclose(T1 + T2, A_WORKED, atol=1e-12)
    assert np.isclose(np.linalg.norm(A_WORKED, "fro"), np.sqrt(50.0), atol=1e-12)
    assert np.isclose(np.linalg.norm(A_WORKED - T1, "fro"), np.sqrt(5.0), atol=1e-12)
    assert np.isclose(np.linalg.norm(A_WORKED - T1, "fro") / np.linalg.norm(A_WORKED, "fro"),
                      np.sqrt(0.1), atol=1e-12)
    assert np.isclose(s[0] ** 2 / np.sum(s**2), 0.9, atol=1e-12)
    assert np.isclose(s[0] / s[1], 3.0, atol=1e-12)
    assert np.isclose(np.linalg.det(A_WORKED), 15.0, atol=1e-12)
    assert np.isclose(s[0] * s[1], 15.0, atol=1e-12)
    assert np.allclose(A_WORKED @ A_WORKED.T, [[9.0, 12.0], [12.0, 41.0]], atol=1e-12)
    assert np.allclose(np.linalg.eigvalsh(A_WORKED @ A_WORKED.T), [5.0, 45.0], atol=1e-12)

    # PCA: exactly collinear cloud.
    col = PCA_COLLINEAR
    assert np.allclose(col["mean"], [1.5, 1.5], atol=1e-12)
    assert np.allclose(col["cov"], [[1.25, 1.25], [1.25, 1.25]], atol=1e-12)
    assert np.allclose(col["evals"], [2.5, 0.0], atol=1e-12)
    assert np.allclose(col["scores"][:, 0], [-2.12132034, -0.70710678, 0.70710678, 2.12132034],
                       atol=1e-7)
    assert np.allclose(col["scores"][:, 1], 0.0, atol=1e-12)
    assert np.allclose(col["sv"], [np.sqrt(10.0), 0.0], atol=1e-12)
    col_err = np.linalg.norm(
        col["Xc"] - np.outer(col["scores"][:, 0], col["evecs"][:, 0])
    )
    assert col_err < 1e-12

    # PCA: noisy cloud.
    noisy = PCA_NOISY
    assert np.allclose(noisy["mean"], [1.5, 1.5], atol=1e-12)
    assert np.allclose(noisy["cov"], [[1.25, 1.15], [1.15, 1.13]], atol=1e-12)
    assert np.allclose(noisy["evals"], [2.34156415, 0.03843585], atol=1e-7)
    assert np.allclose(noisy["evecs"][:, 0], [0.72529409, 0.68843916], atol=1e-7)
    assert np.allclose(noisy["evecs"][:, 1], [-0.68843916, 0.72529409], atol=1e-7)
    assert np.allclose(noisy["sv"], [3.06043406, 0.39210124], atol=1e-6)
    assert np.allclose(noisy["scores"][:, 0], [-2.12059988, -0.70686663, 0.98224229, 1.84522422],
                       atol=1e-6)
    assert np.allclose(noisy["scores"][:, 1], [-0.05528240, -0.01842747, 0.30854510, -0.23483524],
                       atol=1e-6)
    assert np.isclose(noisy["evals"][0] / np.sum(noisy["evals"]), 0.98385048, atol=1e-7)
    assert np.isclose(np.sum(noisy["sv"] ** 2), 9.52, atol=1e-9)
    noisy_err = np.linalg.norm(
        noisy["Xc"] - np.outer(noisy["scores"][:, 0], noisy["evecs"][:, 0])
    )
    assert np.isclose(noisy_err, noisy["sv"][1], atol=1e-10)
    assert np.isclose(noisy_err / np.linalg.norm(noisy["Xc"]), 0.12708074, atol=1e-7)

    # Fig 4 spectra thresholds.
    e_fast, e_power = _energy(SPECTRA["fast"]), _energy(SPECTRA["power"])
    e_iso, e_gauss = _energy(SPECTRA["iso"]), _energy(SPECTRA["gauss"])
    assert np.isclose(np.sum(SPECTRA["fast"][:4] ** 2) / np.sum(SPECTRA["fast"] ** 2),
                      0.99995754, atol=1e-4)
    assert np.allclose(SPECTRA["iso"], 1.0, atol=1e-12)
    assert np.allclose(e_iso, np.arange(1, 65) / 64.0, atol=1e-12)
    assert _k_for(e_fast, 0.95) == 3 and _k_for(e_fast, 0.99) == 4
    assert _k_for(e_power, 0.90) == 6 and _k_for(e_power, 0.95) == 10 and _k_for(e_power, 0.99) == 31
    assert _k_for(e_iso, 0.90) == 58 and _k_for(e_iso, 0.95) == 61 and _k_for(e_iso, 0.99) == 64
    assert _k_for(e_gauss, 0.90) == 33 and _k_for(e_gauss, 0.95) == 40 and _k_for(e_gauss, 0.99) == 50
    assert np.isclose(e_gauss[7], 0.38441867, atol=1e-7)   # k = 8
    assert np.isclose(e_gauss[15], 0.62784840, atol=1e-7)  # k = 16
    assert np.isclose(e_gauss[39], 0.95301183, atol=1e-6)  # k = 40 above 95%
    assert np.isclose(e_gauss[38], 0.94722844, atol=1e-6)  # k = 39 below 95%
    assert np.isclose(e_gauss[32], 0.90007023, atol=1e-6)  # k = 33 above 90%
    assert np.isclose(e_power[9], 0.95111005, atol=1e-7)   # k = 10
    assert np.isclose(e_power[5], 0.91528230, atol=1e-6)   # k = 6
    assert np.isclose(e_power[30], 0.99003345, atol=1e-6)  # k = 31
    assert np.isclose(e_fast[2], 0.98821699, atol=1e-6)    # k = 3
    assert np.isclose(e_fast[3], 0.99995754, atol=1e-6)    # k = 4
    assert np.isclose(np.sqrt(1.0 - e_iso[7]), np.sqrt(56.0 / 64.0), atol=1e-12)

    # Fig 5 error experiment: E--Y equals the geometric tail r^k, random >= SVD.
    exp = ERROR_EXP
    ks = exp["ks"]
    assert np.allclose(exp["ey"], R_GEOM ** ks, rtol=2e-5, atol=1e-12)
    sA = np.linalg.svd(exp["A"], compute_uv=False)
    assert np.allclose(sA, 10.0 * R_GEOM ** np.arange(M_ERR), rtol=1e-9)
    assert np.all(exp["rand_min"] >= exp["ey"] - 1e-12)
    assert np.isclose(exp["ey"][0], 0.72, atol=1e-12)

    # Storage / LoRA arithmetic (v1 checks and BUILD.md row 05).
    assert 768 * 32 * 2 == 49152 and 768**2 == 589824
    assert 49152 / 589824 == 1.0 / 12.0
    assert 49152 + 32 == 49184
    assert 4096 * 8 * 2 == 65536 and 4096**2 == 16777216 and 16777216 // 65536 == 256
    assert 64 * 4 * 2 == 512 and 64**2 == 4096 and 512 / 4096 == 0.125
    assert 4096 * 8 * 2 + 8 == 65544
    assert 49184 * 4 == 196736 and 589824 * 4 == 2359296


# ---------------------------------------------------------------------------
# Figure 1: geometry of the SVD on the unit circle
# ---------------------------------------------------------------------------
def _arrow(ax, start, end, color, lw=1.5, ms=9.0, zorder=6, linestyle="-"):
    ax.add_patch(
        FancyArrowPatch(
            tuple(start),
            tuple(end),
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
            linestyle=linestyle,
        )
    )


def _panel(ax, xlim, ylim, title):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.set_title(title, fontsize=8.8, color=NAVY, pad=5)


def geometry() -> None:
    use_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.12))
    lim = 1.32
    big = 8.15

    # (a) Input unit circle with right singular vectors.
    ax = axes[0]
    _panel(ax, (-lim, lim), (-lim, lim), "(a) input: unit circle")
    ax.add_patch(Circle((0, 0), 1.0, facecolor=LIGHT_BLUE, edgecolor=STEEL, lw=1.6, alpha=0.55))
    _arrow(ax, (0, 0), V1, NAVY, lw=1.5)
    _arrow(ax, (0, 0), V2, CORAL, lw=1.5)
    ax.text(*(0.80 * V1 + np.array([-0.30, 0.16])), r"$v_1$", fontsize=9.5, color=NAVY,
            fontweight="bold")
    ax.text(*(0.70 * V2 + np.array([-0.40, -0.14])), r"$v_2$", fontsize=9.5, color=CORAL,
            fontweight="bold")
    ax.text(0, -1.23, r"$\|x\|=1$", ha="center", va="bottom", fontsize=7.6, color=GRAY)

    # (b) V^T rotates/reflects the frame; the circle is unchanged.
    ax = axes[1]
    _panel(ax, (-lim, lim), (-lim, lim), r"(b) $V^\top$: align")
    ax.add_patch(Circle((0, 0), 1.0, facecolor=LIGHT_BLUE, edgecolor=STEEL, lw=1.6, alpha=0.55))
    _arrow(ax, (0, 0), (1, 0), AMBER, lw=1.5)
    _arrow(ax, (0, 0), (0, 1), AMBER, lw=1.5)
    ax.text(0.86, -0.23, r"$e_1$", fontsize=8.5, color=AMBER, fontweight="bold")
    ax.text(0.10, 0.83, r"$e_2$", fontsize=8.5, color=AMBER, fontweight="bold")
    ax.text(0, -1.23, r"orthogonal: no stretch", ha="center", va="bottom", fontsize=7.3,
            color=GRAY)

    # (c) Sigma stretches along the coordinate axes.
    ax = axes[2]
    _panel(ax, (-big, big), (-big, big), r"(c) $\Sigma$: stretch")
    ax.add_patch(Ellipse((0, 0), 2 * SIGMA[0], 2 * SIGMA[1], facecolor=LIGHT_GREEN,
                         edgecolor=TEAL, lw=1.6, alpha=0.60))
    _arrow(ax, (0, 0), (SIGMA[0], 0), CORAL, lw=1.6)
    _arrow(ax, (0, 0), (0, SIGMA[1]), NAVY, lw=1.6)
    ax.text(SIGMA[0] * 0.56, -0.75, r"$\sigma_1=6.71$", ha="center", va="top", fontsize=8.0,
            color=CORAL, fontweight="bold")
    ax.text(0.42, SIGMA[1] * 0.62, r"$\sigma_2=2.24$", ha="left", va="center", fontsize=8.0,
            color=NAVY, fontweight="bold")
    ax.text(0, -7.75, r"scale axes by $\sigma_1,\sigma_2$", ha="center", va="bottom",
            fontsize=7.3, color=GRAY)

    # (d) U rotates/reflects the stretched ellipse into the output plane.
    ax = axes[3]
    _panel(ax, (-big, big), (-big, big), r"(d) $U$: output ellipse")
    ang = np.degrees(np.arctan2(U1[1], U1[0]))
    ax.add_patch(Ellipse((0, 0), 2 * SIGMA[0], 2 * SIGMA[1], angle=ang,
                         facecolor=LIGHT_PURPLE, edgecolor=PURPLE, lw=1.6, alpha=0.55))
    _arrow(ax, (0, 0), SIGMA[0] * U1, CORAL, lw=1.7)
    _arrow(ax, (0, 0), SIGMA[1] * U2, NAVY, lw=1.7)
    ax.text(*(SIGMA[0] * U1 + np.array([-0.25, 0.45])), r"$\sigma_1u_1$", fontsize=8.2,
            color=CORAL, fontweight="bold", ha="center")
    ax.text(*(SIGMA[1] * U2 + np.array([0.95, -0.35])), r"$\sigma_2u_2$", fontsize=8.2,
            color=NAVY, fontweight="bold", ha="left")
    ax.text(0, -7.75, r"$A(\mathrm{unit\ circle})$", ha="center", va="bottom", fontsize=7.6,
            color=GRAY)

    fig.text(0.5, 0.005,
             r"$Ax=U\Sigma V^\top x$:   right singular directions $v_i$ $\longrightarrow$ align $\longrightarrow$ stretch by $\sigma_i$ $\longrightarrow$ output axes $u_i$;   area scale $\sigma_1\sigma_2=15=|\det A|$",
             ha="center", va="bottom", fontsize=7.7, color=NAVY)
    save_figure(fig, "lesson05-geometry.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 3: PCA, exact collinearity versus a noisy cloud
# ---------------------------------------------------------------------------
def pca() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.86))
    lims = (-0.55, 3.65)

    def base(ax, X, pca_data, title):
        mean = pca_data["mean"]
        V = pca_data["evecs"]
        ax.scatter(X[:, 0], X[:, 1], s=34, color=NAVY, edgecolor="white", linewidth=0.6,
                   zorder=5, label="data")
        ax.plot([-0.3, 3.35], [-0.3, 3.35], color=LINE_GRAY, lw=0.9, ls="--", zorder=1,
                label="$y=x$")
        ax.scatter([mean[0]], [mean[1]], marker="D", s=26, color=AMBER, zorder=6,
                   label="mean")
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_title(title, fontsize=9.4)
        polish_axes(ax)

    # (a) Exactly collinear points: second eigenvalue zero.
    d = PCA_COLLINEAR
    mean, V = d["mean"], d["evecs"]
    base(ax_a, P_COLLINEAR, d, "(a) exact line: $\\lambda_2=0$")
    _arrow(ax_a, tuple(mean - 0.4 * V[:, 0]), tuple(mean + 1.45 * V[:, 0]), CORAL, lw=1.8)
    ax_a.text(*(mean + 1.45 * V[:, 0] + np.array([-0.62, 0.26])), r"PC1 ($v_1$)",
              fontsize=8.2, color=CORAL, fontweight="bold")
    _arrow(ax_a, mean, mean + 0.72 * V[:, 1], TEAL, lw=1.2, linestyle="--")
    ax_a.text(*(mean + 0.72 * V[:, 1] + np.array([0.08, -0.08])), r"$v_2$: $\lambda_2=0$",
              fontsize=7.6, color=TEAL, ha="left")
    ax_a.text(0.03, 0.96, "100% of variance on PC1\nrank-1 residual $=0$",
              transform=ax_a.transAxes, ha="left", va="top", fontsize=8.0, color=NAVY,
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=LINE_GRAY, lw=0.6))
    ax_a.legend(loc="lower right", fontsize=7.0, handlelength=1.2, borderaxespad=0.25)

    # (b) Noisy cloud: non-zero second eigenvalue, visible residuals.
    d = PCA_NOISY
    mean, V = d["mean"], d["evecs"]
    base(ax_b, P_NOISY, d, "(b) noisy line: $\\lambda_2>0$")
    # Projections onto PC1 and residual segments.
    scores1 = d["scores"][:, 0]
    for i, x in enumerate(P_NOISY):
        proj = mean + scores1[i] * V[:, 0]
        ax_b.plot([x[0], proj[0]], [x[1], proj[1]], color=CORAL, lw=1.2, ls="-", zorder=2)
        ax_b.scatter([proj[0]], [proj[1]], s=22, facecolor="white", edgecolor=CORAL, lw=1.1,
                     zorder=4)
    _arrow(ax_b, mean, mean + 1.38 * V[:, 0], CORAL, lw=1.8)
    _arrow(ax_b, mean, mean + 0.62 * V[:, 1], TEAL, lw=1.6)
    ax_b.text(*(mean + 1.38 * V[:, 0] + np.array([-0.42, 0.48])), r"PC1 ($v_1$)",
              fontsize=8.2, color=CORAL, fontweight="bold")
    ax_b.text(*(mean + 0.62 * V[:, 1] + np.array([-0.98, 0.10])), r"PC2 ($v_2$)",
              fontsize=7.8, color=TEAL, fontweight="bold")
    ax_b.text(0.03, 0.96, "PC1 98.4%, PC2 1.6%\nrank-1 rel. error 12.7%",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=8.0, color=NAVY,
              bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=LINE_GRAY, lw=0.6))

    save_figure(fig, "lesson05-pca.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 4: singular-value decay and retained energy
# ---------------------------------------------------------------------------
def spectrum() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.88))
    idx = np.arange(1, 65)
    series = [
        ("fast", SPECTRA["fast"], NAVY, "-", "fast decay", 1.8),
        ("power", SPECTRA["power"], TEAL, "-", r"power law $1/i$", 1.6),
        ("iso", SPECTRA["iso"], CORAL, "-", r"isotropic ($cQ$)", 1.5),
        ("gauss", SPECTRA["gauss"], GRAY, "--", "Gaussian i.i.d.", 1.2),
    ]
    for key, s, col, ls, label, lw in series:
        ax_a.semilogy(idx, s, color=col, ls=ls, lw=lw, label=label)
    ax_a.set_xlim(1, 64)
    ax_a.set_ylim(6e-5, 40)
    ax_a.set_xlabel("singular-value index $i$")
    ax_a.set_ylabel(r"singular value $\sigma_i$ (log scale)")
    ax_a.set_title("(a) the spectrum decides", fontsize=9.5)
    ax_a.legend(loc="lower left", fontsize=7.2, handlelength=1.5, borderaxespad=0.3,
                ncol=1, framealpha=0.92, facecolor="white", edgecolor="none")
    polish_axes(ax_a)

    for key, s, col, ls, label, lw in series:
        e = _energy(s)
        k95 = _k_for(e, 0.95)
        ax_b.plot(idx, e, color=col, ls=ls, lw=lw, label=f"{label}  ($k_{{95}}={k95}$)")
    ax_b.axhline(0.90, color=LINE_GRAY, ls=":", lw=0.9)
    ax_b.axhline(0.95, color=LINE_GRAY, ls=":", lw=0.9)
    ax_b.text(67.4, 0.902, "90%", ha="right", va="bottom", fontsize=7.2, color=GRAY)
    ax_b.text(67.4, 0.952, "95%", ha="right", va="bottom", fontsize=7.2, color=GRAY)
    ax_b.set_xlim(1, 68)
    ax_b.set_ylim(0, 1.04)
    ax_b.set_xlabel("retained rank $k$")
    ax_b.set_ylabel(r"retained energy $E_k$")
    ax_b.set_title("(b) rank needed for 95% energy", fontsize=9.5)
    ax_b.legend(loc="lower right", fontsize=6.9, handlelength=1.5, borderaxespad=0.25,
                labelspacing=0.25, framealpha=0.94, facecolor="white", edgecolor="none")
    polish_axes(ax_b)

    save_figure(fig, "lesson05-spectrum.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 5: Eckart--Young optimality and compression counts
# ---------------------------------------------------------------------------
def compression() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.92),
                                     gridspec_kw={"width_ratios": [1.02, 1.0]})
    exp = ERROR_EXP
    ks = exp["ks"]
    ax_a.fill_between(ks, exp["rand_min"], exp["rand_max"], color=LIGHT_BLUE, alpha=0.75,
                      label="random $k$-dim subspaces (60 draws, range)")
    ax_a.plot(ks, exp["rand_med"], color=GRAY, lw=1.1, ls="--", label="random median")
    ax_a.plot(ks, exp["ey"], color=STEEL, lw=2.1, marker="o", markersize=3.0,
              label=r"SVD $A_k$ (Eckart--Young)")
    ax_a.fill_between(ks, 0, exp["ey"], color=STEEL, alpha=0.12)
    ax_a.set_xlim(0.5, 16.5)
    ax_a.set_ylim(0, 1.04)
    ax_a.set_xticks([1, 2, 4, 6, 8, 10, 12, 16])
    ax_a.set_xlabel("rank $k$")
    ax_a.set_ylabel(r"relative error $\|A-A_k\|_F/\|A\|_F$")
    ax_a.set_title("(a) Eckart--Young is the lower envelope", fontsize=9.3)
    ax_a.text(8.4, 0.34, r"SVD: $0.72^k$" "\n" r"($k=8$: $7.2\%$)", fontsize=8.2, color=STEEL,
              fontweight="bold", ha="center", va="center")
    ax_a.annotate("", xy=(8.0, exp["ey"][7]), xytext=(8.4, 0.20),
                  arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=1.0))
    ax_a.legend(loc="upper left", fontsize=6.9, handlelength=1.5, borderaxespad=0.3,
                labelspacing=0.3, framealpha=0.94, facecolor="white", edgecolor="none")
    polish_axes(ax_a, grid_axis="y")

    rows = [
        ("$4096^2$ full", 16777216, NAVY, "16,777,216  (100%)"),
        ("$4096^2$ SVD $r=8$", 65544, STEEL, "65,544  (0.391%)"),
        ("$4096^2$ LoRA $r=8$", 65536, CORAL, "65,536  (0.391%)"),
        ("$768^2$ full", 589824, NAVY, "589,824  (100%)"),
        ("$768^2$ SVD $k=32$", 49184, TEAL, "49,184  (8.34%)"),
    ]
    ypos = np.arange(len(rows))[::-1]
    for y, (label, count, col, text) in zip(ypos, rows):
        ax_b.barh(y, count, height=0.55, color=col, alpha=0.88, edgecolor="white", lw=0.7)
        ax_b.text(count * 1.22, y, text, va="center", ha="left", fontsize=7.4, color=NAVY,
                  bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none",
                            alpha=0.86))
    ax_b.set_xscale("log")
    ax_b.set_xlim(3.0e4, 4.5e8)
    ax_b.set_xticks([1e5, 1e6, 1e7])
    ax_b.set_xticklabels(["100k", "1M", "10M"])
    ax_b.set_yticks(ypos, [r[0] for r in rows], fontsize=7.8)
    ax_b.set_xlabel("stored (SVD) or trainable (LoRA)\nscalars, log scale")
    ax_b.set_title("(b) storage counts", fontsize=9.5)
    ax_b.tick_params(axis="y", pad=1.5)
    ax_b.text(8.0e4, 3.38, r"$256\times$ fewer", fontsize=7.4, color=STEEL, fontweight="bold",
              ha="left")
    ax_b.text(6.0e4, 0.38, r"$12\times$ fewer", fontsize=7.4, color=TEAL, fontweight="bold",
              ha="left")
    polish_axes(ax_b, grid_axis="x")

    save_figure(fig, "lesson05-compression.pdf", OUTDIR)


def main() -> None:
    verify_numbers()
    geometry()
    pca()
    spectrum()
    compression()
    print("make_lesson05.py: 4 figures written; all numerical assertions passed.")


if __name__ == "__main__":
    main()
