"""Generate the deterministic vector figures for Lesson 13 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson13.py

Every plotted value is computed from the lesson's own formulas on a fixed grid;
the assertions below pin the numerical claims made in the text.
"""
from __future__ import annotations

import os
from pathlib import Path

# Keep Matplotlib's cache inside a writable temporary directory before import.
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
    LIGHT_AMBER,
    LIGHT_BLUE,
    LIGHT_RED,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    polish_axes,
    save_figure,
    use_style,
)

OUTDIR = Path(__file__).resolve().parent
DATA = np.array([2.0, 4.0, 4.0, 6.0])  # Gaussian example from v1 Exercise 2
SIGMOID = lambda x: 1.0 / (1.0 + np.exp(-x))


def _close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


def verify_key_values() -> None:
    """Assert the numerical claims printed in lesson-13-v2.tex."""
    # Bernoulli worked example: five trials 1,0,1,1,0 -> s = 3, f = 2.
    assert _close(0.6**3 * 0.4**2, 0.03456, 1e-12)
    ell_06 = 3 * np.log(0.6) + 2 * np.log(0.4)
    ell_05 = 5 * np.log(0.5)
    assert _close(ell_06, -3.365058335046282, 1e-9)
    assert _close(ell_05, -3.4657359027997265, 1e-9)
    assert _close(ell_06 - ell_05, 0.10067756775344439, 1e-9)
    assert _close(-ell_06 / 5, 0.6730116670092564, 1e-9)
    assert _close(-ell_05 / 5, 0.6931471805599453, 1e-9)

    # Categorical counts (5, 3, 2): corrected v1 value H = 1.029653, not 0.947.
    q = np.array([0.5, 0.3, 0.2])
    h_q = float(-(q * np.log(q)).sum())
    assert _close(h_q, 1.0296530140645737, 1e-9)
    assert _close(float(-(q * np.log(1 / 3)).sum()), np.log(3), 1e-12)
    assert _close(float(-(q * np.log([0.7, 0.2, 0.1])).sum()), 1.1216858642984056, 1e-9)

    # Gaussian example (2, 4, 4, 6): mean 4, MLE variance 2, unbiased 8/3.
    assert _close(DATA.mean(), 4.0, 1e-12)
    assert _close(((DATA - 4.0) ** 2).sum(), 8.0, 1e-12)
    assert _close(DATA.var(), 2.0, 1e-12)
    assert _close(DATA.var(ddof=1), 8 / 3, 1e-12)

    def gauss_nll(sig2: float) -> float:
        return 0.5 * np.log(2 * np.pi * sig2) + 1.0 / sig2

    assert _close(gauss_nll(1.0), 1.9189385332046727, 1e-9)
    assert _close(gauss_nll(2.0), 1.7655121234846454, 1e-9)
    assert _close(gauss_nll(4.0), 1.862085713764618, 1e-9)
    assert gauss_nll(2.0) < gauss_nll(4.0) < gauss_nll(1.0)
    s2 = np.linspace(0.35, 6.0, 20001)
    values = 0.5 * np.log(2 * np.pi * s2) + 1.0 / s2
    assert abs(s2[int(values.argmin())] - 2.0) < 5e-3

    # Uniform[0, theta] with (0.3, 0.9, 0.5): boundary MLE 0.9, downward bias.
    assert _close(np.log(0.9), -0.10536051565782628, 1e-12)
    assert _close(3 / 4 * 0.9, 0.675, 1e-12)
    assert _close(1 - (1 / 1.2) ** 3, 0.42129629629629617, 1e-12)

    # Loss shapes for y = 1 at p = 0.2 and 0.8.
    assert _close(-np.log(0.2), 1.6094379124341003, 1e-12)
    assert _close((1 - 0.2) ** 2, 0.64, 1e-12)
    assert _close(-np.log(0.8), 0.22314355131420976, 1e-12)
    assert _close((1 - 0.8) ** 2, 0.04, 1e-12)
    assert _close(8 / 27, 2 * (1 / 3) * (1 - 1 / 3) ** 2, 1e-12)

    # Calibration example: true p = sigmoid(z), model p = sigmoid(gamma z), z ~ U[-3,3].
    z = np.linspace(-3.0, 3.0, 6001)
    p_true = SIGMOID(z)
    cal = {}
    for gamma, name in ((1.0, "cal"), (2.0, "over"), (0.5, "under")):
        p_hat = SIGMOID(gamma * z)
        ce = float(np.mean(-(p_true * np.log(p_hat) + (1 - p_true) * np.log(1 - p_hat))))
        brier = float(np.mean(p_true * (1 - p_hat) ** 2 + (1 - p_true) * p_hat**2))
        cal[name] = (ce, brier)
    assert _close(cal["cal"][0], 0.466890849072068, 1e-9)
    assert _close(cal["cal"][1], 0.1508404305098042, 1e-9)
    assert _close(cal["over"][0], 0.5549698133309252, 1e-9)
    assert _close(cal["over"][1], 0.16227697955506684, 1e-9)
    assert _close(cal["under"][0], 0.511670888702274, 1e-9)
    assert _close(cal["under"][1], 0.16550944495146472, 1e-9)
    assert cal["cal"][0] < cal["under"][0] < cal["over"][0]
    assert cal["cal"][1] < cal["over"][1] < cal["under"][1]

    # Class imbalance: best constant predictor has NLL H(pi); feature-aware model is lower.
    assert _close(-(0.05 * np.log(0.05) + 0.95 * np.log(0.95)), 0.1985152433458726, 1e-9)
    sg = np.linspace(0.0, 1.0, 4001)
    for pi, expected in ((0.5, 0.5644767431952243), (0.05, 0.17543460103088207)):
        lo, hi = -20.0, 20.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if SIGMOID(mid + 4.0 * (sg - 0.5)).mean() < pi:
                lo = mid
            else:
                hi = mid
        a = 0.5 * (lo + hi)
        pt = SIGMOID(a + 4.0 * (sg - 0.5))
        h_cond = float(np.mean(-(pt * np.log(pt) + (1 - pt) * np.log(1 - pt))))
        assert _close(h_cond, expected, 1e-6), (pi, h_cond, expected)

    # Calibration gap: KL(Bern(0.6) || Bern(0.9)) = 0.3112387 nats.
    kl = 0.6 * np.log(0.6 / 0.9) + 0.4 * np.log(0.4 / 0.1)
    assert _close(kl, 0.31123867958305756, 1e-9)


def _save(fig, filename: str) -> None:
    path = save_figure(fig, filename, OUTDIR)
    assert path.exists(), path


# ---------------------------------------------------------------------------
# Figure 1: the target-space -> distribution -> NLL family
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.5))
    plt.rcParams["axes.titlesize"] = 9.8

    # (a) Bernoulli
    ax = axes[0, 0]
    p = np.linspace(0.035, 0.995, 500)
    ax.fill_between(p, 0, -np.log(p), color=LIGHT_BLUE, alpha=0.55)
    ax.plot(p, -np.log(p), color=STEEL, lw=2.0, label=r"$y=1:\ -\ln p$")
    ax.plot(p, -np.log(1 - p), color=CORAL, lw=2.0, label=r"$y=0:\ -\ln(1-p)$")
    p0 = 0.6
    ax.plot([p0, p0], [-np.log(p0), -np.log(1 - p0)], color=LINE_GRAY, ls=":", lw=0.9)
    ax.plot([p0], [-np.log(p0)], "o", color=STEEL, ms=4.6, zorder=5)
    ax.plot([p0], [-np.log(1 - p0)], "o", color=CORAL, ms=4.6, zorder=5)
    ax.annotate(r"$p=0.6$", xy=(p0, 1.45), xytext=(0.70, 2.55), fontsize=7.8, color=NAVY,
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3.6)
    ax.set_xlabel(r"predicted probability $p=P(y=1\mid x)$", fontsize=8.6)
    ax.set_ylabel("NLL (nats)", fontsize=8.6)
    ax.set_title(r"(a) Bernoulli: target $y\in\{0,1\}$", fontsize=9.6)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, handlelength=1.4,
              columnspacing=0.9, borderaxespad=0.1)
    polish_axes(ax)

    # (b) Categorical
    ax = axes[0, 1]
    probs = np.array([0.05, 0.70, 0.15, 0.07, 0.03])
    true_idx = 1
    cols = [LIGHT_BLUE if i != true_idx else CORAL for i in range(len(probs))]
    x = np.arange(len(probs))
    ax.bar(x, probs, width=0.60, color=cols, edgecolor=NAVY, linewidth=0.8, zorder=3)
    for i, v in enumerate(probs):
        ax.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6,
                color=NAVY, fontweight="bold" if i == true_idx else "normal")
    ax.set_xticks(x, [r"$1$", r"$2$", r"$3$", r"$4$", r"$5$"], fontsize=8.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"class $k$ ($K=5$)", fontsize=8.6)
    ax.set_ylabel(r"predicted $p_k$", fontsize=8.6)
    ax.set_title(r"(b) Categorical: target $y\in\{1,\dots,K\}$", fontsize=9.6)
    ax.annotate("true class $y=2$\nonly $p_2$ enters", xy=(1.34, 0.68), xytext=(1.72, 0.69),
                fontsize=7.5, color=CORAL, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9))
    ax.text(0.03, 0.94, r"$L=-\ln p_y=-\ln 0.70=0.357$", transform=ax.transAxes,
            fontsize=7.6, color=NAVY, bbox=dict(boxstyle="round,pad=0.22", facecolor=SOFT_BLUE,
                                                edgecolor=LINE_GRAY, lw=0.6))
    polish_axes(ax, grid_axis="y")

    # (c) Gaussian
    ax = axes[1, 0]
    r = np.linspace(-3, 3, 500)
    for sig, col, lab in ((0.5, CORAL, r"$\sigma=0.5$"), (1.0, STEEL, r"$\sigma=1$"),
                          (2.0, AMBER, r"$\sigma=2$")):
        nll = 0.5 * np.log(2 * np.pi * sig**2) + r**2 / (2 * sig**2)
        ax.plot(r, nll, color=col, lw=1.9, label=lab)
        ax.plot([0], [0.5 * np.log(2 * np.pi * sig**2)], "o", color=col, ms=3.6, zorder=5)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-1.0, 7.0)
    ax.set_xlabel(r"residual $r=y-\hat y$", fontsize=8.6)
    ax.set_ylabel("per-example NLL (nats)", fontsize=8.6)
    ax.set_title(r"(c) Gaussian: target $y\in\mathbb{R}$, fixed $\sigma$", fontsize=9.6)
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, handlelength=1.3,
              columnspacing=0.8, borderaxespad=0.1)
    ax.text(-2.88, 0.35, r"$L=\frac{1}{2}\ln(2\pi\sigma^2)+\frac{r^2}{2\sigma^2}$",
            fontsize=7.8, color=NAVY, bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                                                edgecolor="none", alpha=0.88))
    polish_axes(ax)

    # (d) Uniform
    ax = axes[1, 1]
    m = 0.9
    theta = np.linspace(0.2, 2.0, 500)
    ax.axvspan(0.2, m, color=LIGHT_RED, alpha=0.65, zorder=0)
    ax.plot(theta[theta >= m], np.log(theta[theta >= m]), color=STEEL, lw=2.0, zorder=3)
    ax.axvline(m, color=CORAL, ls="--", lw=1.1, zorder=2)
    ax.plot([m], [np.log(m)], "o", color=CORAL, ms=5.2, zorder=5)
    ax.axhline(0, color=LINE_GRAY, ls=":", lw=0.8)
    ax.annotate(r"$\hat\theta=\max_i x_i=0.9$", xy=(m, np.log(m)), xytext=(1.12, -0.20),
                fontsize=7.8, color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9))
    ax.text(1.04, 0.77, r"NLL per example $=\ln\theta$", fontsize=7.8, color=NAVY)
    ax.text(0.55, 0.58, "infeasible\n$\\theta<\\max_i x_i$", ha="center", va="center",
            fontsize=7.4, color="#8A3B36", fontweight="bold")
    ax.set_xlim(0.2, 2.0)
    ax.set_ylim(-0.38, 1.05)
    ax.set_xlabel(r"upper bound $\theta$", fontsize=8.6)
    ax.set_ylabel("NLL per example (nats)", fontsize=8.6)
    ax.set_title(r"(d) Uniform$[0,\theta]$: target $y\in[0,\theta]$", fontsize=9.6)
    polish_axes(ax)

    _save(fig, "lesson13-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: annotated procedure for the Bernoulli worked example
# ---------------------------------------------------------------------------
def procedure() -> None:
    use_style()
    fig = plt.figure(figsize=(7.1, 3.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.66])

    # (a) Likelihood curve
    ax = fig.add_subplot(gs[0, 0])
    p = np.linspace(0.012, 0.988, 600)
    lik = p**3 * (1 - p) ** 2
    ax.plot(p, lik, color=STEEL, lw=2.0, zorder=3)
    ax.fill_between(p, 0, lik, color=LIGHT_BLUE, alpha=0.5, zorder=1)
    ax.axvline(0.6, color=LINE_GRAY, ls=":", lw=0.9)
    ax.plot([0.6], [0.03456], "o", color=CORAL, ms=5.2, zorder=5)
    ax.plot([0.5], [0.03125], "o", color=NAVY, ms=4.2, zorder=5)
    ax.annotate(r"$\hat p=0.6$: $L=0.03456$", xy=(0.6, 0.03456), xytext=(0.63, 0.0375),
                fontsize=7.5, color=CORAL, fontweight="bold")
    ax.annotate(r"$p=0.5$: $L=0.03125$", xy=(0.5, 0.03125), xytext=(0.13, 0.0392),
                fontsize=7.4, color=NAVY,
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.045)
    ax.set_xlabel(r"success probability $p$", fontsize=8.4)
    ax.set_ylabel(r"$L(p)=p^3(1-p)^2$", fontsize=8.4)
    ax.set_title(r"(a) Likelihood peaks at the observed frequency", fontsize=9.2)
    polish_axes(ax)

    # (b) Mean NLL curve
    ax = fig.add_subplot(gs[0, 1])
    p = np.linspace(0.03, 0.97, 500)
    nll = -(0.6 * np.log(p) + 0.4 * np.log(1 - p))
    ax.plot(p, nll, color=NAVY, lw=2.0, zorder=3)
    ax.axhline(0.673011667, color=LINE_GRAY, ls=":", lw=0.8)
    ax.axvline(0.6, color=LINE_GRAY, ls=":", lw=0.8)
    ax.plot([0.6], [0.673011667], "o", color=CORAL, ms=5.2, zorder=5)
    ax.plot([0.5], [np.log(2)], "o", color=NAVY, ms=4.2, zorder=5)
    ax.annotate(r"$0.673012$", xy=(0.6, 0.6730), xytext=(0.64, 0.70),
                fontsize=7.8, color=CORAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none",
                          alpha=0.85))
    ax.annotate(r"$0.693147$", xy=(0.5, np.log(2)), xytext=(0.33, 0.78),
                fontsize=7.8, color=NAVY,
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.7),
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none",
                          alpha=0.85))
    ax.text(0.30, 1.82, r"$\Delta=0.02014$ per trial", fontsize=7.5, color=GRAY)
    ax.text(0.30, 1.69, r"($0.10068$ nats over 5 trials)", fontsize=7.2, color=GRAY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.64, 2.05)
    ax.set_xlabel(r"success probability $p$", fontsize=8.4)
    ax.set_ylabel(r"mean NLL $=-\ell(p)/5$ (nats)", fontsize=8.4)
    ax.set_title(r"(b) Mean NLL is minimised at $\hat p=0.6$", fontsize=9.2)
    polish_axes(ax)

    # Bottom: five-stage flow
    axf = fig.add_subplot(gs[1, :])
    axf.set_xlim(0, 100)
    axf.set_ylim(0, 100)
    axf.axis("off")
    boxes = [
        ("Data", ["five trials", r"$s=3,\ f=2$"], SOFT_BLUE, STEEL),
        ("Likelihood", [r"$L(p)=p^3(1-p)^2$", r"$L(0.6)=0.03456$"], SOFT_BLUE, STEEL),
        ("Log-likelihood", [r"$\ell=3\ln p+2\ln(1-p)$", r"$\ell(0.6)=-3.365058$"], SOFT_BLUE, STEEL),
        ("Score equation", [r"$3/p-2/(1-p)=0$", r"$\hat p=3/5=0.6$"], LIGHT_BLUE, BLUE),
        ("Mean NLL", [r"$-\ell(0.6)/5$", r"$=0.673012$ nats"], AMBER_FILL, AMBER),
    ]
    w, y0, h = 17.4, 14.0, 68.0
    gap = (100 - 5 * w) / 4
    labels = [r"$\times$", r"$\ln$", r"$\frac{d}{dp}$", r"$-\frac{1}{5}$"]
    for i, (heading, lines, fc, ec) in enumerate(boxes):
        x0 = i * (w + gap)
        axf.add_patch(FancyBboxPatch((x0, y0), w, h,
                                     boxstyle="round,pad=0.0,rounding_size=1.6",
                                     linewidth=1.0, edgecolor=ec, facecolor=fc, zorder=2))
        axf.text(x0 + w / 2, y0 + h - 12.0, heading, ha="center", va="center",
                 fontsize=7.7, fontweight="bold", color=NAVY, zorder=3)
        axf.text(x0 + w / 2, y0 + h - 30.0, lines[0], ha="center", va="center",
                 fontsize=7.5, color=NAVY, zorder=3)
        axf.text(x0 + w / 2, y0 + h - 46.0, lines[1], ha="center", va="center",
                 fontsize=7.5, color=NAVY, zorder=3,
                 fontweight=("bold" if i in (3, 4) else "normal"))
        if i < 4:
            axf.add_patch(FancyArrowPatch((x0 + w + 0.1, y0 + h / 2),
                                          (x0 + w + gap - 0.1, y0 + h / 2),
                                          arrowstyle="-|>", mutation_scale=8.5,
                                          linewidth=1.1, color=GRAY, zorder=1))
            axf.text(x0 + w + gap / 2, y0 + h + 5.0, labels[i], ha="center", va="bottom",
                     fontsize=7.0, color=GRAY)

    _save(fig, "lesson13-procedure.pdf")


# ---------------------------------------------------------------------------
# Figure 3: Gaussian example with a learned variance
# ---------------------------------------------------------------------------
def gaussian() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    y = np.linspace(-1.0, 9.0, 500)
    for sig, col, lab in ((0.7, BLUE, r"$\sigma=0.7$"), (np.sqrt(2), STEEL, r"$\sigma=\sqrt{2}$"),
                          (2.0, GRAY, r"$\sigma=2$")):
        dens = np.exp(-0.5 * ((y - 4.0) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        ax_a.plot(y, dens, color=col, lw=1.9, label=lab)
    for xi in (2.0, 4.0, 4.0, 6.0):
        ax_a.plot([xi], [0.012], "|", color=CORAL, ms=8, mew=1.2)
    ax_a.text(0.03, 0.90, r"data: $2,4,4,6$; $\bar y=4$", transform=ax_a.transAxes,
              fontsize=7.8, color=NAVY)
    ax_a.set_xlim(-1, 9)
    ax_a.set_ylim(0, 0.64)
    ax_a.set_xlabel(r"observed value $y$", fontsize=8.8)
    ax_a.set_ylabel("density", fontsize=8.8)
    ax_a.set_title(r"(a) Gaussian densities centred at $\bar y=4$", fontsize=9.6)
    ax_a.legend(loc="upper right", fontsize=7.5, handlelength=1.4)
    polish_axes(ax_a)

    s2 = np.linspace(0.4, 6.0, 600)
    prof = 0.5 * np.log(2 * np.pi * s2) + 1.0 / s2
    ax_b.plot(s2, prof, color=NAVY, lw=2.0, zorder=3)
    ax_b.axvspan(2.0, 6.0, color=LIGHT_AMBER, alpha=0.55, zorder=0)
    ax_b.axhline(1.7655121234846454, color=LINE_GRAY, ls=":", lw=0.8)
    ax_b.axvline(2.0, color=CORAL, ls="--", lw=1.0)
    pts = [(1.0, 1.9189385332046727, r"$\sigma^2=1$: 1.9189", (1.10, 2.10), "left"),
           (2.0, 1.7655121234846454, r"$\hat\sigma^2=2$: 1.7655", (2.16, 1.65), "left"),
           (4.0, 1.862085713764618, r"$\sigma^2=4$: 1.8621", (4.36, 2.02), "left")]
    for s2p, val, label, xytext, ha in pts:
        ax_b.plot([s2p], [val], "o", color=CORAL, ms=4.8, zorder=5)
        ax_b.annotate(label, xy=(s2p, val), xytext=xytext,
                      fontsize=7.4, color=NAVY, ha=ha)
    ax_b.text(3.7, 2.70, "inflating past $\\hat\\sigma^2=2$\nraises NLL as $\\ln\\sigma^2$ grows",
              fontsize=7.5, color="#8A5A1A")
    ax_b.set_xlim(0.4, 6.0)
    ax_b.set_ylim(1.58, 2.92)
    ax_b.set_xlabel(r"noise variance $\sigma^2$", fontsize=8.8)
    ax_b.set_ylabel("NLL per example (nats)", fontsize=8.8)
    ax_b.set_title(r"(b) Profile NLL with $\mu=4$ and $s^2_{\rm MLE}=2$", fontsize=9.6)
    polish_axes(ax_b)

    _save(fig, "lesson13-gaussian.pdf")


# ---------------------------------------------------------------------------
# Figure 4: calibration and class imbalance
# ---------------------------------------------------------------------------
def _conditional_entropy(pi: float, sgrid: np.ndarray, b: float = 4.0) -> tuple[float, float]:
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if SIGMOID(mid + b * (sgrid - 0.5)).mean() < pi:
            lo = mid
        else:
            hi = mid
    a = 0.5 * (lo + hi)
    pt = SIGMOID(a + b * (sgrid - 0.5))
    h = float(np.mean(-(pt * np.log(pt) + (1 - pt) * np.log(1 - pt))))
    return a, h


def calibration() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.05))

    # (a) Reliability diagram from quantile bins.
    z = np.linspace(-3.0, 3.0, 6001)
    p_true = SIGMOID(z)
    styles = [("cal", 1.0, STEEL, "o", r"calibrated ($\gamma=1$)"),
              ("over", 2.0, CORAL, "s", r"overconfident ($\gamma=2$)"),
              ("under", 0.5, AMBER, "^", r"underconfident ($\gamma=0.5$)")]
    for name, gamma, col, marker, lab in styles:
        p_hat = SIGMOID(gamma * z)
        order = np.argsort(p_hat)
        bins = np.array_split(order, 10)
        xs = [p_hat[b].mean() for b in bins]
        ys = [p_true[b].mean() for b in bins]
        ax_a.plot(xs, ys, color=col, marker=marker, ms=4.0, lw=1.6, label=lab, zorder=4)
    ax_a.plot([0, 1], [0, 1], color=LINE_GRAY, ls="--", lw=0.9, zorder=1)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.set_xlabel(r"predicted probability $\hat p$", fontsize=8.8)
    ax_a.set_ylabel(r"observed frequency in bin", fontsize=8.8)
    ax_a.set_title(r"(a) Reliability diagram (decile bins)", fontsize=9.6)
    ax_a.legend(loc="upper left", fontsize=7.1, handlelength=1.4, borderaxespad=0.2)
    ax_a.text(0.975, 0.045,
              "NLL / Brier\ncal: 0.4669 / 0.1508\nover: 0.5550 / 0.1623\nunder: 0.5117 / 0.1655",
              transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.5, color=NAVY,
              linespacing=1.28,
              bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=LINE_GRAY, lw=0.6))
    polish_axes(ax_a)

    # (b) Imbalanced prevalence: marginal entropy floor vs feature-aware NLL.
    sgrid = np.linspace(0.0, 1.0, 4001)
    pis = np.geomspace(0.02, 0.5, 140)
    h_marg = -(pis * np.log(pis) + (1 - pis) * np.log(1 - pis))
    h_cond = np.array([_conditional_entropy(pi, sgrid)[1] for pi in pis])
    ax_b.plot(pis, h_marg, color=NAVY, lw=2.0, label=r"best constant: $H(\pi)$", zorder=4)
    ax_b.plot(pis, h_cond, color=CORAL, lw=2.0,
              label=r"feature-aware: $\mathbb{E}[H(p_{\rm true})]$", zorder=4)
    ax_b.fill_between(pis, h_cond, h_marg, color=LIGHT_BLUE, alpha=0.55, zorder=1)
    for pi0, y0, lab, col in ((0.5, np.log(2), "0.6931", NAVY),
                              (0.5, 0.5644767431952243, "0.5645", CORAL),
                              (0.05, 0.1985152433458726, "0.1985", NAVY),
                              (0.05, 0.17543460103088207, "0.1754", CORAL)):
        ax_b.plot([pi0], [y0], "o", color=col, ms=3.6, zorder=5)
        if pi0 == 0.5:
            tx, ty, ha = pi0 * 0.95, y0 + (0.034 if y0 > 0.6 else 0.022), "right"
        else:
            tx, ty, ha = pi0 * 1.05, y0 + (0.034 if y0 > 0.19 else -0.058), "left"
        ax_b.text(tx, ty, lab, fontsize=7.0, color=col, ha=ha,
                  bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none",
                            alpha=0.82))
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.02, 0.5)
    ax_b.set_ylim(0.0, 0.75)
    ax_b.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax_b.set_xlabel(r"positive-class prevalence $\pi$", fontsize=8.8)
    ax_b.set_ylabel("entropy / NLL (nats per example)", fontsize=8.8)
    ax_b.set_title(r"(b) Class imbalance and the entropy floor", fontsize=9.6)
    ax_b.legend(loc="upper left", fontsize=7.0, handlelength=1.4, borderaxespad=0.2)
    polish_axes(ax_b, grid_axis="both")

    _save(fig, "lesson13-calibration.pdf")


def main() -> None:
    verify_key_values()
    conceptual()
    procedure()
    gaussian()
    calibration()
    print("Lesson 13 v2: key values verified; 4 figures written.")


if __name__ == "__main__":
    main()
