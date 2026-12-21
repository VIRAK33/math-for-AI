"""Generate the deterministic vector figures for Lesson 17 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson17.py
"""
from __future__ import annotations

from pathlib import Path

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
    save_figure,
    use_style,
    polish_axes,
)

OUTDIR = Path(__file__).resolve().parent


def _save(fig, filename: str) -> None:
    """Save a vector PDF without timestamps so reruns are byte-identical."""
    fig.savefig(
        OUTDIR / filename,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Creator": "Math for AI v2 make_lesson17.py", "CreationDate": None, "ModDate": None},
    )


# ---------------------------------------------------------------------------
# Figure 1: probability versus likelihood
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # (a) Probability: fix theta, vary the outcome.
    probs = [0.5, 0.3, 0.2]
    colours = [STEEL, CORAL, STEEL]
    alphas = [0.55, 1.0, 0.55]
    x = np.arange(3)
    for xi, pi, ci, ai in zip(x, probs, colours, alphas):
        ax_a.bar(xi, pi, width=0.62, color=ci, alpha=ai, edgecolor=NAVY, linewidth=0.9)
        ax_a.text(xi, pi + 0.035, f"{pi:.2f}", ha="center", va="bottom", color=NAVY,
                  fontsize=9, fontweight="bold")
    ax_a.set_xticks(x, ["class 1", "class 2\n(observed)", "class 3"])
    ax_a.set_ylim(0, 1.16)
    ax_a.set_xlim(-0.6, 2.6)
    ax_a.set_ylabel(r"probability $p_\theta(y=k)$")
    ax_a.set_title("(a) Probability: fix $\\theta$, vary the outcome", fontsize=10)
    ax_a.axhline(1.0, color=LINE_GRAY, linestyle=":", linewidth=0.9)
    ax_a.text(2.5, 1.025, "sum = 1", ha="right", va="bottom", color=GRAY, fontsize=8.5)
    ax_a.annotate("observed outcome", xy=(1, 0.30), xytext=(1.0, 0.72),
                  ha="center", color=CORAL, fontsize=8.5, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.0,
                                  shrinkA=0, shrinkB=2))
    polish_axes(ax_a, grid_axis="y")

    # (b) Likelihood: fix the data, vary theta.
    theta = np.linspace(0.002, 0.998, 600)
    lik = theta**7 * (1.0 - theta) ** 3
    scaled = lik * 1e3
    ax_b.plot(theta, scaled, color=NAVY, linewidth=2.0, zorder=4)
    ax_b.fill_between(theta, 0, scaled, color=LIGHT_BLUE, alpha=0.65, zorder=1)
    peak = 0.7
    peak_y = peak**7 * (1 - peak) ** 3 * 1e3
    ax_b.axvline(peak, color=CORAL, linestyle="--", linewidth=0.9, zorder=2)
    ax_b.plot([peak], [peak_y], "o", color=CORAL, markersize=5.5, zorder=5)
    ax_b.annotate(r"MLE $\hat\theta=7/10=0.7$", xy=(peak, peak_y),
                  xytext=(0.755, 1.55), fontsize=8.5, color=CORAL, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.0,
                                  shrinkA=0, shrinkB=3))
    ax_b.text(0.035, 2.28, "data: 7 heads in 10 tosses\n" r"$L(\theta)\propto\theta^7(1-\theta)^3$",
              fontsize=8.5, color=NAVY, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.88))
    ax_b.text(0.60, 0.18, "area $=1/1320\\neq 1$:\nnot a density over $\\theta$",
              fontsize=8.0, color=GRAY, ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9))
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 2.58)
    ax_b.set_xlabel(r"parameter $\theta$ (probability of heads)")
    ax_b.set_ylabel(r"likelihood $L(\theta)\;\;[\times 10^{-3}]$")
    ax_b.set_title(r"(b) Likelihood: fix the data, vary $\theta$", fontsize=10)
    polish_axes(ax_b, grid_axis="both")

    _save(fig, "lesson17-conceptual.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: procedure for the worked example
# ---------------------------------------------------------------------------
def procedure() -> None:
    use_style()
    fig = plt.figure(figsize=(7.0, 3.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(37, 98)
    ax.axis("off")

    boxes = [
        (0.5, LIGHT_BLUE, STEEL, r"1 $\cdot$ Data",
         ["independent labels", r"$p_y=(0.9,\;0.6,\;0.2)$", r"one-hot $y_i$"]),
        (25.8, SOFT_BLUE, STEEL, r"2 $\cdot$ Likelihood",
         ["multiply terms", r"$0.9\times0.6\times0.2$", r"$=0.108$"]),
        (51.1, LIGHT_GREEN, TEAL, r"3 $\cdot$ Log-likelihood",
         ["take logs (monotone)", r"$-0.105-0.511$", r"$-1.609$", r"$=-2.2256$ nats"]),
        (76.4, AMBER_FILL, AMBER, r"4 $\cdot$ Loss",
         ["negate, average", r"$\bar L=-\ell/3$", r"$=0.7419$ nats", r"gradient: $p_i-y_i$"]),
    ]
    w, y0, h = 23.0, 42, 48
    for x0, fc, ec, heading, lines in boxes:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                    boxstyle="round,pad=0.0,rounding_size=1.5",
                                    linewidth=1.15, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(x0 + w / 2, y0 + h - 7.0, heading, ha="center", va="center",
                fontsize=8.8, fontweight="bold", color=NAVY, zorder=3)
        n_lines = len(lines)
        first_y = y0 + h - (16.5 if n_lines == 3 else 16.0)
        step = 8.8 if n_lines == 3 else 8.0
        sizes = {3: (7.3, 8.0, 8.5), 4: (7.2, 8.2, 8.2, 8.5)}[n_lines]
        for k, line in enumerate(lines):
            ax.text(x0 + w / 2, first_y - k * step, line, ha="center", va="center",
                    fontsize=sizes[k], color=NAVY, zorder=3,
                    fontweight=("bold" if ("=" in line) else "normal"))

    next_lefts = (25.8, 51.1, 76.4)
    labels = ("product", "take ln", r"$\times(-1/n)$")
    for x0, nx, label in zip((0.5, 25.8, 51.1), next_lefts, labels):
        ax.add_patch(FancyArrowPatch((x0 + w + 0.08, y0 + h / 2), (nx - 0.08, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=10,
                                     linewidth=1.4, color=GRAY, zorder=1))
        ax.text((x0 + w + nx) / 2, y0 + h + 3.0, label, ha="center", va="bottom", fontsize=7.4,
                color=GRAY, style="italic")

    # Lower panel: additive per-example penalties.
    axb = fig.add_subplot(gs[1])
    labels = ["example 1  ($p=0.9$)", "example 2  ($p=0.6$)", "example 3  ($p=0.2$)"]
    nll = np.array([0.10536052, 0.51082562, 1.60943791])
    shares = nll / nll.sum()
    ypos = np.arange(3)[::-1]
    cols = [STEEL, BLUE, CORAL]
    axb.barh(ypos, nll, height=0.56, color=cols, alpha=0.88, edgecolor=NAVY, linewidth=0.7)
    for y, value, share in zip(ypos, nll, shares):
        axb.text(value + 0.035, y, f"{value:.4f}  ({share * 100:.1f}%)",
                 va="center", ha="left", color=NAVY, fontsize=8.4,
                 bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none"))
    axb.axvline(nll.mean(), color=NAVY, linestyle="--", linewidth=0.9)
    axb.text(nll.mean() + 0.03, 2.40, f"mean = {nll.mean():.4f}", color=NAVY,
             fontsize=8.0, va="center", ha="left")
    axb.set_yticks(ypos, labels, fontsize=8.4)
    axb.set_xlim(0, 2.15)
    axb.set_ylim(-0.55, 2.65)
    axb.set_xlabel(r"per-example NLL $-\ln p_i$ (nats)", fontsize=9)
    axb.set_title(r"Each example adds its own penalty; the total is $\sum_i(-\ln p_i)=2.2256$ nats",
                  fontsize=9.4, loc="left", pad=6)
    axb.tick_params(axis="x", labelsize=8)
    polish_axes(axb, grid_axis="x")

    _save(fig, "lesson17-procedure.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: NLL curve and true-class gradient
# ---------------------------------------------------------------------------
def nll_curves() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    p = np.linspace(0.02, 1.0, 600)
    ax_a.plot(p, -np.log(p), color=NAVY, linewidth=2.0, zorder=3)
    ax_a.axhline(np.log(3), color=LINE_GRAY, linestyle="--", linewidth=0.9, zorder=1)
    ax_a.text(0.985, np.log(3) + 0.06, r"uniform 3-class baseline $\ln 3=1.099$",
              ha="right", va="bottom", fontsize=7.8, color=GRAY)
    pts = [(0.9, 0.10536052), (0.6, 0.51082562), (0.2, 1.60943791)]
    for px, py in pts:
        ax_a.plot([px], [py], "o", color=CORAL, markersize=5.4, zorder=5)
    ax_a.text(0.985, 3.19,
              "worked example\n$p=0.9:\\ 0.1054$\n$p=0.6:\\ 0.5108$\n$p=0.2:\\ 1.6094$",
              ha="right", va="top", fontsize=8.0, color=CORAL, linespacing=1.3)
    ax_a.set_xlim(0, 1.0)
    ax_a.set_ylim(0, 3.25)
    ax_a.set_xlabel(r"probability assigned to the true class, $p$")
    ax_a.set_ylabel(r"NLL $-\ln p$ (nats)")
    ax_a.set_title(r"(a) Penalty $-\ln p$ for one example", fontsize=9.7)
    polish_axes(ax_a)

    q = np.linspace(0.0, 1.0, 500)
    ax_b.plot(q, q - 1.0, color=NAVY, linewidth=2.0, zorder=3)
    ax_b.axhline(-1.0, color=LINE_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax_b.axhline(0.0, color=LINE_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    for px, py in [(0.9, -0.1), (0.6, -0.4), (0.2, -0.8)]:
        ax_b.plot([px], [py], "o", color=CORAL, markersize=5.2, zorder=5)
    ax_b.text(0.035, -0.04, "confidently wrong\n$p\\rightarrow 0$: gradient $\\rightarrow -1$",
              ha="left", va="top", fontsize=8.3, color=GRAY)
    ax_b.text(0.975, -0.98, "confidently correct\n$p\\rightarrow 1$: gradient $\\rightarrow 0$",
              ha="right", va="bottom", fontsize=8.3, color=GRAY)
    ax_b.set_xlim(0, 1.0)
    ax_b.set_ylim(-1.08, 0.10)
    ax_b.set_xlabel(r"true-class probability $p$, with one-hot $y=1$")
    ax_b.set_ylabel(r"$\partial L/\partial z_{\mathrm{true}}=p-1$")
    ax_b.set_title(r"(b) True-class logit gradient $p-1$", fontsize=9.7)
    polish_axes(ax_b)

    _save(fig, "lesson17-nll-curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: cross-entropy = entropy + KL, stacked bars
# ---------------------------------------------------------------------------
def decomposition() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.95),
                                     gridspec_kw={"width_ratios": [1.0, 1.0]})

    def stacked(ax, labels, entropies, kls, ylim, total_fmt="{:.3f}", title="",
                legend=False, segment_fs=7.6):
        x = np.arange(len(labels))
        entropies = np.asarray(entropies, float)
        kls = np.asarray(kls, float)
        ax.bar(x, entropies, width=0.60, color=STEEL, edgecolor="white", linewidth=0.8,
               label=r"$H(q)$ (fixed by labels)")
        ax.bar(x, kls, width=0.60, bottom=entropies, color=CORAL, edgecolor="white",
               linewidth=0.8, label=r"$\mathrm{KL}(q\Vert p)$ (model mismatch)")
        for xi, e, k in zip(x, entropies, kls):
            total = e + k
            ax.text(xi, total + ylim[1] * 0.018, total_fmt.format(total), ha="center",
                    va="bottom", color=NAVY, fontsize=8.8, fontweight="bold")
            if k > 0.02:
                ax.text(xi, e + k / 2, f"{k:.3f}", ha="center", va="center",
                        color="white", fontsize=segment_fs, fontweight="bold")
        ax.set_xticks(x, labels, fontsize=8.0)
        ax.set_ylim(0, ylim[1])
        ax.set_title(title, fontsize=9.7)
        polish_axes(ax, grid_axis="y")
        if legend:
            ax.legend(loc="upper left", fontsize=7.8, handlelength=1.3, borderaxespad=0.2)

    # (a) Balanced 50/50 labels, target q = (0.5, 0.5).
    h2 = np.log(2)
    models_a = [(0.5, 0.5), (0.9, 0.1), (0.99, 0.01)]
    kls_a = []
    for p in models_a:
        q = (0.5, 0.5)
        kls_a.append(sum(qk * np.log(qk / pk) for qk, pk in zip(q, p)))
    stacked(ax_a,
            ["(0.5, 0.5)\ncalibrated", "(0.9, 0.1)\noverconfident", "(0.99, 0.01)\nvery overconfident"],
            [h2] * 3, kls_a, (0, 2.95),
            title=r"(a) Balanced labels: floor $H(q)=\ln 2=0.693$",
            legend=True)
    ax_a.set_ylabel("cross-entropy (nats)")

    # (b) Empirical labels (5, 3, 2).
    qhat = np.array([0.5, 0.3, 0.2])
    hq = float(-(qhat * np.log(qhat)).sum())
    models_b = [np.array([1 / 3, 1 / 3, 1 / 3]),
                np.array([0.5, 0.3, 0.2]),
                np.array([0.7, 0.2, 0.1])]
    kls_b = [float((qhat * np.log(qhat / p)).sum()) for p in models_b]
    stacked(ax_b,
            ["uniform\n(1/3, 1/3, 1/3)", "empirical\n(0.5, 0.3, 0.2)", "skewed\n(0.7, 0.2, 0.1)"],
            [hq] * 3, kls_b, (0, 1.45),
            title=r"(b) Empirical labels (5, 3, 2): floor $H(\hat q)=1.030$")
    ax_b.set_ylabel("cross-entropy (nats)")

    _save(fig, "lesson17-decomposition.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: label smoothing floors and the confidence cap
# ---------------------------------------------------------------------------
def smoothing() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # (a) Inclusive smoothing floor H(q_eps).
    eps = np.linspace(1e-6, 1.0, 401)
    for K, col in ((5, BLUE), (10, CORAL), (65, TEAL)):
        q_true = 1.0 - eps + eps / K
        q_other = eps / K
        floor = -(q_true * np.log(q_true) + (K - 1) * q_other * np.log(q_other))
        ax_a.plot(eps, floor, color=col, linewidth=1.9, label=f"$K={K}$")
    for K, col, dy in ((5, BLUE, 0.16), (10, CORAL, -0.30)):
        e = 0.1
        qt = 1 - e + e / K
        h = -(qt * np.log(qt) + (K - 1) * (e / K) * np.log(e / K))
        ax_a.plot([e], [h], "o", color=col, markersize=5.0, zorder=5)
        label = f"$K={K}$: {h:.3f}"
        if K == 5:
            ax_a.annotate(label, xy=(e, h), xytext=(0.27, 0.20),
                          fontsize=8.0, color=col, fontweight="bold",
                          arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
        else:
            ax_a.annotate(label, xy=(e, h), xytext=(0.28, 0.68),
                          fontsize=8.0, color=col, fontweight="bold",
                          arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax_a.axvline(0.1, color=LINE_GRAY, linestyle=":", linewidth=0.9)
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 4.45)
    ax_a.set_xlabel(r"smoothing strength $\epsilon$")
    ax_a.set_ylabel(r"minimum CE $H(q_\epsilon)$ (nats)")
    ax_a.set_title("(a) Smoothing raises the floor", fontsize=9.7)
    ax_a.legend(loc="lower right", fontsize=8.0, handlelength=1.4)
    polish_axes(ax_a)

    # (b) K=5, eps=0.1: symmetric model p=(r,(1-r)/4,...) versus one-hot target.
    r = np.linspace(0.30, 0.9992, 500)
    ce_smooth = -0.92 * np.log(r) - 0.08 * np.log((1 - r) / 4)
    ce_onehot = -np.log(r)
    ax_b.plot(r, ce_smooth, color=CORAL, linewidth=2.0, label=r"smoothed target $q$ ($\epsilon=0.1$)")
    ax_b.plot(r, ce_onehot, color=NAVY, linewidth=1.6, linestyle="--",
              label="one-hot target")
    ax_b.axhline(0.38967292, color=LINE_GRAY, linestyle=":", linewidth=0.9)
    ax_b.plot([0.92], [0.38967292], "o", color=CORAL, markersize=5.5, zorder=5)
    ax_b.annotate("minimum: $0.390$\nat $r=0.92$", xy=(0.92, 0.3897),
                  xytext=(0.365, 0.165), fontsize=8.2, color=CORAL, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=1.0,
                                  shrinkA=2, shrinkB=3),
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white",
                            edgecolor="none", alpha=0.92))
    ax_b.set_xlim(0.30, 1.0)
    ax_b.set_ylim(0, 1.72)
    ax_b.set_xlabel(r"probability on the true class, $r$ (others equal)")
    ax_b.set_ylabel("cross-entropy (nats)")
    ax_b.set_title(r"(b) $K=5$, $\epsilon=0.1$: cap at $r=0.92$", fontsize=9.7)
    ax_b.legend(loc="upper right", fontsize=7.7, handlelength=1.6, borderaxespad=0.3)
    polish_axes(ax_b)

    _save(fig, "lesson17-smoothing.pdf")
    plt.close(fig)


def main() -> None:
    conceptual()
    procedure()
    nll_curves()
    decomposition()
    smoothing()


if __name__ == "__main__":
    main()
