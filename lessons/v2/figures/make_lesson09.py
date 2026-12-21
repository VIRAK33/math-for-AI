"""Deterministic numerical figures for Lesson 09 (v2).

Lesson 09: "Backpropagation with a Single Parameter: A complete gradient
computation by hand".

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson09.py

The script writes two vector PDFs beside it:

    lesson09-loss-bowl.pdf   loss bowl, tangent and weight trajectories for x=2
    lesson09-step-size.pdf   same step size, two input scales; contraction factor

All numbers are deterministic (there is no randomness).  The ledger of the
core example, and of the contrasting examples used in the text, is asserted so
that the figures and the lesson cannot drift apart silently.
"""
from __future__ import annotations

import os

# Fix the embedded PDF creation date so that reruns are byte-for-byte reproducible.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")

import numpy as np

from visual_style import (
    AMBER,
    CORAL,
    GREEN,
    GRAY,
    LIGHT_GREEN,
    NAVY,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

# Import pyplot only after visual_style has set the Matplotlib backend and cache directory.
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Core ledger: x = 2, w = 3, y = 7, eta = 0.1
# ---------------------------------------------------------------------------
X0, W0, Y0, ETA0 = 2.0, 3.0, 7.0, 0.1


def forward(w, x=X0, y=Y0):
    """Return prediction z, residual r and squared loss L for one weight."""
    z = w * x
    r = z - y
    return z, r, 0.5 * r * r


def gradient(w, x=X0, y=Y0):
    """Return dL/dw = x (w x - y), the single backward message."""
    return x * (w * x - y)


def descend(w, eta, x=X0, y=Y0):
    """Return one gradient-descent update w - eta * dL/dw."""
    return w - eta * gradient(w, x, y)


def check_ledger():
    """Assert every worked value quoted in the lesson text."""
    z0, r0, l0 = forward(W0)
    g0 = gradient(W0)
    w1 = descend(W0, ETA0)
    z1, r1, l1 = forward(w1)
    core = np.array([z0, r0, l0, g0, w1, z1, r1, l1], dtype=float)
    assert np.allclose(core, [6.0, -1.0, 0.5, -2.0, 3.2, 6.4, -0.6, 0.18])

    # Second example: x = 4, w = 0.5, y = 3, eta = 0.05.
    z, r, l = forward(0.5, x=4.0, y=3.0)
    g = gradient(0.5, x=4.0, y=3.0)
    w1 = descend(0.5, 0.05, x=4.0, y=3.0)
    l1 = forward(w1, x=4.0, y=3.0)[2]
    assert np.allclose([z, r, l, g, w1, l1], [2.0, -1.0, 0.5, -4.0, 0.7, 0.02])

    # The eta = 1 counterexample on the core problem.
    assert np.isclose(forward(descend(W0, 1.0))[2], 4.5)

    # Large-input divergence: x = 10, w = 3, y = 7, eta = 0.1.
    z, r, l = forward(W0, x=10.0, y=7.0)
    g = gradient(W0, x=10.0, y=7.0)
    w1 = descend(W0, ETA0, x=10.0, y=7.0)
    l1 = forward(w1, x=10.0, y=7.0)[2]
    assert np.allclose([z, r, l, g, w1, l1], [30.0, 23.0, 264.5, 230.0, -20.0, 21424.5])
    assert np.isclose(l1 / l, 81.0)

    # Centred finite difference is exact for this quadratic; forward one is not.
    h = 1e-3
    central = (forward(W0 + h)[2] - forward(W0 - h)[2]) / (2 * h)
    forward_diff = (forward(W0 + h)[2] - forward(W0)[2]) / h
    assert np.isclose(central, -2.0, atol=1e-10)
    assert np.isclose(forward_diff, -1.998, atol=1e-10)

    # Batch example of Exercise 7.
    xs, ys = np.array([1.0, 4.0]), np.array([3.0, 10.0])
    w = 1.0
    per_g = xs * (w * xs - ys)
    batch_l = np.mean(0.5 * (w * xs - ys) ** 2)
    batch_g = np.mean(per_g)
    w1 = w - 0.05 * batch_g
    batch_l1 = np.mean(0.5 * (w1 * xs - ys) ** 2)
    assert np.allclose(per_g, [-2.0, -24.0])
    assert np.allclose([batch_l, batch_g, w1, batch_l1], [10.0, -13.0, 1.65, 3.345625])

    print("core ledger  z,r,L,g,w1,z1,r1,L1 =", np.round(core, 6).tolist())
    print("second case  z,r,L,g,w1,L1       =", [2.0, -1.0, 0.5, -4.0, 0.7, 0.02])
    print("x=10 case    L0,L1,g0,w1         =", [264.5, 21424.5, 230.0, -20.0])
    print("finite diff  central, forward     =", round(central, 9), round(forward_diff, 9))


# ---------------------------------------------------------------------------
# Figure: the loss bowl and weight trajectories for x = 2
# ---------------------------------------------------------------------------
def figure_loss_bowl():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.15))

    # (a) L(w) = 1/2 (2w - 7)^2 with the tangent at w = 3.
    w_grid = np.linspace(2.55, 4.45, 500)
    ax1.plot(w_grid, forward(w_grid)[2], color=NAVY, lw=2.1, zorder=3)

    w_tan = np.linspace(2.70, 3.30, 50)
    ax1.plot(
        w_tan,
        0.5 + gradient(W0) * (w_tan - W0),
        color=CORAL,
        lw=1.5,
        ls="--",
        zorder=4,
    )

    w_star = Y0 / X0
    ax1.scatter([w_star], [0.0], color=GREEN, s=46, zorder=6)
    ax1.scatter([W0], [0.5], color=STEEL, s=52, zorder=7)
    w1 = descend(W0, ETA0)
    ax1.scatter([w1], [forward(w1)[2]], color=TEAL, s=52, zorder=7)
    ax1.annotate(
        "",
        xy=(w1, forward(w1)[2]),
        xytext=(W0, 0.5),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, shrinkA=5, shrinkB=5),
        zorder=5,
    )

    # Guide lines that expose the two increments of one step.
    ax1.plot([w1, w1], [0.0, 0.18], color=TEAL, ls=":", lw=1.0, zorder=2)
    ax1.plot([W0, w1], [0.5, 0.5], color=GRAY, ls=":", lw=1.0, zorder=2)
    ax1.annotate(
        r"$\Delta w=0.2$",
        xy=(3.10, 0.5),
        xytext=(3.10, 0.88),
        ha="center",
        fontsize=9.7,
        color=GRAY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7),
    )

    ax1.annotate(
        r"$w_0=3$" + "\n" + r"$L_0=0.5$",
        xy=(W0, 0.5),
        xytext=(2.98, 0.19),
        fontsize=9.7,
        color=STEEL,
        ha="right",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        r"$w_1=3.2$" + "\n" + r"$L_1=0.18$",
        xy=(w1, 0.18),
        xytext=(3.24, 0.36),
        fontsize=9.7,
        color=TEAL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8),
    )
    ax1.text(
        3.52,
        1.04,
        r"$w^\star=3.5$",
        fontsize=9.7,
        color=GREEN,
        ha="center",
        va="center",
    )
    ax1.text(
        2.70,
        1.69,
        "tangent slope at $w_0$:\n" + r"$\bar w_0=-2$",
        fontsize=9.7,
        color=CORAL,
        ha="left",
        va="top",
    )

    ax1.set_xlim(2.55, 4.45)
    ax1.set_ylim(-0.07, 1.72)
    ax1.set_xlabel("weight $w$")
    ax1.set_ylabel("loss $L(w)$")
    ax1.set_title(r"(a) The loss bowl and one descent step")
    polish_axes(ax1)

    # (b) Weight trajectories for several learning rates at x = 2.
    steps = np.arange(0, 11)
    series = [
        (0.10, STEEL, r"$\eta=0.10$"),
        (0.25, GREEN, r"$\eta=0.25$  (one step)"),
        (0.30, AMBER, r"$\eta=0.30$"),
        (0.50, CORAL, r"$\eta=0.50$  (period 2)"),
    ]
    for eta, colour, label in series:
        ws = [W0]
        for _ in range(10):
            ws.append(descend(ws[-1], eta))
        ax2.plot(steps, ws, "-o", color=colour, lw=1.35, ms=3.2, label=label, zorder=3)

    ax2.axhline(w_star, color=NAVY, ls="--", lw=1.0, zorder=1)
    ax2.text(10.25, w_star + 0.02, r"$w^\star=3.5$", color=NAVY, ha="right", va="bottom", fontsize=9.7)
    ax2.set_xlim(-0.3, 10.35)
    ax2.set_ylim(2.86, 4.12)
    ax2.set_xticks(range(0, 11, 2))
    ax2.set_xlabel("gradient-descent step $t$")
    ax2.set_ylabel("weight $w_t$")
    ax2.set_title(r"(b) Trajectories from $w_0=3$ at $x=2$")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        fontsize=9.2,
        handlelength=1.8,
        columnspacing=1.0,
        labelspacing=0.25,
    )
    polish_axes(ax2)

    path = save_figure(fig, "lesson09-loss-bowl.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure: step size, curvature and the stability boundary
# ---------------------------------------------------------------------------
def figure_step_size():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.1))

    # (a) Loss trajectories under the same eta = 0.1 but x = 2 versus x = 10.
    ts = np.arange(0, 6)
    for xval, colour, marker in [(2.0, STEEL, "o"), (10.0, CORAL, "s")]:
        ws = [W0]
        losses = [forward(ws[0], x=xval)[2]]
        for _ in range(5):
            ws.append(descend(ws[-1], ETA0, x=xval))
            losses.append(forward(ws[-1], x=xval)[2])
        ax1.semilogy(ts, losses, "-", marker=marker, color=colour, lw=1.55, ms=4.2, zorder=3)

    ax1.text(
        0.95,
        1.95e-3,
        r"$x=2$: loss $\times 0.36$ per step",
        fontsize=9.7,
        color=STEEL,
        ha="left",
        va="bottom",
    )
    x10 = [W0]
    l10 = [forward(W0, x=10.0)[2]]
    for _ in range(5):
        x10.append(descend(x10[-1], ETA0, x=10.0))
        l10.append(forward(x10[-1], x=10.0)[2])
    ax1.text(
        0.25,
        4.0e13,
        r"$x=10$: loss $\times 81$ per step",
        fontsize=9.7,
        color=CORAL,
        ha="left",
        va="center",
    )
    ax1.set_xlim(-0.2, 5.25)
    ax1.set_ylim(1.5e-3, 1.2e15)
    ax1.set_xticks(ts)
    ax1.set_xlabel("gradient-descent step $t$")
    ax1.set_ylabel("loss $L_t$  (logarithmic scale)")
    ax1.set_title(r"(a) Same $\eta=0.1$, two input scales")
    polish_axes(ax1, grid_axis="y")

    # (b) The error multiplier |1 - s| with s = eta x^2.
    s = np.linspace(0.0, 3.15, 600)
    ax2.axvspan(0.0, 2.0, color=LIGHT_GREEN, alpha=0.65, zorder=0)
    ax2.plot(s, np.abs(1.0 - s), color=NAVY, lw=2.0, zorder=3)
    ax2.axvline(2.0, color=GRAY, ls=":", lw=1.1, zorder=2)
    ax2.axhline(1.0, color=GRAY, ls=":", lw=0.9, zorder=1)

    points = [
        (0.4, STEEL, r"$x=2,\ \eta=0.1$" + "\n" + r"$s=0.4,\ q=0.6$", (0.08, 1.32), "left"),
        (1.0, GREEN, r"$s=1$: one step" + "\n" + r"$q=0$", (1.02, 0.66), "center"),
        (2.0, AMBER, r"$s=2$: boundary" + "\n" + r"$q=1$", (1.95, 0.28), "left"),
        (3.0, CORAL, r"$s=3$: $q=2$" + "\n" + r"$x=10,\ \eta=0.03$", (2.20, 2.36), "left"),
    ]
    for sv, colour, label, text_xy, h_align in points:
        qv = abs(1.0 - sv)
        ax2.plot([sv], [qv], "o", color=colour, ms=6.5, zorder=5)
        ax2.annotate(
            label,
            xy=(sv, qv),
            xytext=text_xy,
            fontsize=9.3,
            color=colour,
            ha=h_align,
            va="center",
            arrowprops=dict(arrowstyle="-", color=colour, lw=0.7, shrinkA=1, shrinkB=3),
        )

    ax2.text(0.08, 2.66, "stable for the loss:\n" + r"$0<s<2$", fontsize=9.7, color=GREEN, ha="left", va="top")
    ax2.set_xlim(-0.05, 3.2)
    ax2.set_ylim(-0.08, 2.70)
    ax2.set_xlabel(r"dimensionless step size $s=\eta x^2$")
    ax2.set_ylabel(r"error multiplier $|1-s|$")
    ax2.set_title(r"(b) The contraction factor $|1-\eta x^2|$")
    polish_axes(ax2)

    path = save_figure(fig, "lesson09-step-size.pdf")
    print("wrote", path.name)


def main():
    use_style()
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 11.5,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )
    check_ledger()
    figure_loss_bowl()
    figure_step_size()


if __name__ == "__main__":
    main()
