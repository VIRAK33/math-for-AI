"""Deterministic numerical figures for Lesson 07 (v2).

Lesson 07: "The Chain Rule: Differentiation of composed functions".

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson07.py

The script writes three vector PDFs beside it:

    lesson07-tangent.pdf    loss, tangent and secant; finite-difference error orders
    lesson07-jacobian.pdf   diagonal tanh Jacobian and the dense composed Jacobian DW
    lesson07-scaling.pdf    tanh slope versus pre-activation; factors compounded by depth

All numbers are deterministic (there is no randomness).  The ledgers of the core
scalar example, the two-coordinate tanh layer, the four-coordinate heatmap and the
ten-layer products are asserted so that figures and lesson cannot drift apart.
"""
from __future__ import annotations

import os
import tempfile

# Fix the embedded PDF creation date so that reruns are byte-for-byte reproducible.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mathai-v2-mpl"))

import numpy as np

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE_CMAP,
    CORAL,
    GRAY,
    GREEN,
    LINE_GRAY,
    NAVY,
    PURPLE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------------
# Ledger 1: scalar composition x=2, w=3, b=1, z=wx+b, a=z^2, L=a/2.
# ---------------------------------------------------------------------------
X0, W0, B0 = 2.0, 3.0, 1.0


def core_loss(w, x=X0, b=B0):
    """Return L = 1/2 (w x + b)^2 for scalar w (or array of w)."""
    return 0.5 * (w * x + b) ** 2


def core_finite_difference(h=1e-3):
    """Forward and central finite differences of L at w=3."""
    fwd = (core_loss(W0 + h) - core_loss(W0)) / h
    cen = (core_loss(W0 + h) - core_loss(W0 - h)) / (2.0 * h)
    return fwd, cen


# ---------------------------------------------------------------------------
# Ledger 2: two-coordinate tanh layer used in Section 4.
#   W = [[0.5, 0.25], [-0.25, 0.5]], x = (1, -1), b = (0.25, 0.25), y = (1, 0).
# ---------------------------------------------------------------------------
W2 = np.array([[0.5, 0.25], [-0.25, 0.5]])
X2 = np.array([1.0, -1.0])
B2 = np.array([0.25, 0.25])
Y2 = np.array([1.0, 0.0])


def tanh_layer(W=W2, x=X2, b=B2, y=Y2):
    """Return z, a=tanh(z), L=1/2||a-y||^2, and every reverse-mode adjoint."""
    z = W @ x + b
    a = np.tanh(z)
    loss = 0.5 * float(np.sum((a - y) ** 2))
    g_a = a - y
    g_z = g_a * (1.0 - a**2)
    g_W = np.outer(g_z, x)
    g_b = g_z.copy()
    g_x = W.T @ g_z
    return dict(z=z, a=a, L=loss, g_a=g_a, g_z=g_z, g_W=g_W, g_b=g_b, g_x=g_x)


# ---------------------------------------------------------------------------
# Ledger 3: four-coordinate heatmap example a = tanh(W x).
# ---------------------------------------------------------------------------
Z4 = np.array([0.5, -0.5, 1.0, -1.5])
W4 = np.array(
    [
        [0.6, 0.3, 0.0, 0.0],
        [0.2, 0.5, 0.3, 0.0],
        [0.0, 0.2, 0.6, 0.2],
        [0.0, 0.0, 0.3, 0.5],
    ]
)
X4 = np.array([1.0, 0.0, -1.0, 0.5])
# Bias chosen so that W4 X4 + B4 = Z4 exactly.
B4 = Z4 - W4 @ X4


def four_coordinate_jacobians():
    """Return D=diag(tanh'(z)) and J = D W for the heatmap example."""
    d = 1.0 - np.tanh(Z4) ** 2
    return np.diag(d), np.diag(d) @ W4


# ---------------------------------------------------------------------------
# Assertions: every number quoted in the lesson text and figures.
# ---------------------------------------------------------------------------
def check_ledgers():
    # --- core scalar example ---
    z0 = W0 * X0 + B0
    a0 = z0**2
    l0 = 0.5 * a0
    assert np.allclose([z0, a0, l0], [7.0, 49.0, 24.5])
    g_z = z0  # reverse adjoint at z: (1/2)(2z) = z
    g_w = g_z * X0
    g_b = g_z
    g_x = g_z * W0
    assert np.allclose([g_z, g_w, g_b, g_x], [7.0, 14.0, 7.0, 21.0])
    fwd, cen = core_finite_difference(1e-3)
    assert np.isclose(fwd, 14.002, atol=1e-12)
    assert np.isclose(cen, 14.0, atol=1e-12)
    # the worked gradient step points uphill: L(3.1)=25.92, change 1.42
    assert np.isclose(core_loss(3.1), 25.92)
    assert np.isclose((core_loss(3.1) - l0) / 0.1, 14.2)
    assert np.isclose(core_loss(3.1) - l0, 1.42)

    # --- finite differences of tanh(2w+1) at w=0.5: forward O(h), central O(h^2) ---
    def g(w):
        return np.tanh(2.0 * w + 1.0)

    wd = 0.5
    gp = 2.0 * (1.0 - np.tanh(2.0) ** 2)
    assert np.isclose(gp, 0.14130164970632886, rtol=1e-14)
    h = 1e-3
    fwd_rel = abs((g(wd + h) - g(wd)) / h - gp) / abs(gp)
    cen_rel = abs((g(wd + h) - g(wd - h)) / (2.0 * h) - gp) / abs(gp)
    assert np.isclose(fwd_rel, 1.926e-3, rtol=2e-3)
    assert np.isclose(cen_rel, 2.384e-6, rtol=2e-3)

    # --- two-coordinate tanh layer ---
    out = tanh_layer()
    t = np.tanh(0.5)
    z = np.array([0.5, -0.5])
    a = np.array([t, -t])
    ga = np.array([t - 1.0, -t])
    gz = ga * (1.0 - t**2)
    gW = np.outer(gz, X2)
    gx = W2.T @ gz
    assert np.allclose(out["z"], z, atol=1e-15)
    assert np.allclose(out["a"], a, atol=1e-15)
    assert np.isclose(out["L"], 0.2514351097740628, rtol=1e-12)
    assert np.allclose(out["g_a"], ga, atol=1e-15)
    assert np.allclose(out["g_z"], gz, atol=1e-15)
    assert np.allclose(out["g_W"], gW, atol=1e-15)
    assert np.allclose(out["g_x"], gx, atol=1e-15)
    assert np.allclose(out["g_z"], [-0.42301674, -0.36343099], atol=5e-9)
    assert np.allclose(out["g_W"], [[-0.42301674, 0.42301674], [-0.36343099, 0.36343099]], atol=5e-9)
    assert np.allclose(out["g_x"], [-0.12065062, -0.28746968], atol=5e-9)

    # Jacobian of a=tanh(Wx+b) with respect to x, from entrywise finite differences.
    d = 1.0 - t**2
    J_ax = np.diag([d, d]) @ W2
    assert np.allclose(J_ax, [[0.39322387, 0.19661193], [-0.19661193, 0.39322387]], atol=5e-9)
    hh = 1e-6
    J_num = np.zeros((2, 2))
    for j in range(2):
        xp, xm = X2.copy(), X2.copy()
        xp[j] += hh
        xm[j] -= hh
        J_num[:, j] = (np.tanh(W2 @ xp + B2) - np.tanh(W2 @ xm + B2)) / (2.0 * hh)
    assert np.max(np.abs(J_num - J_ax)) < 1e-9
    assert np.allclose(J_ax.T @ ga, out["g_x"], atol=1e-15)

    # Finite-difference check of the (1,1) entry of g_W at h=1e-5.
    Wp, Wm = W2.copy(), W2.copy()
    Wp[0, 0] += 1e-5
    Wm[0, 0] -= 1e-5
    lp = 0.5 * float(np.sum((np.tanh(Wp @ X2 + B2) - Y2) ** 2))
    lm = 0.5 * float(np.sum((np.tanh(Wm @ X2 + B2) - Y2) ** 2))
    assert np.isclose((lp - lm) / 2e-5, out["g_W"][0, 0], rtol=1e-8)

    # Saturated layer: same W and x, b=(4.75,-4.25) gives z=(5,-5).
    sat = tanh_layer(b=np.array([4.75, -4.25]))
    assert np.allclose(sat["z"], [5.0, -5.0], atol=1e-15)
    assert np.allclose(sat["a"], [np.tanh(5.0), -np.tanh(5.0)], atol=1e-15)
    assert np.isclose(1.0 - sat["a"][0] ** 2, 1.8158e-4, rtol=5e-4)
    assert np.isclose(abs(sat["g_z"][0]), 1.6487e-8, rtol=5e-4)
    assert np.isclose(abs(sat["g_z"][1]), 1.8157e-4, rtol=5e-4)
    assert np.isclose(abs(out["g_z"][0] / sat["g_z"][0]), 2.566e7, rtol=1e-3)

    # --- four-coordinate Jacobian ledger ---
    D4, J4 = four_coordinate_jacobians()
    assert np.allclose(np.diag(D4), [0.78644773, 0.78644773, 0.41997434, 0.18070664], atol=5e-9)
    # numerical Jacobian da/dx at X4
    Jn4 = np.zeros((4, 4))
    for j in range(4):
        xp, xm = X4.copy(), X4.copy()
        xp[j] += 1e-6
        xm[j] -= 1e-6
        Jn4[:, j] = (np.tanh(W4 @ xp + B4) - np.tanh(W4 @ xm + B4)) / 2e-6
    assert np.max(np.abs(Jn4 - J4)) < 1e-8
    # order matters: W D scales columns, D W scales rows; they differ.
    assert not np.allclose(W4 @ D4, D4 @ W4)

    # --- depth compounding ---
    q05 = 1.0 - np.tanh(0.5) ** 2
    q1 = 1.0 - np.tanh(1.0) ** 2
    q2 = 1.0 - np.tanh(2.0) ** 2
    assert np.allclose([q05, q1, q2], [0.78644773, 0.41997434, 0.07065082], atol=5e-9)
    assert np.isclose(q05**10, 0.0905104, rtol=1e-6)
    assert np.isclose(0.75**10, 0.0563135, rtol=1e-6)
    assert np.isclose(q1**10, 1.70698e-4, rtol=1e-3)
    assert np.isclose(q2**10, 3.09865e-12, rtol=1e-3)
    assert np.isclose((1.0 + q05) ** 10, 331.057, rtol=1e-5)

    print("core ledger  z,a,L,g_w,g_b,g_x =", [z0, a0, l0, g_w, g_b, g_x])
    print("finite diffs at h=1e-3: forward, central =", round(fwd, 6), round(cen, 6))
    print("tanh(2w+1) relative errors at h=1e-3: forward, central =", f"{fwd_rel:.3e}", f"{cen_rel:.3e}")
    print("layer ledger  z =", out["z"], " a =", np.round(out["a"], 6))
    print("layer ledger  L =", round(out["L"], 6), " g_z =", np.round(out["g_z"], 6))
    print("layer ledger  g_W =", np.round(out["g_W"], 6).tolist())
    print("layer ledger  g_x =", np.round(out["g_x"], 6))
    print("saturated g_z =", sat["g_z"])
    print("depth factors q^10 =", [q05**10, q1**10, q2**10, (1 + q05) ** 10])


# ---------------------------------------------------------------------------
# Figure 3: local slope versus finite difference, and finite-difference error.
# ---------------------------------------------------------------------------
def figure_tangent():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.2))

    # (a) L(w) = 1/2 (2w+1)^2 near w = 3, tangent at w0, secant over [3, 3.1].
    w_grid = np.linspace(2.48, 3.60, 400)
    l_grid = core_loss(w_grid)
    ax1.plot(w_grid, l_grid, color=NAVY, lw=2.1, zorder=3)

    w_tan = np.linspace(2.80, 3.28, 60)
    ax1.plot(
        w_tan,
        core_loss(W0) + 14.0 * (w_tan - W0),
        color=CORAL,
        lw=1.5,
        ls="--",
        zorder=4,
    )
    w_sec = np.linspace(W0, 3.1, 30)
    ax1.plot(
        w_sec,
        core_loss(W0) + 14.2 * (w_sec - W0),
        color=TEAL,
        lw=1.4,
        ls=":",
        zorder=5,
    )
    ax1.scatter([W0], [core_loss(W0)], color=STEEL, s=48, zorder=7)
    ax1.scatter([3.1], [core_loss(3.1)], color=TEAL, s=46, zorder=7)

    ax1.annotate(
        r"$w_0=3$" + "\n" + r"$L_0=24.5$",
        xy=(W0, 24.5),
        xytext=(2.74, 27.4),
        fontsize=9.6,
        color=STEEL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        r"tangent slope $14$",
        xy=(2.88, 24.5 + 14.0 * (2.88 - 3.0)),
        xytext=(2.52, 21.6),
        fontsize=9.6,
        color=CORAL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.7, shrinkA=1, shrinkB=3),
    )
    ax1.annotate(
        r"secant over $h=0.1$: slope $14.2$",
        xy=(3.06, 24.5 + 14.2 * 0.06),
        xytext=(2.95, 32.0),
        fontsize=9.4,
        color=TEAL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7, shrinkA=1, shrinkB=3),
    )
    ax1.set_xlim(2.48, 3.60)
    ax1.set_ylim(16.3, 33.8)
    ax1.set_xlabel("weight $w$")
    ax1.set_ylabel("loss $L(w)$")
    ax1.set_title(r"(a) $L(w)=\frac{1}{2}(2w+1)^2$: local slope vs finite step")
    polish_axes(ax1)

    # (b) Relative error of forward and central differences for tanh(2w+1) at w=1/2.
    def g(w):
        return np.tanh(2.0 * w + 1.0)

    wd = 0.5
    gp = 2.0 * (1.0 - np.tanh(2.0) ** 2)
    hs = np.logspace(-1, -9, 33)
    err_f = np.abs((g(wd + hs) - g(wd)) / hs - gp) / abs(gp)
    err_c = np.abs((g(wd + hs) - g(wd - hs)) / (2.0 * hs) - gp) / abs(gp)
    ax2.loglog(hs, err_f, "-o", color=STEEL, lw=1.35, ms=3.2, label="forward difference")
    ax2.loglog(hs, err_c, "-s", color=CORAL, lw=1.35, ms=3.2, label="central difference")

    h_ref = 1e-3
    idx = int(np.argmin(np.abs(hs - h_ref)))
    ax2.loglog(hs, err_f[idx] * hs / h_ref, "--", color=LINE_GRAY, lw=1.0, label=r"$O(h)$ reference")
    ax2.loglog(hs, err_c[idx] * (hs / h_ref) ** 2, ":", color=GRAY, lw=1.1, label=r"$O(h^2)$ reference")
    ax2.axvline(h_ref, color=GREEN, ls=":", lw=1.1, zorder=1)
    ax2.text(
        1.1e-1,
        3.0e-11,
        r"$h=10^{-3}$: forward $1.9\times10^{-3}$" + "\n" + r"central $2.4\times10^{-6}$",
        fontsize=9.0,
        color=GREEN,
        ha="left",
        va="bottom",
    )
    ax2.set_xlim(2e-9, 2e-1)
    ax2.set_ylim(2e-12, 1.2)
    ax2.invert_xaxis()
    ax2.set_xlabel(r"step $h$ (decreasing to the right)")
    ax2.set_ylabel("relative error")
    ax2.set_title(r"(b) Error falls as $h$ and $h^2$")
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8.2, handlelength=1.7,
               columnspacing=0.7, labelspacing=0.2)
    polish_axes(ax2)

    path = save_figure(fig, "lesson07-tangent.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 4: diagonal elementwise Jacobian and dense composed Jacobian.
# ---------------------------------------------------------------------------
def _vector_heatmap(ax, matrix, vmin, vmax, label_fmt, bold_diag=False):
    """Draw a small matrix as vector rectangles and annotate every entry."""
    norm = Normalize(vmin=vmin, vmax=vmax)
    n = matrix.shape[0]
    for i in range(n):
        for j in range(n):
            value = float(matrix[i, j])
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1.0,
                    1.0,
                    facecolor=BLUE_CMAP(norm(value)),
                    edgecolor="none",
                    linewidth=0.0,
                    zorder=1,
                )
            )
            if abs(value) <= 1e-12:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8.5, color=LINE_GRAY, zorder=3)
            elif bold_diag and i == j:
                ax.text(
                    j,
                    i - 0.06,
                    label_fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=9.2,
                    color="white" if value > 0.55 * vmax else NAVY,
                    fontweight="bold",
                    zorder=3,
                )
            else:
                ax.text(
                    j,
                    i,
                    label_fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize=8.9,
                    color="white" if value > 0.62 * vmax else NAVY,
                    zorder=3,
                )
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(n), [str(k + 1) for k in range(n)])
    ax.set_yticks(range(n), [str(k + 1) for k in range(n)])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return norm




def _vector_colorbar(ax, vmin, vmax, nsteps=64):
    """Attach a fully vector colour strip to the right of a heatmap axis."""
    cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])
    for k in range(nsteps):
        cax.add_patch(
            Rectangle(
                (0.0, k / nsteps),
                1.0,
                1.0 / nsteps,
                facecolor=BLUE_CMAP((k + 0.5) / nsteps),
                edgecolor="none",
                linewidth=0.0,
            )
        )
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, 1.0)
    cax.set_xticks([])
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]
    cax.set_yticks(fractions)
    cax.set_yticklabels([f"{vmin + f * (vmax - vmin):.2f}" for f in fractions])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.tick_params(labelsize=8.5, length=2.5, pad=1.5, colors=GRAY)
    cax.set_ylabel("Jacobian entry", fontsize=9, color=NAVY, labelpad=2.0)
    cax.grid(False)
    for spine in cax.spines.values():
        spine.set_color(LINE_GRAY)
        spine.set_linewidth(0.6)
    return cax


def figure_jacobian():
    D4, J4 = four_coordinate_jacobians()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.45))

    _vector_heatmap(ax1, D4, 0.0, 1.0, "{:.3f}", bold_diag=True)
    ax1.set_xlabel("input coordinate $j$")
    ax1.set_ylabel("output coordinate $i$")
    ax1.set_title(r"(a) $a=\tanh(z)$: $J_{az}=\operatorname{diag}(\varphi'(z_i))$")
    _vector_colorbar(ax1, 0.0, 1.0)

    vmax = float(np.max(J4))
    _vector_heatmap(ax2, J4, 0.0, vmax, "{:.2f}")
    ax2.set_xlabel("input coordinate $j$")
    ax2.set_ylabel("output coordinate $i$")
    ax2.set_title(r"(b) Composed with $W$: $J_{ax}=DW$ is dense")
    _vector_colorbar(ax2, 0.0, vmax)

    path = save_figure(fig, "lesson07-jacobian.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 5: tanh slope and geometric compounding with depth.
# ---------------------------------------------------------------------------
def figure_scaling():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.25))

    z_grid = np.linspace(-0.6, 3.0, 400)
    q_grid = 1.0 - np.tanh(z_grid) ** 2
    ax1.plot(z_grid, q_grid, color=NAVY, lw=2.1, zorder=3)
    ax1.axvspan(1.5, 3.0, color=AMBER_FILL, alpha=0.8, zorder=0)
    ax1.text(2.98, 0.60, "saturated\nregion", fontsize=9.2, color=AMBER, ha="right", va="top")

    marks = [
        (0.5, r"$z=0.5$" + "\n" + r"$q=0.786$", (0.52, 0.57), "left"),
        (1.0, r"$z=1$: $q=0.420$", (1.12, 0.325), "left"),
        (2.0, r"$z=2$" + "\n" + r"$q=0.071$", (2.04, 0.20), "left"),
    ]
    for zv, lab, xytext, ha in marks:
        qv = 1.0 - np.tanh(zv) ** 2
        ax1.plot([zv], [qv], "o", color=STEEL, ms=5.5, zorder=5)
        ax1.annotate(
            lab,
            xy=(zv, qv),
            xytext=xytext,
            fontsize=9.2,
            color=STEEL,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.7, shrinkA=1, shrinkB=3),
        )
    ax1.set_xlim(-0.6, 3.0)
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("pre-activation $z$")
    ax1.set_ylabel(r"local slope $1-\tanh^2(z)$")
    ax1.set_title(r"(a) The $\tanh$ slope under saturation")
    polish_axes(ax1)

    depths = np.arange(1, 13)
    q05 = 1.0 - np.tanh(0.5) ** 2
    q1 = 1.0 - np.tanh(1.0) ** 2
    q2 = 1.0 - np.tanh(2.0) ** 2
    series = [
        (1.0 + q05, PURPLE, "--", "residual, factor $1+q=1.786$"),
        (q05, STEEL, "-", r"$z=0.5$: $q=0.786$"),
        (0.75, GREEN, "-", r"$|a|=0.5$: $q=0.75$"),
        (q1, AMBER, "-", r"$z=1$: $q=0.420$"),
        (q2, CORAL, "-", r"$z=2$: $q=0.071$"),
    ]
    for q, colour, ls, lab in series:
        ax2.semilogy(depths, q**depths, ls, marker="o", ms=2.8, color=colour, lw=1.35, label=lab)
    ax2.axhline(1.0, color=GRAY, ls=":", lw=0.9, zorder=1)

    ax2.annotate(
        r"$d=10$: $0.786^{10}=0.091$" + "\n" + r"$0.75^{10}=0.056$",
        xy=(10, q05**10),
        xytext=(4.2, 3.5e-6),
        fontsize=9.0,
        color=STEEL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.7, shrinkA=1, shrinkB=3),
    )
    ax2.annotate(
        r"$1.786^{10}=331$",
        xy=(10, (1 + q05) ** 10),
        xytext=(6.4, 2.6e2),
        fontsize=9.0,
        color=PURPLE,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.7, shrinkA=1, shrinkB=3),
    )
    ax2.set_xlim(0.6, 12.4)
    ax2.set_ylim(1e-13, 2e3)
    ax2.set_xticks(range(1, 13, 2))
    ax2.set_xlabel("number of layers $d$")
    ax2.set_ylabel(r"gradient multiplier $q^d$")
    ax2.set_title("(b) Depth compounds the local factor")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=2,
        fontsize=8.4,
        handlelength=1.9,
        columnspacing=0.9,
        labelspacing=0.22,
    )
    polish_axes(ax2, grid_axis="y")

    path = save_figure(fig, "lesson07-scaling.pdf")
    print("wrote", path.name)


def main():
    use_style()
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.6,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.2,
        }
    )
    check_ledgers()
    figure_tangent()
    figure_jacobian()
    figure_scaling()


if __name__ == "__main__":
    main()
