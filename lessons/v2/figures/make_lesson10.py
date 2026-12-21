"""Deterministic vector figures and numerical assertions for Lesson 10 (v2).

Lesson 10: "Backpropagation in a Two-Layer Network: Matrix gradients and
activation masks".

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson10.py

The script writes three vector PDFs beside itself:

    lesson10-gradient-check.pdf  analytic vs central-difference entries, and
                                 truncation/round-off against step size
    lesson10-activations.pdf     ReLU, sigmoid, tanh and their derivatives
    lesson10-initialisation.pdf  per-layer variance factors and depth profiles

Every number is deterministic: there is no randomness and no seed.  The
numerical ledgers quoted in the lesson text, the finite-difference checks and
the printed scaling values are asserted so that prose, tables and figures
cannot drift apart silently.
"""
from __future__ import annotations

import math
import os

# Fix the embedded PDF timestamp and the Matplotlib cache before pyplot loads.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.sep, "tmp", "mathai-v2-mpl"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np

from visual_style import (
    AMBER,
    CORAL,
    GREEN,
    GRAY,
    LINE_GRAY,
    NAVY,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Core model and ledgers
# ---------------------------------------------------------------------------
W1_CORE = np.array([[2.0, -1.0], [1.0, 1.0]])
W2_CORE = np.array([[1.0, 1.0]])
X_CORE = np.array([[1.0], [1.0]])
Y_CORE = 5.0
ETA_CORE = 0.01


def relu(z):
    """Elementwise ReLU."""
    z = np.asarray(z, dtype=float)
    return np.maximum(z, 0.0)


def sigmoid(z):
    """Numerically stable logistic sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def loss_value(W1, W2, x, y, b1=None, b2=None):
    """Half squared error of the two-layer ReLU network (single example)."""
    h = W1 @ x
    if b1 is not None:
        h = h + b1
    a = relu(h)
    out = W2 @ a
    if b2 is not None:
        out = out + b2
    r = out - y
    return 0.5 * float((r.T @ r).item())


def forward_backward(W1, W2, x, y):
    """Return every forward value and backward message of the worked model."""
    h = W1 @ x
    a = relu(h)
    yhat = W2 @ a
    residual = yhat - y
    loss = 0.5 * float((residual.T @ residual).item())
    mask = (h > 0.0).astype(float)
    delta_a = W2.T @ residual
    delta_h = delta_a * mask
    gW2 = residual @ a.T
    gW1 = delta_h @ x.T
    delta_x = W1.T @ delta_h
    return {
        "h": h, "a": a, "yhat": yhat, "residual": residual, "loss": loss,
        "mask": mask, "delta_a": delta_a, "delta_h": delta_h,
        "gW1": gW1, "gW2": gW2, "delta_x": delta_x,
    }


def check_ledgers():
    """Assert every numerical value quoted in the lesson text."""
    # --- Core worked example: x=(1,1), y=5, eta=0.01. -------------------
    core = forward_backward(W1_CORE, W2_CORE, X_CORE, Y_CORE)
    assert np.allclose(core["h"].ravel(), [1.0, 2.0])
    assert np.allclose(core["a"].ravel(), [1.0, 2.0])
    assert np.allclose(core["mask"].ravel(), [1.0, 1.0])
    assert np.isclose(float(core["yhat"][0, 0]), 3.0)
    assert np.isclose(core["loss"], 2.0)
    assert np.isclose(float(core["residual"][0, 0]), -2.0)
    assert np.allclose(core["gW2"].ravel(), [-2.0, -4.0])
    assert np.allclose(core["delta_a"].ravel(), [-2.0, -2.0])
    assert np.allclose(core["delta_h"].ravel(), [-2.0, -2.0])
    assert np.allclose(core["gW1"].ravel(), [-2.0, -2.0, -2.0, -2.0])
    assert np.allclose(core["delta_x"].ravel(), [-6.0, 0.0])
    W1_new = W1_CORE - ETA_CORE * core["gW1"]
    W2_new = W2_CORE - ETA_CORE * core["gW2"]
    assert np.allclose(W1_new, [[2.02, -0.98], [1.02, 1.02]])
    assert np.allclose(W2_new, [[1.02, 1.04]])
    after = forward_backward(W1_new, W2_new, X_CORE, Y_CORE)
    assert np.allclose(after["h"].ravel(), [1.04, 2.04])
    assert np.isclose(float(after["yhat"][0, 0]), 3.1824)
    assert np.isclose(after["loss"], 1.65183488)
    linear_change = -ETA_CORE * (
        float(np.sum(core["gW1"] ** 2)) + float(np.sum(core["gW2"] ** 2))
    )
    assert np.isclose(linear_change, -0.36)
    assert np.isclose(after["loss"] - core["loss"], -0.34816512)
    assert np.isclose(after["loss"] - core["loss"] - linear_change, 0.01183488)

    # --- Second input x=(1,-1): same loss, different support. -----------
    x2 = np.array([[1.0], [-1.0]])
    second = forward_backward(W1_CORE, W2_CORE, x2, Y_CORE)
    assert np.allclose(second["h"].ravel(), [3.0, 0.0])
    assert np.allclose(second["a"].ravel(), [3.0, 0.0])
    assert np.allclose(second["mask"].ravel(), [1.0, 0.0])
    assert np.isclose(float(second["yhat"][0, 0]), 3.0)
    assert np.isclose(second["loss"], 2.0)
    assert np.allclose(second["gW2"].ravel(), [-6.0, 0.0])
    assert np.allclose(second["delta_a"].ravel(), [-2.0, -2.0])
    assert np.allclose(second["delta_h"].ravel(), [-2.0, 0.0])
    assert np.allclose(second["gW1"], [[-2.0, 2.0], [0.0, 0.0]])
    W1_s = W1_CORE - ETA_CORE * second["gW1"]
    W2_s = W2_CORE - ETA_CORE * second["gW2"]
    assert np.allclose(W1_s, [[2.02, -1.02], [1.0, 1.0]])
    assert np.allclose(W2_s, [[1.06, 1.0]])
    after_s = forward_backward(W1_s, W2_s, x2, Y_CORE)
    assert np.allclose(after_s["h"].ravel(), [3.04, 0.0])
    assert np.isclose(float(after_s["yhat"][0, 0]), 3.2224)
    assert np.isclose(after_s["loss"], 1.57993088)
    linear_s = -ETA_CORE * (
        float(np.sum(second["gW1"] ** 2)) + float(np.sum(second["gW2"] ** 2))
    )
    assert np.isclose(linear_s, -0.44)
    assert np.isclose(after_s["loss"] - second["loss"] - linear_s, 0.01993088)

    # --- The eta=1 step: a correct gradient with an oversized step. ------
    W1_big = W1_CORE - core["gW1"]
    W2_big = W2_CORE - core["gW2"]
    assert np.allclose(W1_big, [[4.0, 1.0], [3.0, 3.0]])
    assert np.allclose(W2_big, [[3.0, 5.0]])
    big = forward_backward(W1_big, W2_big, X_CORE, Y_CORE)
    assert np.allclose(big["h"].ravel(), [5.0, 6.0])
    assert np.isclose(float(big["yhat"][0, 0]), 45.0)
    assert np.isclose(big["loss"], 800.0)

    # --- Sigmoid variant on the same pre-activations h=(1,2). -----------
    h_sig = np.array([[1.0], [2.0]])
    a_sig = sigmoid(h_sig)
    yhat_sig = float((W2_CORE @ a_sig)[0, 0])
    residual_sig = yhat_sig - Y_CORE
    gW2_sig = residual_sig * a_sig.ravel()
    delta_h_sig = (W2_CORE.T @ np.array([[residual_sig]])) * a_sig * (1.0 - a_sig)
    gW1_sig = delta_h_sig @ X_CORE.T
    assert np.allclose(a_sig.ravel(), [0.7310585786300049, 0.8807970779778823])
    assert np.isclose(yhat_sig, 1.6118556566078872)
    assert np.isclose(0.5 * (yhat_sig - Y_CORE) ** 2, 5.739761045829985)
    assert np.allclose(gW2_sig, [-2.4769319879, -2.9842676374], atol=1e-10)
    assert np.allclose(delta_h_sig.ravel(), [-0.6661496095, -0.3557334225], atol=1e-10)
    assert np.allclose(
        gW1_sig, [[-0.6661496095, -0.6661496095], [-0.3557334225, -0.3557334225]], atol=1e-10
    )

    # --- Independent central finite differences on all six entries. -----
    theta = [W1_CORE, W2_CORE]
    analytic = [core["gW1"], core["gW2"]]
    fd_eps = 1e-5
    finite = []
    for M, G in zip(theta, analytic):
        num = np.zeros_like(M)
        for idx in np.ndindex(M.shape):
            plus = M.copy()
            minus = M.copy()
            plus[idx] += fd_eps
            minus[idx] -= fd_eps
            if M is W1_CORE:
                lp = loss_value(plus, W2_CORE, X_CORE, Y_CORE)
                lm = loss_value(minus, W2_CORE, X_CORE, Y_CORE)
            else:
                lp = loss_value(W1_CORE, plus, X_CORE, Y_CORE)
                lm = loss_value(W1_CORE, minus, X_CORE, Y_CORE)
            num[idx] = (lp - lm) / (2.0 * fd_eps)
        finite.append(num)
    fd_stack = np.concatenate([finite[0].ravel(), finite[1].ravel()])
    an_stack = np.concatenate([analytic[0].ravel(), analytic[1].ravel()])
    rel = np.abs(fd_stack - an_stack) / np.abs(an_stack)
    assert np.allclose(fd_stack, an_stack, atol=1e-9)
    assert rel.max() < 1e-10
    assert np.isclose(fd_stack[5], -4.0, atol=1e-9)

    # --- Finite-difference error against step size (entry W1_11). --------
    def central_entry(eps):
        plus = W1_CORE.copy()
        minus = W1_CORE.copy()
        plus[0, 0] += eps
        minus[0, 0] -= eps
        return (loss_value(plus, W2_CORE, X_CORE, Y_CORE)
                - loss_value(minus, W2_CORE, X_CORE, Y_CORE)) / (2.0 * eps)

    def forward_entry(eps):
        plus = W1_CORE.copy()
        plus[0, 0] += eps
        return (loss_value(plus, W2_CORE, X_CORE, Y_CORE)
                - loss_value(W1_CORE, W2_CORE, X_CORE, Y_CORE)) / eps

    err_central_1e3 = abs(central_entry(1e-3) + 2.0)
    err_forward_1e3 = abs(forward_entry(1e-3) + 2.0)
    err_forward_1e4 = abs(forward_entry(1e-4) + 2.0)
    assert err_central_1e3 < 1e-11
    assert np.isclose(err_forward_1e3, 5e-4, rtol=1e-2)
    assert np.isclose(err_forward_1e3 / err_forward_1e4, 10.0, rtol=1e-2)

    # --- Initialisation algebra at n = 512. ------------------------------
    n = 512
    sig_linear = 1.0 / math.sqrt(n)
    sig_relu = math.sqrt(2.0 / n)
    assert np.isclose(sig_linear, 0.044194173824159216)
    assert np.isclose(sig_relu, 0.0625)
    factor_lin = lambda s: n * s * s
    factor_relu = lambda s: 0.5 * n * s * s
    assert np.isclose(factor_lin(0.1), 5.12)
    assert np.isclose(factor_lin(0.01), 0.0512)
    assert np.isclose(factor_relu(0.1), 2.56)
    assert np.isclose(factor_relu(0.01), 0.0256)
    assert np.isclose(factor_lin(sig_linear), 1.0)
    assert np.isclose(factor_relu(sig_relu), 1.0)
    assert np.isclose(factor_relu(sig_linear), 0.5)
    assert np.isclose(factor_lin(sig_relu), 2.0)
    assert np.isclose(5.12**10, 12379400.392853806)
    assert np.isclose(5.12**5, 3518.4372088832006)
    assert np.isclose(0.0512**10, 1.237940039285381e-13)
    assert np.isclose(0.0512**5, 3.518437208883201e-07)
    assert np.isclose(0.16**10, 1.0995116277760003e-08)
    assert np.isclose(1.6**10, 109.95116277760006)
    sig10 = sigmoid(10.0)
    assert np.isclose(sig10 * (1.0 - sig10), 4.5395807735907655e-05)
    assert np.isclose(0.25, 0.25)

    # --- Exercise ledgers. ------------------------------------------------
    ex2 = forward_backward(np.array([[1.0, 0.0], [0.0, 2.0]]),
                           np.array([[1.0, 1.0]]),
                           np.array([[3.0], [1.0]]), 0.0)
    assert np.allclose(ex2["h"].ravel(), [3.0, 2.0])
    assert np.allclose(ex2["gW1"], [[15.0, 5.0], [15.0, 5.0]])
    assert np.allclose(ex2["gW2"].ravel(), [15.0, 10.0])
    W1_ex2 = np.array([[1.0, 0.0], [0.0, 2.0]]) - 0.05 * ex2["gW1"]
    W2_ex2 = np.array([[1.0, 1.0]]) - 0.05 * ex2["gW2"]
    assert np.allclose(W1_ex2, [[0.25, -0.25], [-0.75, 1.75]])
    assert np.allclose(W2_ex2, [[0.25, 0.5]])
    ex2_after = forward_backward(W1_ex2, W2_ex2, np.array([[3.0], [1.0]]), 0.0)
    assert np.allclose(ex2_after["h"].ravel(), [0.5, -0.5])
    assert np.isclose(float(ex2_after["yhat"][0, 0]), 0.125)
    assert np.isclose(ex2_after["loss"], 0.0078125)

    ex3 = forward_backward(W1_CORE, W2_CORE, np.array([[-1.0], [1.0]]), Y_CORE)
    assert np.allclose(ex3["h"].ravel(), [-3.0, 0.0])
    assert np.allclose(ex3["a"].ravel(), [0.0, 0.0])
    assert np.isclose(ex3["loss"], 12.5)
    assert np.allclose(ex3["gW1"], 0.0)
    assert np.allclose(ex3["gW2"], 0.0)
    assert np.allclose(ex3["delta_a"].ravel(), [-5.0, -5.0])

    # Batch exercise, mean loss with zero biases.
    xs = [np.array([[1.0], [1.0]]), np.array([[1.0], [-1.0]])]
    per = [forward_backward(W1_CORE, W2_CORE, x, Y_CORE) for x in xs]
    gW2_b = 0.5 * sum(p["gW2"] for p in per)
    gW1_b = 0.5 * sum(p["gW1"] for p in per)
    gb1_b = 0.5 * sum(p["delta_h"] for p in per)
    gb2_b = 0.5 * sum(p["residual"] for p in per)
    assert np.allclose(gW2_b.ravel(), [-4.0, -2.0])
    assert np.allclose(gW1_b, [[-2.0, 0.0], [-1.0, -1.0]])
    assert np.allclose(gb1_b.ravel(), [-2.0, -1.0])
    assert np.allclose(gb2_b.ravel(), [-2.0])
    W1_b = W1_CORE - 0.01 * gW1_b
    W2_b = W2_CORE - 0.01 * gW2_b
    b1_b = -0.01 * gb1_b
    b2_b = -0.01 * gb2_b
    assert np.allclose(W1_b, [[2.02, -1.0], [1.01, 1.01]])
    assert np.allclose(W2_b.ravel(), [1.04, 1.02])
    assert np.allclose(b1_b.ravel(), [0.02, 0.01])
    assert np.allclose(b2_b.ravel(), [0.02])
    loss_after_b = 0.0
    for x in xs:
        h = W1_b @ x + b1_b
        assert h[1, 0] > 0.0
        yhat = float((W2_b @ relu(h) + b2_b)[0, 0])
        loss_after_b += 0.5 * (yhat - Y_CORE) ** 2
    loss_after_b *= 0.5
    assert np.isclose(loss_after_b, 1.65261002)

    print("core: h=(1,2) a=(1,2) yhat=3 L=2 | delta2=-2 | G_W2=(-2,-4) | delta_h=(-2,-2) | G_W1=all -2")
    print("core update: W1'=[[2.02,-0.98],[1.02,1.02]] W2'=(1.02,1.04) | h'=(1.04,2.04) yhat'=3.1824 L'=1.65183488")
    print("second: h=(3,0) mask=(1,0) G_W2=(-6,0) G_W1=[[-2,2],[0,0]] | L'=1.57993088")
    print("sigmoid variant: a=(0.7311,0.8808) yhat=1.6119 L=5.7398 G_W1 rows (-0.6661,-0.3557)")
    print("fd: central all six entries to", f"{rel.max():.2e}", "relative error; forward O(h) truncation confirmed")
    print("init n=512: sigma_lin=0.044194 sigma_relu=0.0625; 5.12^10=1.23794e7 std=3518.44; 0.0512^10=1.23794e-13 std=3.51844e-7")
    print("ReLU-depth std after 10 layers: sigma=0.1 -> 109.951; sigma=1/sqrt(512) -> 0.03125; sigma=He -> 1; sigma=0.01 -> 1.0995e-8")
    print("batch example: G_W1=[[-2,0],[-1,-1]] G_W2=(-4,-2) G_b1=(-2,-1) G_b2=-2; mean L'=1.65261002")


# ---------------------------------------------------------------------------
# Figure: independent gradient check and finite-difference error
# ---------------------------------------------------------------------------
def figure_gradient_check():
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2))

    core = forward_backward(W1_CORE, W2_CORE, X_CORE, Y_CORE)
    analytic = np.concatenate([core["gW1"].ravel(), core["gW2"].ravel()])
    labels = [
        r"$W_{1,11}$", r"$W_{1,12}$", r"$W_{1,21}$", r"$W_{1,22}$",
        r"$W_{2,1}$", r"$W_{2,2}$",
    ]
    eps = 1e-5
    numeric = []
    for M in (W1_CORE, W2_CORE):
        for idx in np.ndindex(M.shape):
            plus = M.copy()
            minus = M.copy()
            plus[idx] += eps
            minus[idx] -= eps
            if M is W1_CORE:
                lp = loss_value(plus, W2_CORE, X_CORE, Y_CORE)
                lm = loss_value(minus, W2_CORE, X_CORE, Y_CORE)
            else:
                lp = loss_value(W1_CORE, plus, X_CORE, Y_CORE)
                lm = loss_value(W1_CORE, minus, X_CORE, Y_CORE)
            numeric.append((lp - lm) / (2.0 * eps))
    numeric = np.array(numeric)
    assert np.allclose(numeric, analytic, atol=1e-9)

    xpos = np.arange(len(labels))
    ax1.bar(xpos, analytic, 0.56, color=NAVY, zorder=3)
    ax1.scatter(xpos, numeric, marker="D", s=36, facecolor=TEAL,
                edgecolor="white", linewidth=0.8, zorder=5)
    for xk, val in zip(xpos, analytic):
        ax1.text(xk, val - 0.22, f"{val:.0f}", ha="center", va="top",
                 fontsize=8.6, color=NAVY)
    ax1.axhline(0.0, color=GRAY, lw=0.8)
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(-5.0, 1.0)
    ax1.set_ylabel("gradient entry")
    ax1.set_title(r"(a) Six parameter gradients: analytic vs numerical")
    ax1.text(0.5, 0.955, "bars: backward pass    diamonds: central difference, $h=10^{-5}$",
             transform=ax1.transAxes, ha="center", va="top", fontsize=8.2, color=GRAY)
    polish_axes(ax1)

    # (b) Error against h for one entry: central difference and forward difference.
    hs = np.logspace(-1, -11, 61)
    err_c = []
    err_f = []
    for hh in hs:
        plus = W1_CORE.copy()
        minus = W1_CORE.copy()
        plus[0, 0] += hh
        minus[0, 0] -= hh
        c = (loss_value(plus, W2_CORE, X_CORE, Y_CORE)
             - loss_value(minus, W2_CORE, X_CORE, Y_CORE)) / (2.0 * hh)
        f = (loss_value(plus, W2_CORE, X_CORE, Y_CORE) - core["loss"]) / hh
        err_c.append(abs(c + 2.0))
        err_f.append(abs(f + 2.0))
    err_c = np.maximum(np.array(err_c), 1e-16)
    err_f = np.maximum(np.array(err_f), 1e-16)

    ax2.loglog(hs, err_f, "-o", color=CORAL, lw=1.25, ms=2.6,
               label="forward difference: truncation $O(h)$, slope 1")
    ax2.loglog(hs, err_c, "-s", color=STEEL, lw=1.25, ms=2.6,
               label="central difference: exact truncation here, round-off only")
    # Reference slopes over a short baseline.
    h_ref = np.array([2e-4, 2e-3])
    ax2.loglog(h_ref, 0.5 * h_ref, ":", color=GRAY, lw=1.0)
    ax2.set_xlabel(r"step size $h$")
    ax2.set_ylabel(r"$|\widehat{\partial L/\partial W_{1,11}}-\partial L/\partial W_{1,11}|$")
    ax2.set_xlim(1e-11, 1e-1)
    ax2.set_ylim(2e-16, 2e-2)
    ax2.set_title(r"(b) Error against step size for $W_{1,11}$")
    fig.legend(loc="outside lower center", ncol=2, frameon=False, fontsize=8.2,
               handlelength=1.8, columnspacing=1.2)
    polish_axes(ax2)

    path = save_figure(fig, "lesson10-gradient-check.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure: activation functions and their derivatives (the mask gain)
# ---------------------------------------------------------------------------
def figure_activations():
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.15))
    z = np.linspace(-4.0, 4.0, 801)
    f_relu = relu(z)
    f_sig = sigmoid(z)
    f_tanh = np.tanh(z)

    ax1.plot(z, f_relu, color=NAVY, lw=1.9, label="ReLU")
    ax1.plot(z, f_sig, color=TEAL, lw=1.9, label=r"sigmoid $\sigma$")
    ax1.plot(z, f_tanh, color=GREEN, lw=1.9, label=r"$\tanh$")
    ax1.axhline(0.0, color=GRAY, lw=0.75)
    ax1.axvline(0.0, color=LINE_GRAY, lw=0.7, ls=":")
    ax1.set_xlim(-4.0, 4.0)
    ax1.set_ylim(-1.35, 3.05)
    ax1.set_xlabel(r"pre-activation $z$")
    ax1.set_ylabel(r"activation $f(z)$")
    ax1.set_title(r"(a) Activation functions")
    ax1.legend(loc="upper left", fontsize=8.6, handlelength=1.7)
    polish_axes(ax1)

    d_relu = (z > 0.0).astype(float)
    d_sig = f_sig * (1.0 - f_sig)
    d_tanh = 1.0 - f_tanh**2
    d_leaky = np.where(z > 0.0, 1.0, 0.1)
    ax2.plot(z, d_relu, color=NAVY, lw=2.0, drawstyle="steps-post")
    ax2.plot(z, d_sig, color=TEAL, lw=1.9)
    ax2.plot(z, d_tanh, color=GREEN, lw=1.9)
    ax2.plot(z, d_leaky, color=AMBER, lw=1.2, ls="--")
    ax2.axhline(0.25, color=TEAL, lw=0.8, ls=":")
    ax2.text(2.25, 0.295, "sigmoid maximum 0.25", color=TEAL, fontsize=8.2, ha="center")
    ax2.annotate("", xy=(0.0, 0.25), xytext=(0.0, 0.44),
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8))
    ax2.annotate("tanh", xy=(0.55, 0.76), xytext=(1.55, 1.09),
                 color=GREEN, fontsize=8.2, ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=0.7, shrinkA=1, shrinkB=2))
    ax2.text(-3.9, 0.60, r"leaky ReLU, $\alpha=0.1$", color=AMBER, fontsize=8.0, ha="left")
    ax2.axhline(1.0, color=LINE_GRAY, lw=0.7, ls=":")
    ax2.text(-3.9, 1.07, r"ReLU gain $1$ on $z>0$", color=NAVY, fontsize=8.2, ha="left")
    ax2.text(-3.9, -0.135, r"at $z=0$: ReLU uses $0$, leaky ReLU uses $\alpha$",
             color=GRAY, fontsize=7.6, ha="left")
    ax2.set_xlim(-4.0, 4.0)
    ax2.set_ylim(-0.17, 1.25)
    ax2.set_xlabel(r"pre-activation $z$")
    ax2.set_ylabel(r"local gain $f'(z)$")
    ax2.set_title(r"(b) Derivative: the per-unit gain in the backward pass")
    polish_axes(ax2)

    assert np.isclose(sigmoid(0.0), 0.5)
    assert np.isclose((sigmoid(0.0) * (1.0 - sigmoid(0.0))), 0.25)
    assert np.isclose(1.0 - np.tanh(0.0) ** 2, 1.0)
    assert np.isclose(d_sig.max(), 0.25)
    assert np.isclose(d_tanh.max(), 1.0)
    assert d_relu[z > 0].min() == 1.0 and d_relu[z < 0].max() == 0.0
    sig10 = float(sigmoid(10.0))
    assert np.isclose(sig10 * (1.0 - sig10), 4.5395807735907655e-05)

    path = save_figure(fig, "lesson10-activations.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure: initialisation scale and propagation across depth
# ---------------------------------------------------------------------------
def figure_initialisation():
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.2))
    n = 512
    sig_lin = 1.0 / math.sqrt(n)
    sig_relu = math.sqrt(2.0 / n)
    depths = np.arange(0, 11)

    series = [
        (0.10, CORAL, r"$\sigma_w=0.10$", r"$110$"),
        (sig_relu, GREEN, r"$\sigma_w=\sqrt{2/512}=0.0625$", r"$1$"),
        (sig_lin, AMBER, r"$\sigma_w=1/\sqrt{512}\approx0.0442$", r"$0.031$"),
        (0.01, STEEL, r"$\sigma_w=0.01$", r"$1.1\times10^{-8}$"),
    ]
    for sw, colour, label, end_label in series:
        step = 0.5 * n * sw * sw  # variance multiplier through one ReLU layer
        std = step ** (depths / 2.0)
        ax1.semilogy(depths, std, "-o", color=colour, lw=1.5, ms=3.4, label=label, zorder=3)
        ax1.text(10.25, std[-1], end_label, color=colour, fontsize=8.1, va="center", ha="left")
        assert np.isclose(std[-1], step ** 5.0)
    ax1.axhline(1.0, color=LINE_GRAY, lw=0.8, ls="--", zorder=1)
    ax1.text(0.1, 1.25, "input scale", color=GRAY, fontsize=7.9, va="bottom")
    ax1.set_xlim(-0.25, 12.55)
    ax1.set_ylim(4e-9, 3.5e2)
    ax1.set_xticks(range(0, 11, 2))
    ax1.set_xlabel(r"layer depth $\ell$ (number of ReLU layers)")
    ax1.set_ylabel("activation standard deviation (relative to input)")
    ax1.set_title(r"(a) Propagation in a width-512 ReLU stack")
    ax1.legend(loc="lower left", fontsize=7.7, handlelength=1.6, labelspacing=0.2, borderaxespad=0.3)
    polish_axes(ax1)

    sw = np.logspace(math.log10(0.006), math.log10(0.16), 300)
    ax2.loglog(sw, n * sw**2, color=NAVY, lw=1.7, label=r"linear layer: $n\sigma_w^2$")
    ax2.loglog(sw, 0.5 * n * sw**2, color=GREEN, lw=1.7, label=r"ReLU layer: $\frac{1}{2} n\sigma_w^2$")
    ax2.axhline(1.0, color=LINE_GRAY, lw=0.9, ls="--")
    ax2.text(0.0065, 1.13, "variance preserved", color=GRAY, fontsize=8.0, va="bottom")
    ax2.axvline(sig_lin, color=NAVY, lw=0.8, ls=":")
    ax2.axvline(sig_relu, color=GREEN, lw=0.8, ls=":")
    ax2.scatter([sig_lin], [1.0], color=NAVY, s=26, zorder=5)
    ax2.scatter([sig_relu], [1.0], color=GREEN, s=26, zorder=5)
    ax2.annotate(r"$1/\sqrt{512}$" + "\n" + r"linear", xy=(sig_lin, 1.0),
                 xytext=(0.0115, 0.16), fontsize=7.8, color=NAVY, ha="left",
                 arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.7))
    ax2.annotate(r"$\sqrt{2/512}$" + "\n" + "ReLU", xy=(sig_relu, 1.0),
                 xytext=(0.075, 0.14), fontsize=7.8, color=GREEN, ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=0.7))
    ax2.scatter([0.01, 0.1], [n * 0.01**2, n * 0.1**2], color=CORAL, s=22, zorder=5)
    ax2.scatter([0.01, 0.1], [0.5 * n * 0.01**2, 0.5 * n * 0.1**2], color=CORAL, s=22, zorder=5)
    ax2.text(0.0105, 0.013, "0.051\n(linear)", color=CORAL, fontsize=7.3, ha="left", va="top")
    ax2.text(0.092, 2.2, "5.12", color=CORAL, fontsize=7.3, ha="right", va="bottom")
    ax2.set_xlim(0.006, 0.16)
    ax2.set_ylim(0.006, 15.0)
    ax2.set_xlabel(r"weight standard deviation $\sigma_w$")
    ax2.set_ylabel("variance multiplier per layer (width 512)")
    ax2.set_title(r"(b) One layer's multiplier; $n=512$")
    ax2.legend(loc="upper left", fontsize=7.8, handlelength=1.5, labelspacing=0.2)
    polish_axes(ax2)

    assert np.isclose(0.5 * n * sig_relu**2, 1.0)
    assert np.isclose(n * sig_lin**2, 1.0)
    assert np.isclose(0.5 * n * 0.1**2, 2.56)
    assert np.isclose(0.5 * n * 0.01**2, 0.0256)

    path = save_figure(fig, "lesson10-initialisation.pdf")
    print("wrote", path.name)


if __name__ == "__main__":
    check_ledgers()
    figure_gradient_check()
    figure_activations()
    figure_initialisation()
