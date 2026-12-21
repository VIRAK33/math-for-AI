"""Deterministic vector figures and numerical ledger for Lesson 11 (v2).

Lesson 11: "Gradients of Common Neural Network Layers: formulas and derivations
for five standard layers".

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson11.py

The script writes three vector PDFs beside it:

    lesson11-jacobian.pdf          softmax Jacobian and the p-y cancellation
    lesson11-pairing.pdf           sigmoid slope, CE vs squared error, ratio
    lesson11-batch.pdf             the v1 two-example batch and 1/sqrt(B) noise

(Finite-difference and PyTorch checks of the worked network are also asserted
here and reported in the lesson text.)

All numbers are deterministic.  The ledgers of the v1 sheet, of the worked
two-layer network, of the exercises and of the layer-norm counterexample are
asserted so that the figures and the lesson cannot diverge.  A PyTorch autograd
check, when PyTorch is installed, is asserted to match the analytic gradients;
the finite-difference and the analytic gradients are always checked.
"""
from __future__ import annotations

import os

# Fix the embedded PDF creation date so reruns are byte-for-byte reproducible.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")

import numpy as np

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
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

# Import pyplot only after visual_style has set the backend and cache directory.
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------
def softmax(z):
    """Numerically stable softmax of a 1-D array."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def cross_entropy(z, y):
    """Cross-entropy -sum_k y_k log p_k for one example."""
    p = softmax(z)
    return float(-np.sum(y * np.log(p)))


# ---------------------------------------------------------------------------
# The v1 ledgers and the worked two-layer network
# ---------------------------------------------------------------------------
Z_V1 = np.array([2.0, 1.0, 0.0])
Y_V1 = np.array([1.0, 0.0, 0.0])
P_V1 = softmax(Z_V1)
L_V1 = cross_entropy(Z_V1, Y_V1)
G_V1 = P_V1 - Y_V1

G_BATCH_2 = np.array([0.1, -0.4, 0.3])
G_BATCH_MEAN = 0.5 * (G_V1 + G_BATCH_2)

# Worked two-layer classifier.
A0 = np.array([2.0, -1.0])
W1 = np.array([[1.0, 1.0], [-1.0, 1.0]])
B1 = np.array([0.0, 0.0])
W2 = np.array([[1.0, 2.0], [-1.0, 1.0], [0.5, -0.5]])
B2 = np.array([1.0, 2.0, -0.5])
LAMBDA = 0.01
ETA = 0.1


def forward_network(W1_, b1_, W2_, b2_, a0=A0):
    """Return z1, a1, z2, p, CE, penalty and total loss."""
    z1 = W1_ @ a0 + b1_
    a1 = np.maximum(z1, 0.0)
    z2 = W2_ @ a1 + b2_
    p = softmax(z2)
    ce = float(-np.log(p[0]))
    pen = LAMBDA * (np.sum(W1_ ** 2) + np.sum(W2_ ** 2))
    return z1, a1, z2, p, ce, pen, ce + pen


def backward_network(W1_, b1_, W2_, b2_, a0=A0):
    """Analytic gradients of total loss = CE + LAMBDA*(||W1||^2 + ||W2||^2)."""
    z1, a1, z2, p, ce, pen, total = forward_network(W1_, b1_, W2_, b2_, a0)
    y = np.array([1.0, 0.0, 0.0])
    dz2 = p - y
    dW2 = np.outer(dz2, a1) + 2.0 * LAMBDA * W2_
    db2 = dz2.copy()
    da1 = W2_.T @ dz2
    dz1 = da1 * (z1 > 0)
    dW1 = np.outer(dz1, a0) + 2.0 * LAMBDA * W1_
    db1 = dz1.copy()
    da0 = W1_.T @ dz1
    return {
        "z1": z1, "a1": a1, "z2": z2, "p": p, "ce": ce, "pen": pen, "total": total,
        "dz2": dz2, "dW2": dW2, "db2": db2, "da1": da1, "dz1": dz1,
        "dW1": dW1, "db1": db1, "da0": da0,
    }


def total_loss_from_params(W1_, b1_, W2_, b2_, a0=A0):
    return forward_network(W1_, b1_, W2_, b2_, a0)[-1]


def finite_difference_gradients(W1_, b1_, W2_, b2_, h=1e-6):
    """Central differences for all 15 parameters of the worked network."""
    params = [W1_.copy(), b1_.copy(), W2_.copy(), b2_.copy()]
    out = []
    for arr in params:
        g = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            old = arr[idx]
            arr[idx] = old + h
            lp = total_loss_from_params(*params)
            arr[idx] = old - h
            lm = total_loss_from_params(*params)
            arr[idx] = old
            g[idx] = (lp - lm) / (2.0 * h)
        out.append(g)
    return out


def check_ledger():
    """Assert every number quoted in the lesson text."""
    # --- v1 motivating example -------------------------------------------------
    ev = np.exp(Z_V1)
    assert np.allclose(ev, [7.3890560989, 2.7182818285, 1.0])
    assert np.isclose(ev.sum(), 11.1073379274)
    assert np.allclose(P_V1, [0.6652409558, 0.2447284711, 0.0900305732])
    assert np.isclose(L_V1, 0.4076059644)
    assert np.allclose(G_V1, [-0.3347590442, 0.2447284711, 0.0900305732])
    assert abs(G_V1.sum()) < 1e-15
    assert np.isclose(np.linalg.norm(G_V1), 0.4243361242)
    # the v1 rounded ledger
    assert np.allclose(np.round(P_V1, 3), [0.665, 0.245, 0.090])
    assert round(L_V1, 3) == 0.408
    assert np.allclose(np.round(G_V1, 3), [-0.335, 0.245, 0.090])

    # --- v1 batch example ------------------------------------------------------
    assert abs(G_BATCH_2.sum()) < 1e-15
    assert np.allclose(G_BATCH_MEAN, [-0.1173795221, -0.0776357645, 0.1950152866])
    # the mean of the rounded ledgers, as printed in v1
    rounded_mean = 0.5 * (np.array([-0.335, 0.245, 0.090]) + G_BATCH_2)
    assert np.allclose(rounded_mean, [-0.1175, -0.0775, 0.195])
    assert np.allclose(np.round(G_BATCH_MEAN, 3), [-0.117, -0.078, 0.195])

    # --- v1 third example: sigmoid + target 0 --------------------------------
    p = 0.99
    assert np.isclose(-np.log(1.0 - p), 4.6051701860)
    assert np.isclose(p, 0.99)
    assert np.isclose(p * p, 0.9801)
    assert np.isclose(2.0 * p, 1.98)
    assert np.isclose(p * (1.0 - p), 0.0099)
    g_se = 2.0 * p * p * (1.0 - p)
    assert np.isclose(g_se, 0.019602)
    assert np.isclose(p / g_se, 50.5050505051)
    assert np.isclose(2.0 * (2.0 / 3.0) ** 2 * (1.0 / 3.0), 8.0 / 27.0)

    # --- softmax linear response and multi-class softmax + MSE ---------------
    K = 3
    p_wrong = np.array([0.005, 0.005, 0.99])
    y_wrong = np.array([1.0, 0.0, 0.0])
    J = np.diag(p_wrong) - np.outer(p_wrong, p_wrong)
    d_ce = p_wrong - y_wrong
    d_mse = 2.0 * J @ (p_wrong - y_wrong)
    assert np.allclose(d_ce, [-0.995, 0.005, 0.99])
    assert np.allclose(d_mse, [-0.0197015, -0.0097015, 0.029403])
    assert np.isclose(np.linalg.norm(d_ce), 1.4036203190)
    assert np.isclose(np.linalg.norm(d_mse), 0.0366988367)
    assert np.isclose(np.linalg.norm(d_ce) / np.linalg.norm(d_mse), 38.2469976190)

    # --- worked two-layer network --------------------------------------------
    b = backward_network(W1, B1, W2, B2)
    assert np.allclose(b["z1"], [1.0, -3.0])
    assert np.allclose(b["a1"], [1.0, 0.0])
    assert np.allclose(b["z2"], [2.0, 1.0, 0.0])
    assert np.allclose(b["p"], P_V1)
    assert np.isclose(b["ce"], L_V1)
    assert np.isclose(np.sum(W1 ** 2), 4.0)
    assert np.isclose(np.sum(W2 ** 2), 7.5)
    assert np.isclose(b["pen"], 0.115)
    assert np.isclose(b["total"], 0.5226059644)
    assert np.allclose(b["dz2"], G_V1)
    assert np.allclose(b["da1"], [-0.5344722287, -0.4698049040])
    assert np.allclose(b["dz1"], [-0.5344722287, 0.0])
    assert np.allclose(b["dW1"], [[-1.0489444574, 0.5544722287], [-0.02, 0.02]])
    assert np.allclose(b["db1"], [-0.5344722287, 0.0])
    assert np.allclose(b["dW2"], [[-0.3147590442, 0.04], [0.2247284711, 0.02],
                                  [0.1000305732, -0.01]])
    assert np.allclose(b["db2"], G_V1)
    assert np.allclose(b["da0"], [-0.5344722287, -0.5344722287])

    # central finite differences: every parameter agrees to better than 1e-8
    fd = finite_difference_gradients(W1, B1, W2, B2, h=1e-6)
    fd_err = max(float(np.max(np.abs(g - ga))) for g, ga in
                 zip(fd, [b["dW1"], b["db1"], b["dW2"], b["db2"]]))
    assert fd_err < 1e-8, fd_err
    assert np.isclose(fd[2][0, 0], -0.3147590443, atol=1e-9)
    assert np.isclose(fd[0][1, 1], 0.02, atol=1e-9)

    # PyTorch autograd, when available, must agree with the hand gradients.
    try:
        import torch
    except Exception:  # pragma: no cover - optional dependency
        torch = None
    if torch is not None:
        torch.set_default_dtype(torch.float64)
        tW1 = torch.tensor(W1, requires_grad=True)
        tb1 = torch.tensor(B1, requires_grad=True)
        tW2 = torch.tensor(W2, requires_grad=True)
        tb2 = torch.tensor(B2, requires_grad=True)
        ta0 = torch.tensor(A0)
        tz2 = tW2 @ torch.relu(tW1 @ ta0 + tb1) + tb2
        tloss = torch.nn.functional.cross_entropy(tz2.unsqueeze(0), torch.tensor([0]))
        tloss = tloss + LAMBDA * ((tW1 ** 2).sum() + (tW2 ** 2).sum())
        tloss.backward()
        torch_err = max(
            float(np.max(np.abs(t.grad.detach().numpy() - ga)))
            for t, ga in [(tW1, b["dW1"]), (tb1, b["db1"]), (tW2, b["dW2"]), (tb2, b["db2"])]
        )
        assert torch_err < 1e-10, torch_err
        assert np.isclose(tloss.item(), b["total"])
    else:
        torch_err = None

    # one gradient-descent step with eta = 0.1
    W1n = W1 - ETA * b["dW1"]
    b1n = B1 - ETA * b["db1"]
    W2n = W2 - ETA * b["dW2"]
    b2n = B2 - ETA * b["db2"]
    n = backward_network(W1n, b1n, W2n, b2n)
    assert np.allclose(W1n, [[1.1048944457, 0.9445527771], [-0.998, 0.998]])
    assert np.allclose(b1n, [0.0534472229, 0.0])
    assert np.allclose(W2n, [[1.0314759044, 1.996], [-1.0224728471, 0.998],
                             [0.4899969427, -0.499]])
    assert np.allclose(b2n, [1.0334759044, 1.9755271529, -0.5090030573])
    assert np.allclose(n["z1"], [1.3186833372, -2.994])
    assert np.allclose(n["z2"], [2.3936659923, 0.6272092467, 0.1371477463])
    assert np.allclose(n["p"], [0.7839128336, 0.1340001725, 0.0820869939])
    assert np.isclose(n["total"], 0.3602923560)
    assert np.isclose(n["total"] - b["total"], -0.1623136085)

    # --- sign: the correct descent step versus the v1 prose direction --------
    L_up = cross_entropy(Z_V1 + ETA * G_V1, Y_V1)
    L_down = cross_entropy(Z_V1 - ETA * G_V1, Y_V1)
    assert np.isclose(L_up, 0.4259442507)
    assert np.isclose(L_down, 0.3899276787)
    assert np.isclose(L_down - L_V1, -0.0176782858)
    assert np.isclose(np.sum(G_V1 ** 2), 0.1800611463)

    # --- exercises -------------------------------------------------------------
    p0 = softmax(np.zeros(2))
    assert np.allclose(p0, [0.5, 0.5])
    assert np.isclose(np.log(2.0), 0.6931471806)
    assert np.allclose(p0 - np.array([1.0, 0.0]), [-0.5, 0.5])
    p5 = softmax(np.array([5.0, 0.0]))
    assert np.allclose(p5, [0.9933071491, 0.0066928509])
    assert np.isclose(-np.log(p5[0]), 0.0067153485)
    assert np.allclose(p5 - np.array([1.0, 0.0]), [-0.0066928509, 0.0066928509])

    # MSE conventions: yhat = 2, y = 3, n = 1
    yhat, ytar = 2.0, 3.0
    assert np.isclose(yhat - ytar, -1.0)
    assert np.isclose(2.0 * (yhat - ytar), -2.0)
    assert np.isclose(0.5 * (yhat - ytar) ** 2, 0.5)
    assert np.isclose((yhat - ytar) ** 2, 1.0)

    # L2: ||W||_F = sqrt(50), lambda = 0.01, a coordinate with W_ij = 1
    assert np.isclose(2.0 * LAMBDA * 1.0, 0.02)
    assert np.isclose(2.0 * LAMBDA * np.sqrt(50.0), 0.1414213562)
    assert np.isclose(LAMBDA * 50.0, 0.5)
    assert np.isclose(1.0 - 2.0 * ETA * LAMBDA, 0.998)

    # linear + ReLU exercise
    a = np.array([1.0, 2.0])
    W = np.array([[2.0, -1.0], [1.0, 3.0]])
    bb = np.array([0.5, -1.0])
    z = W @ a + bb
    assert np.allclose(z, [0.5, 6.0])
    da = np.array([1.0, -2.0])
    dz = da * (z > 0)
    assert np.allclose(dz, [1.0, -2.0])
    assert np.allclose(np.outer(dz, a), [[1.0, 2.0], [-2.0, -4.0]])
    assert np.allclose(W.T @ dz, [0.0, -7.0])
    # put the first pre-activation exactly at the kink
    zk = W @ a + np.array([0.0, -1.0])
    assert np.allclose(zk, [0.0, 6.0])
    dz0 = da * (zk > 0)
    dzh = da * (0.5 * (zk == 0) + 1.0 * (zk > 0))
    assert np.allclose(dz0, [0.0, -2.0])
    assert np.allclose(dzh, [0.5, -2.0])

    # binary pairing exercise (p = 0.99 wrong, target 0)
    assert np.isclose(2.0 * p * p * (1.0 - p), 0.019602)
    assert np.isclose((0.99 ** 2), 0.9801)

    # --- layer norm counterexample -------------------------------------------
    x = np.array([1.0, 2.0, 3.0])
    mu = x.mean()
    sigma = np.sqrt(((x - mu) ** 2).mean())
    xhat = (x - mu) / sigma
    dy = np.array([1.0, 0.0, 0.0])
    dxhat = dy
    dx_true = (dxhat - dxhat.mean() - xhat * np.mean(dxhat * xhat)) / sigma
    dx_short = (dxhat - dxhat.mean()) / sigma
    assert np.isclose(mu, 2.0)
    assert np.isclose(sigma, np.sqrt(2.0 / 3.0))
    assert np.allclose(xhat, [-1.2247448714, 0.0, 1.2247448714])
    assert np.allclose(dx_true, [0.2041241452, -0.4082482905, 0.2041241452])
    assert np.allclose(dx_short, [0.8164965809, -0.4082482905, -0.4082482905])
    assert abs(dx_true.sum()) < 1e-15
    assert abs(dx_short.sum()) < 1e-15
    # finite differences confirm the true formula, not the shorthand
    def ln_loss(xx):
        xm = xx.mean()
        xs = np.sqrt(((xx - xm) ** 2).mean())
        return float(np.sum(dy * ((xx - xm) / xs)))
    fd_ln = np.array([(ln_loss(x + 1e-6 * e) - ln_loss(x - 1e-6 * e)) / 2e-6
                      for e in np.eye(3)])
    assert np.allclose(fd_ln, dx_true, atol=1e-8)

    print("v1 core        p =", np.round(P_V1, 6).tolist(), " L =", round(L_V1, 6),
          " g =", np.round(G_V1, 6).tolist())
    print("v1 batch mean  =", np.round(G_BATCH_MEAN, 6).tolist())
    print("worked network CE =", round(b["ce"], 6), " penalty =", b["pen"],
          " total =", round(b["total"], 6))
    print("finite-diff max error over 15 parameters =", f"{fd_err:.3e}")
    print("torch max error =", "n/a" if torch_err is None else f"{torch_err:.3e}")
    print("after eta=0.1 step: loss =", round(n["total"], 6),
          " (change", round(n["total"] - b["total"], 6), ")")
    print("layer-norm true dx =", np.round(dx_true, 6).tolist(),
          "; shorthand =", np.round(dx_short, 6).tolist())


# ---------------------------------------------------------------------------
# Figure: the softmax Jacobian and the cancellation in p - y
# ---------------------------------------------------------------------------
def figure_jacobian():
    p = P_V1
    y = Y_V1
    J = np.diag(p) - np.outer(p, p)
    assert np.allclose(J.sum(axis=1), 0.0, atol=1e-15)
    assert np.allclose(J.T @ (-y / p), p - y, atol=1e-15)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 3.05),
                                   gridspec_kw={"width_ratios": [1.0, 1.22]})
    div_cmap = LinearSegmentedColormap.from_list(
        "math_ai_div", [CORAL, "#F5E9E7", "white", "#DDE8F6", STEEL, NAVY]
    )
    vmax = float(np.max(np.abs(J)))
    im = ax1.imshow(J, cmap=div_cmap, vmin=-vmax, vmax=vmax)
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, f"{J[i, j]:+.4f}", ha="center", va="center",
                     fontsize=8.6, color=("white" if abs(J[i, j]) > 0.62 * vmax else NAVY))
    ax1.set_xticks(range(3), ["$z_1$", "$z_2$", "$z_3$"])
    ax1.set_yticks(range(3), ["$p_1$", "$p_2$", "$p_3$"])
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(2.5, -0.5)
    ax1.set_title(r"(a) Softmax Jacobian $J_{ij}=p_i(\delta_{ij}-p_j)$;"
                  "\neach row sums to 0", fontsize=9.8)
    ax1.grid(False)
    for spine in ax1.spines.values():
        spine.set_visible(False)

    # The two terms of delta_z after the log's 1/p has cancelled the p in J.
    term_a = p * (-y / p)          # = -y
    term_b = p                     # = -p_j sum_i p_i delta_p,i = p_j
    total = term_a + term_b
    assert np.allclose(term_a, -y)
    assert np.allclose(total, p - y)
    x = np.arange(3)
    w = 0.25
    ax2.bar(x - w, term_a, w, color=CORAL, edgecolor=NAVY, linewidth=0.5,
            label=r"$p_j\,\partial L/\partial p_j=-y_j$")
    ax2.bar(x, term_b, w, color=LIGHT_BLUE, edgecolor=STEEL, linewidth=0.7,
            label=r"$-p_j\sum_i p_i\,\partial L/\partial p_i=+p_j$")
    ax2.bar(x + w, total, w, color=NAVY, edgecolor=NAVY, linewidth=0.5,
            label=r"sum $=\delta_{z_j}=p_j-y_j$")
    ax2.axhline(0.0, color=NAVY, linewidth=0.8)
    ax2.text(0 - w, term_a[0] - 0.06, f"{term_a[0]:+.3f}", ha="center", va="top",
             fontsize=7.6, color=CORAL)
    ax2.text(0, term_b[0] + 0.045, f"{term_b[0]:+.3f}", ha="center", va="bottom",
             fontsize=7.6, color=STEEL)
    for j in range(3):
        ax2.text(j + w, total[j] + (0.045 if total[j] >= 0 else -0.06),
                 f"{total[j]:+.3f}", ha="center", va="bottom" if total[j] >= 0 else "top",
                 fontsize=7.8, color=NAVY, fontweight="bold")
    ax2.set_xticks(x, ["class 1", "class 2", "class 3"])
    ax2.set_ylim(-1.25, 1.02)
    ax2.set_ylabel("contribution to the logit gradient")
    ax2.set_title(r"(b) The log-$p$ factor cancels the softmax $p$", fontsize=9.8)
    ax2.legend(loc="upper right", fontsize=7.1, handlelength=1.2,
               borderaxespad=0.15, labelspacing=0.18, framealpha=0.95)
    polish_axes(ax2, grid_axis="y")

    path = save_figure(fig, "lesson11-jacobian.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure: pairing, sign and saturation for a binary sigmoid classifier
# ---------------------------------------------------------------------------
def figure_pairing():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.0, 2.95))

    # (a) sigmoid value and local slope
    z = np.linspace(-6.0, 6.0, 601)
    sig = 1.0 / (1.0 + np.exp(-z))
    dsig = sig * (1.0 - sig)
    assert np.isclose(dsig.max(), 0.25) and np.isclose(z[np.argmax(dsig)], 0.0)
    ax1.plot(z, sig, color=STEEL, lw=1.8, label=r"$p=\sigma(z)$")
    ax1.plot(z, dsig, color=CORAL, lw=1.8, label=r"$\sigma'(z)=p(1-p)$")
    ax1.axhline(0.25, color=GRAY, ls=":", lw=0.9)
    ax1.axvline(0.0, color=GRAY, ls=":", lw=0.8)
    ax1.plot([0.0], [0.25], "o", color=CORAL, ms=4.5, zorder=5)
    ax1.annotate(r"max $\sigma'=1/4$", xy=(0.0, 0.25), xytext=(-5.6, 0.36),
                 fontsize=8.3, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9,
                                 shrinkA=0, shrinkB=2))
    ax1.set_xlim(-6.0, 6.0)
    ax1.set_ylim(-0.04, 1.10)
    ax1.set_xlabel("logit $z$")
    ax1.set_ylabel("probability / slope")
    ax1.set_title(r"(a) Sigmoid and its slope", fontsize=10)
    ax1.legend(loc="upper left", fontsize=7.8, handlelength=1.4,
               borderaxespad=0.2)
    polish_axes(ax1)

    # (b) |dL/dz| for target y = 0; p is the probability put on the wrong class
    p = np.linspace(0.0, 1.0, 600)
    ce_grad = p
    se_grad = 2.0 * p ** 2 * (1.0 - p)
    ax2.plot(p, ce_grad, color=NAVY, lw=1.9, label=r"CE: $|p-y|=p$")
    ax2.plot(p, se_grad, color=CORAL, lw=1.9, label=r"SE on $p$: $2p^2(1-p)$")
    ax2.axvline(0.99, color=GRAY, ls=":", lw=0.9)
    ax2.plot([0.99], [0.99], "o", color=NAVY, ms=4.3, zorder=5)
    ax2.plot([0.99], [0.019602], "o", color=CORAL, ms=4.3, zorder=5)
    ax2.annotate("0.990", xy=(0.99, 0.99), xytext=(0.72, 0.80), fontsize=8.0,
                 color=NAVY, arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.7))
    ax2.annotate("0.0196", xy=(0.99, 0.019602), xytext=(0.55, 0.16), fontsize=8.0,
                 color=CORAL, arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.7))
    ax2.plot([2.0 / 3.0], [8.0 / 27.0], "s", color=CORAL, ms=4.0, zorder=5)
    ax2.annotate(r"max $8/27$" + "\n" + r"at $p=2/3$", xy=(2.0 / 3.0, 8.0 / 27.0),
                 xytext=(0.08, 0.36), fontsize=7.8, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8,
                                 shrinkA=0, shrinkB=2))
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel(r"$p$ on the wrong class (target $y=0$)")
    ax2.set_ylabel(r"$|\partial L/\partial z|$")
    ax2.set_title(r"(b) Wrong-class logit gradient", fontsize=10)
    ax2.legend(loc="upper left", fontsize=7.6, handlelength=1.3,
               borderaxespad=0.15)
    polish_axes(ax2)

    # (c) ratio CE / SE = 1 / (2 p (1-p))
    pp = np.linspace(0.002, 0.998, 800)
    ratio = 1.0 / (2.0 * pp * (1.0 - pp))
    ax3.semilogy(pp, ratio, color=TEAL, lw=1.9)
    ax3.axhline(2.0, color=GRAY, ls=":", lw=0.9)
    ax3.annotate("minimum ratio 2 at $p=1/2$", xy=(0.5, 2.0), xytext=(0.16, 30.0),
                 fontsize=7.9, color=GRAY,
                 arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.7,
                                 shrinkA=0, shrinkB=2))
    for pv, label in [(0.99, "50.5"), (0.999, "500.5")]:
        rv = 1.0 / (2.0 * pv * (1.0 - pv))
        ax3.plot([pv], [rv], "o", color=CORAL, ms=4.2, zorder=5)
        ax3.annotate(label, xy=(pv, rv), xytext=(pv - 0.36, rv * 1.5),
                     fontsize=8.0, color=CORAL,
                     arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.7))
    ax3.set_xlim(-0.01, 1.01)
    ax3.set_ylim(1.2, 3e3)
    ax3.set_xlabel("$p$ on the wrong class")
    ax3.set_ylabel(r"$|g_{\mathrm{CE}}| / |g_{\mathrm{SE}}|$ (log scale)")
    ax3.set_title(r"(c) CE / SE gradient ratio", fontsize=10)
    polish_axes(ax3, grid_axis="y")

    path = save_figure(fig, "lesson11-pairing.pdf")
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure: batch mean of the v1 example and 1/sqrt(B) noise
# ---------------------------------------------------------------------------
def figure_batch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.1),
                                   gridspec_kw={"width_ratios": [1.06, 1.0]})

    g1, g2, gm = G_V1, G_BATCH_2, G_BATCH_MEAN
    assert np.allclose(0.5 * (g1 + g2), gm)
    assert np.allclose(g1 + g2, 2.0 * gm)
    x = np.arange(3)
    w = 0.25
    ax1.bar(x - w, g1, w, color=STEEL, edgecolor=NAVY, linewidth=0.5,
            label=r"example 1: $g_1$")
    ax1.bar(x, g2, w, color=AMBER, edgecolor=NAVY, linewidth=0.5,
            label=r"example 2: $g_2$")
    ax1.bar(x + w, gm, w, color=NAVY, edgecolor=NAVY, linewidth=0.5,
            label=r"mean: $(g_1+g_2)/2$")
    ax1.axhline(0.0, color=NAVY, linewidth=0.8)
    for j in range(3):
        for off, val, col in [(-w, g1[j], STEEL), (0.0, g2[j], AMBER),
                              (w, gm[j], NAVY)]:
            ax1.text(j + off, val + (0.025 if val >= 0 else -0.025), f"{val:+.3f}",
                     ha="center", va="bottom" if val >= 0 else "top",
                     fontsize=7.0, color=col)
    ax1.set_xticks(x, ["class 1", "class 2", "class 3"])
    ax1.set_ylim(-0.55, 0.42)
    ax1.set_ylabel("softmax-CE logit gradient")
    ax1.set_title("(a) Batch mean of the v1 two-example ledger", fontsize=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
               fontsize=7.2, handlelength=1.1, columnspacing=0.9,
               borderaxespad=0.0, labelspacing=0.18)
    polish_axes(ax1, grid_axis="y")

    # IID example: uniform logits z=0, K=3, target uniformly random.
    rng = np.random.default_rng(20261111)
    K = 3
    p0 = np.full(K, 1.0 / K)
    Bs = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    R = 20000
    rms_mean = np.zeros(len(Bs))
    rms_sum = np.zeros(len(Bs))
    for i, B in enumerate(Bs):
        ys = rng.integers(0, K, size=(R, B))
        onehot = np.eye(K)[ys]                      # R x B x K
        grads = p0[None, None, :] - onehot           # per-example CE gradients
        mean_g = grads.mean(axis=1)
        sum_g = grads.sum(axis=1)
        rms_mean[i] = np.sqrt(np.mean(np.sum(mean_g ** 2, axis=1)))
        rms_sum[i] = np.sqrt(np.mean(np.sum(sum_g ** 2, axis=1)))
    # For uniform logits and uniform labels, E[g]=0 and trace(Cov g)=2/3.
    theory_mean = np.sqrt((2.0 / 3.0) / Bs)
    theory_sum = np.sqrt((2.0 / 3.0) * Bs)
    assert np.allclose(rms_mean / theory_mean, 1.0, atol=0.035)
    assert np.allclose(rms_sum / theory_sum, 1.0, atol=0.035)
    assert np.allclose(rms_sum / rms_mean, Bs, rtol=1e-12)

    ax2.loglog(Bs, rms_mean, "o-", color=STEEL, lw=1.4, ms=4.0,
               label=r"mean: $\|G_{\mathrm{mean}}\|_2$")
    ax2.loglog(Bs, rms_sum, "s-", color=CORAL, lw=1.4, ms=4.0,
               label=r"sum: $\|G_{\mathrm{sum}}\|_2$")
    ax2.loglog(Bs, theory_mean, "--", color=STEEL, lw=1.0, alpha=0.75,
               label=r"$\sqrt{2/(3B)}$")
    ax2.loglog(Bs, theory_sum, "--", color=CORAL, lw=1.0, alpha=0.75,
               label=r"$\sqrt{2B/3}$")
    ax2.text(1.45, 0.17, r"mean $\propto B^{-1/2}$", fontsize=8.0, color=STEEL)
    ax2.text(7.0, 6.2, r"sum $\propto B^{+1/2}$", fontsize=8.0, color=CORAL)
    ax2.set_xlabel("batch size $B$ (log scale)")
    ax2.set_ylabel("RMS gradient norm over repeats")
    ax2.set_title(r"(b) IID noise: mean falls as $1/\sqrt{B}$", fontsize=10)
    ax2.legend(loc="upper left", fontsize=7.0, handlelength=1.3,
               borderaxespad=0.15, labelspacing=0.16, framealpha=0.95)
    polish_axes(ax2)

    path = save_figure(fig, "lesson11-batch.pdf")
    print("wrote", path.name)


def main():
    use_style()
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 10.8,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.0,
        }
    )
    check_ledger()
    figure_jacobian()
    figure_pairing()
    figure_batch()


if __name__ == "__main__":
    main()
