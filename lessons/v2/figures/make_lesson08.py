"""Deterministic vector figures and numerical assertions for Lesson 08 (v2).

Lesson 08: "Elementary Differentiation Rules: Power, sum, product, chain,
and exponential-logarithmic rules".

Run from ``lessons/v2`` (the directory containing ``figures/``)::

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson08.py

The script writes five vector PDFs beside itself:

    lesson08-tangent.pdf          tangent, local linearisation and its error
    lesson08-procedure.pdf        annotated product-rule and chain-rule ledgers
    lesson08-activations.pdf      sigmoid, softplus, log-sigmoid and derivatives
    lesson08-kinks.pdf            ReLU, |x| and max: one-sided slopes at kinks
    lesson08-finite-difference.pdf  truncation vs round-off, and kink failure

All numbers are deterministic (there is no randomness).  The script asserts
the numerical claims quoted in the lesson text so that prose, tables and
figures cannot drift apart silently.
"""
from __future__ import annotations

import math
import os

# Fix the embedded timestamp and Matplotlib cache before importing pyplot.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798761600")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.sep, "tmp", "mathai-v2-mpl"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

X0 = 1.0  # base point of the tangent figure and the worked example


# ---------------------------------------------------------------------------
# Elementary functions used throughout the lesson
# ---------------------------------------------------------------------------
def f_main(x):
    """f(x) = x^3 exp(2x)."""
    return x**3 * np.exp(2.0 * x)


def df_main(x):
    """f'(x) = x^2 exp(2x) (3 + 2x)."""
    return x**2 * np.exp(2.0 * x) * (3.0 + 2.0 * x)


def d2f_main(x):
    """f''(x) = exp(2x) (4x^3 + 12x^2 + 6x)."""
    return np.exp(2.0 * x) * (4.0 * x**3 + 12.0 * x**2 + 6.0 * x)


def d3f_main(x):
    """f'''(x) = exp(2x) (8x^3 + 36x^2 + 36x + 6)."""
    return np.exp(2.0 * x) * (8.0 * x**3 + 36.0 * x**2 + 36.0 * x + 6.0)


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def softplus(x):
    """Overflow-safe log(1 + exp(x)) = max(0,x) + log(1 + exp(-|x|))."""
    x = np.asarray(x, dtype=float)
    return np.maximum(0.0, x) + np.log1p(np.exp(-np.abs(x)))


def softplus_naive(x):
    with np.errstate(over="ignore"):
        return np.log(1.0 + np.exp(x))


def log_sigmoid(x):
    """log sigma(x) = -log(1 + exp(-x)) = -softplus(-x)."""
    return -softplus(-x)


def relu(x):
    return np.maximum(0.0, x)


def absval(x):
    return np.abs(x)


def max_kink(x):
    """q(x) = max(x, 2x - 1); kink at x = 1 with one-sided slopes 1 and 2."""
    return np.maximum(x, 2.0 * x - 1.0)


def bce_logit(z, y):
    """Binary cross-entropy with logit z and target y in {0,1}."""
    return softplus(z) - y * z


def softmax(z):
    z = np.asarray(z, dtype=float)
    ez = np.exp(z - np.max(z))
    return ez / np.sum(ez)


def ce_logits(z, y):
    """Softmax cross-entropy with integer class y (0-based)."""
    z = np.asarray(z, dtype=float)
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m))) - z[y]


# ---------------------------------------------------------------------------
# Numerical ledger: every value quoted in the prose is asserted here.
# ---------------------------------------------------------------------------
def check_mathematics():
    e2 = math.e**2
    assert np.isclose(f_main(1.0), e2)
    assert np.isclose(f_main(1.0), 7.38905609893065)
    assert np.isclose(df_main(1.0), 5.0 * e2)
    assert np.isclose(df_main(1.0), 36.945280494653254)
    assert np.isclose(d2f_main(1.0), 22.0 * e2)
    assert np.isclose(d2f_main(1.0), 162.55923417647432)
    assert np.isclose(d3f_main(1.0), 86.0 * e2)
    assert np.isclose(d3f_main(1.0), 635.458824508036)
    assert np.isclose(df_main(0.0), 0.0)

    # Tangent prediction and residual for h = 0.01 at x = 1.
    h = 0.01
    actual = f_main(1.0 + h) - f_main(1.0)
    linear = df_main(1.0) * h
    assert np.isclose(actual, 0.3776876185461626)
    assert np.isclose(linear, 0.36945280494653254)
    assert np.isclose(actual - linear, 0.008234813599630186)
    assert np.isclose(0.5 * d2f_main(1.0) * h**2, 0.008127961708823716)

    # Logarithmic derivative check of x^3 exp(2x) at x = 2.
    x = 2.0
    lhs = df_main(x) / f_main(x)
    rhs = 3.0 / x + 2.0
    assert np.isclose(lhs, rhs)

    # Polynomial warm-up from v1: x^5 and 3x^2 - 4x + 7.
    assert np.isclose(5 * 2.0**4, 80.0)
    assert np.isclose(6 * 1.0 - 4.0, 2.0)

    # Sigmoid, softplus, log-sigmoid and tanh identities.
    for xv in (-4.0, -1.0, 0.0, 1.0, 4.0):
        s = float(sigmoid(xv))
        assert np.isclose(s * (1.0 - s), float(sigmoid(xv + 1e-6) - sigmoid(xv - 1e-6)) / 2e-6, atol=1e-9)
        assert np.isclose(float(softplus(xv)), math.log1p(math.exp(xv)), rtol=1e-12)
        assert np.isclose(float(log_sigmoid(xv)), math.log(s), rtol=1e-12, atol=1e-14)
        assert np.isclose(float(softplus(xv) + log_sigmoid(xv)), xv, atol=1e-14)
        assert np.isclose(1.0 - s, float(sigmoid(-xv)), atol=1e-15)
        assert np.isclose(float(softplus(xv)) - max(0.0, xv), float(np.log1p(np.exp(-abs(xv)))))
        assert float(np.log1p(np.exp(-abs(xv)))) <= math.log(2.0) + 1e-15

    assert np.isclose(float(sigmoid(0.0)), 0.5)
    assert np.isclose(float(sigmoid(0.0) * (1.0 - sigmoid(0.0))), 0.25)
    assert np.isclose(float(softplus(0.0)), math.log(2.0))
    assert np.isclose(float(log_sigmoid(0.0)), -math.log(2.0))
    assert np.isclose(float(sigmoid(1.0)), 0.7310585786300049)
    assert np.isclose(float(sigmoid(1.0) * (1.0 - sigmoid(1.0))), 0.19661193324148185)
    assert np.isclose(float(softplus(2.0)), 2.1269280110429727)
    assert np.isclose(float(log_sigmoid(2.0)), -0.1269280110429727)
    assert np.isclose(1.0 - float(sigmoid(4.0)), 0.01798620996209156)
    assert np.isclose(float(sigmoid(4.0) * (1.0 - sigmoid(4.0))), 0.01766270621329111)

    # tanh'(x) = 1 - tanh^2(x) = 4 sigma(2x)(1 - sigma(2x)); value 1 at 0.
    for xv in (-1.0, 0.0, 0.5, 1.0):
        th = math.tanh(xv)
        s2 = float(sigmoid(2.0 * xv))
        assert np.isclose(1.0 - th**2, 4.0 * s2 * (1.0 - s2), atol=1e-14)
    h = 1e-6
    assert np.isclose((math.tanh(h) - math.tanh(-h)) / (2 * h), 1.0, atol=1e-10)
    assert np.isclose(3.0 * (1.0 - math.tanh(1.5) ** 2), 0.5421199167709457)

    # Overflow and domain caveats.
    with np.errstate(over="ignore"):
        assert np.isinf(np.exp(800.0))
    assert np.isinf(softplus_naive(800.0))
    assert np.isclose(softplus(800.0), 800.0)
    assert np.isclose(softplus(-800.0), 0.0)
    assert np.isclose(float(sigmoid(800.0)), 1.0)
    assert np.isfinite(float(sigmoid(-800.0)))
    # Float64 saturation: beyond |x| ~ 37 the sigmoid rounds to 1, so the
    # computed derivative sigma(1 - sigma) underflows to zero.
    assert float(sigmoid(37.0)) == 1.0
    assert float(sigmoid(37.0) * (1.0 - sigmoid(37.0))) == 0.0
    assert float(sigmoid(-37.0)) > 0.0
    assert np.isclose(float(sigmoid(10.0)), 0.9999546021312976)
    assert np.isclose(float(sigmoid(10.0) * (1.0 - sigmoid(10.0))), 4.5395807735907655e-05)
    # Saturation contrast at z = 10, target y = 0.
    a10 = float(sigmoid(10.0))
    assert np.isclose(0.5 * a10**2, 0.49995460316178086)
    assert np.isclose((a10 - 0.0) * a10 * (1.0 - a10), 4.5393746862988423e-05)
    assert np.isclose(softplus(10.0), 10.000045398899218)
    assert np.isclose(float(sigmoid(10.0)) - 0.0, a10)
    assert math.tanh(20.0) == 1.0

    # One-sided slopes at the kinks, using symmetric and one-sided steps.
    eps = 1e-6
    # ReLU at 0: left 0, right 1, central 1/2.
    assert np.isclose((relu(0 + eps) - relu(0)) / eps, 1.0)
    assert np.isclose((relu(0) - relu(0 - eps)) / eps, 0.0)
    assert np.isclose((relu(eps) - relu(-eps)) / (2 * eps), 0.5)
    # |x| at 0: left -1, right +1, central 0.
    assert np.isclose((absval(eps) - absval(0)) / eps, 1.0)
    assert np.isclose((absval(0) - absval(-eps)) / eps, -1.0)
    assert np.isclose((absval(eps) - absval(-eps)) / (2 * eps), 0.0)
    # q(x)=max(x, 2x-1) at x=1: left 1, right 2.
    assert np.isclose((max_kink(1 + eps) - max_kink(1)) / eps, 2.0)
    assert np.isclose((max_kink(1) - max_kink(1 - eps)) / eps, 1.0)
    # |x^2 - 1| at x=1: left -2, right +2; central difference = h.
    g = lambda t: np.abs(t * t - 1.0)
    assert np.isclose((g(1 + eps) - g(1)) / eps, 2.0, atol=1e-5)
    assert np.isclose((g(1) - g(1 - eps)) / eps, -2.0, atol=1e-5)
    hh = 1e-3
    assert np.isclose((g(1 + hh) - g(1 - hh)) / (2 * hh), hh, rtol=1e-8)

    # Common losses: MSE, BCE and softmax cross-entropy.
    # MSE with residual.
    yhat, y = 2.4, 1.0
    assert np.isclose(0.5 * (yhat - y) ** 2, 0.98)
    assert np.isclose(yhat - y, 1.4)

    # BCE with logits at z = 2.
    assert np.isclose(bce_logit(2.0, 0.0), 2.1269280110429727)
    assert np.isclose(bce_logit(2.0, 1.0), 0.1269280110429727)
    assert np.isclose(float(sigmoid(2.0)) - 0.0, 0.8807970779778823)
    assert np.isclose(float(sigmoid(2.0)) - 1.0, -0.11920292202211769)
    # Probability-form derivative dL/dp = (p - y) / (p(1-p)).
    p = 0.3
    y = 1.0
    dLdp = -y / p + (1.0 - y) / (1.0 - p)
    assert np.isclose(dLdp, (p - y) / (p * (1.0 - p)))
    assert np.isclose(dLdp * p * (1 - p), p - y)

    # Softmax cross-entropy for z = (2, 1, 0), true class index 0 (class 1).
    z = np.array([2.0, 1.0, 0.0])
    pvec = softmax(z)
    assert np.allclose(pvec, [0.66524096, 0.24472847, 0.09003057], atol=1e-8)
    grad = pvec - np.array([1.0, 0.0, 0.0])
    assert np.allclose(grad, [-0.33475904, 0.24472847, 0.09003057], atol=1e-8)
    assert np.isclose(np.sum(grad), 0.0, atol=1e-15)
    assert np.isclose(ce_logits(z, 0), 0.4076059644443806)
    assert np.isclose(-math.log(pvec[0]), 0.4076059644443806)
    assert np.isclose(ce_logits(z, 1), 1.4076059644443806)
    assert np.isclose(ce_logits(z + 2.0, 0), ce_logits(z, 0))
    # Numerical central-difference check of the softmax gradient.
    h = 1e-5
    for j in range(3):
        ej = np.eye(3)[j]
        num = (ce_logits(z + h * ej, 0) - ce_logits(z - h * ej, 0)) / (2 * h)
        assert np.isclose(num, grad[j], atol=1e-8)
    # K = 2 reduction to the sigmoid.
    z2 = 2.0
    p1 = float(sigmoid(z2))
    assert np.isclose(p1, float(softmax(np.array([z2, 0.0]))[0]))
    assert np.isclose(np.logaddexp(0.0, z2) - z2, -math.log(p1))

    # Finite-difference convergence at the smooth point x = 1.
    h = 1e-2
    fd = (f_main(1 + h) - f_main(1)) / h
    cd = (f_main(1 + h) - f_main(1 - h)) / (2 * h)
    assert 0.80 < fd - df_main(1) < 0.85
    assert np.isclose(cd - df_main(1), d3f_main(1) * h**2 / 6.0, rtol=2e-3)
    hs = np.logspace(-12, -0.5, 240)
    fd_err = np.abs((f_main(1 + hs) - f_main(1)) / hs - df_main(1))
    cd_err = np.abs((f_main(1 + hs) - f_main(1 - hs)) / (2 * hs) - df_main(1))
    best = int(np.argmin(cd_err))
    assert 1e-7 < hs[best] < 1e-5
    assert cd_err[best] < 1e-9
    # Round-off eventually dominates both differences as h -> 0.
    assert cd_err[0] > 100 * cd_err[best]
    assert fd_err[0] > 100 * fd_err[int(np.argmin(fd_err))]
    h_small = 1e-3
    fd_small = abs((f_main(1 + h_small) - f_main(1)) / h_small - df_main(1))
    assert np.isclose(fd_small, 0.5 * d2f_main(1) * h_small, rtol=2e-2)

    # Exercise 6/7 numbers.
    assert np.isclose(3 * 4.0**2 - 12 * 4.0 + 11, 11.0)
    assert np.isclose((4 - 1) * (4 - 2) * (4 - 3) * (1 / 3 + 1 / 2 + 1), 11.0)
    assert np.isclose((1 - 2) * (1 - 3), 2.0)
    assert np.isclose((2 - 1) * (2 - 3), -1.0)
    assert np.isclose((3 - 1) * (3 - 2), 2.0)

    print("ledger assertions: all passed")
    print("  f(1)=7.389056, f'(1)=36.945280, f''(1)=162.559234, f'''(1)=635.458825")
    print("  sigma(0)=0.5, sigma'(0)=0.25, S(0)=ln2=0.693147, g'(0)=0.5")
    print(f"  best central difference: h={hs[best]:.3e}, error={cd_err[best]:.3e}")
    print("  softmax p=(0.665241, 0.244728, 0.090031), grad=(-0.334759, 0.244728, 0.090031)")


# ---------------------------------------------------------------------------
# Figure 1: tangent, local linearisation and its error
# ---------------------------------------------------------------------------
def figure_tangent():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    use_style()

    # (a) f(x) = x^3 e^{2x} near x = 1 with its tangent line.
    x = np.linspace(0.78, 1.24, 500)
    ax1.plot(x, f_main(x), color=NAVY, lw=2.1, zorder=4)
    x_tan = np.linspace(0.90, 1.12, 100)
    ax1.plot(
        x_tan,
        f_main(X0) + df_main(X0) * (x_tan - X0),
        color=CORAL,
        lw=1.55,
        ls="--",
        zorder=3,
    )
    h_show = 0.1
    ax1.plot(
        [X0, X0 + h_show],
        [f_main(X0), f_main(X0)],
        color=LINE_GRAY,
        lw=0.9,
        ls=":",
        zorder=2,
    )
    ax1.plot(
        [X0 + h_show, X0 + h_show],
        [f_main(X0), f_main(X0 + h_show)],
        color=LINE_GRAY,
        lw=0.9,
        ls=":",
        zorder=2,
    )
    ax1.scatter([X0], [f_main(X0)], color=STEEL, s=36, zorder=6)
    ax1.scatter([X0 + h_show], [f_main(X0 + h_show)], color=CORAL, s=30, zorder=6)
    # Residual between tangent and curve at x = 1.1.
    tan_at = f_main(X0) + df_main(X0) * h_show
    ax1.annotate(
        "",
        xy=(X0 + h_show, f_main(X0 + h_show)),
        xytext=(X0 + h_show, tan_at),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.1, shrinkA=2, shrinkB=2),
        zorder=5,
    )
    ax1.annotate(
        "residual\n" + r"$=O(h^2)$",
        xy=(X0 + h_show, 0.5 * (tan_at + f_main(X0 + h_show))),
        xytext=(1.135, 9.7),
        fontsize=8.2,
        color=TEAL,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8, shrinkA=1, shrinkB=2),
    )
    ax1.annotate(
        r"$f(1)=e^2\approx7.39$",
        xy=(X0, f_main(X0)),
        xytext=(0.80, 10.0),
        fontsize=8.3,
        color=STEEL,
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.text(
        0.80,
        19.6,
        r"tangent slope" + "\n" + r"$f'(1)=5e^2\approx36.95$",
        fontsize=8.1,
        color=CORAL,
        ha="left",
        va="top",
        fontweight="bold",
    )
    ax1.set_xlim(0.78, 1.26)
    ax1.set_ylim(0.0, 22.5)
    ax1.set_xlabel("input $x$")
    ax1.set_ylabel("$f(x)=x^3e^{2x}$")
    ax1.set_title(r"(a) Tangent at $x=1$")
    polish_axes(ax1)

    # (b) Log-log error of the tangent model and of the secant slope.
    h = np.logspace(-4, -0.7, 240)
    err_lin = np.abs(f_main(X0 + h) - f_main(X0) - df_main(X0) * h)
    err_sec = np.abs((f_main(X0 + h) - f_main(X0)) / h - df_main(X0))
    ax2.loglog(h, err_lin, color=STEEL, lw=2.0, label=r"tangent residual")
    ax2.loglog(h, err_sec, color=CORAL, lw=2.0, label=r"secant slope error")
    href = np.array([1.5e-4, 2.0e-2])
    ax2.loglog(href, 0.5 * d2f_main(X0) * href**2, color=STEEL, ls=":", lw=1.1)
    ax2.loglog(href, 0.5 * d2f_main(X0) * href, color=CORAL, ls=":", lw=1.1)
    ax2.text(1.7e-4, 5.0e-7, r"$\propto h^2$", color=STEEL, fontsize=9.2, ha="left", va="top")
    ax2.text(1.7e-4, 2.2e-2, r"$\propto h$", color=CORAL, fontsize=9.2, ha="left", va="bottom")
    ax2.set_xlabel(r"step $h$")
    ax2.set_ylabel("error")
    ax2.set_title("(b) Error of the local model")
    ax2.set_xlim(8e-5, 0.25)
    ax2.set_ylim(2e-7, 30.0)
    ax2.legend(loc="upper left", fontsize=8.3, handlelength=1.8, borderaxespad=0.35)
    polish_axes(ax2)

    path = save_figure(fig, "lesson08-tangent.pdf")
    plt.close(fig)
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 2: annotated procedure for the two worked derivatives
# ---------------------------------------------------------------------------
def _rule_box(ax, x0, y0, w, h, face, edge, heading, lines, body_size=8.2):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=1.8",
            linewidth=1.15,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
    )
    ax.text(
        x0 + w / 2,
        y0 + h - 5.1,
        heading,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        zorder=3,
    )
    for k, line in enumerate(lines):
        ax.text(
            x0 + w / 2,
            y0 + h - 14.8 - k * 8.6,
            line,
            ha="center",
            va="center",
            fontsize=body_size,
            color=NAVY,
            zorder=3,
        )


def _flow_arrow(ax, x_from, x_to, y, color=GRAY):
    ax.add_patch(
        FancyArrowPatch(
            (x_from, y),
            (x_to, y),
            arrowstyle="-|>",
            mutation_scale=9.5,
            linewidth=1.35,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def figure_procedure():
    use_style()
    fig = plt.figure(figsize=(7.2, 3.5))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    w, h = 21.6, 34.0
    xs = [2.0, 26.8, 51.6, 76.4]

    # Row 1: product rule.
    ax.text(
        2.0,
        97.4,
        r"Product rule: each factor takes a turn as the differentiated one",
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=STEEL,
    )
    row1 = [
        ("1 · split the product", [r"$f=u\,v$", r"$u=x^3,\quad v=e^{2x}$"]),
        ("2 · differentiate each", [r"$u'=3x^2$", r"$v'=2e^{2x}$"]),
        ("3 · add both routes", [r"$f'=u'v+u\,v'$", r"$=3x^2e^{2x}+2x^3e^{2x}$"]),
        ("4 · factor, evaluate", [r"$f'=x^2e^{2x}(3+2x)$", r"$f'(1)=5e^2\approx36.95$"]),
    ]
    for k, (heading, lines) in enumerate(row1):
        face, edge = (AMBER_FILL, AMBER) if k == 3 else (LIGHT_BLUE, STEEL)
        _rule_box(ax, xs[k], 58.5, w, h, face, edge, heading, lines, body_size=7.9 if k == 2 else 8.2)
    for k in range(3):
        _flow_arrow(ax, xs[k] + w + 0.35, xs[k + 1] - 0.35, 58.5 + h / 2)

    # Row 2: chain rule with exp and log.
    ax.text(
        2.0,
        50.0,
        r"Chain rule with exp/log: multiply local slopes along the composition",
        ha="left",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=TEAL,
    )
    row2 = [
        ("1 · compose layers", [r"$g=\log\sigma(x)$", r"$=-\log(1+e^{-x})$"]),
        ("2 · inner and exp", [r"$z=-x,\quad u=1+e^{z}$", r"$z'=-1,\quad u_z=e^{z}$"]),
        ("3 · outer log, chain", [r"$g=-\log u,\; g_u=-1/u$", r"$g'=(-1/u)\,e^{z}\,(-1)$"]),
        (r"4 · simplify with $\sigma$", [r"$g'=\dfrac{e^{-x}}{1+e^{-x}}=1-\sigma(x)$", r"$g'(0)=1-0.5=0.5$"]),
    ]
    for k, (heading, lines) in enumerate(row2):
        face, edge = (AMBER_FILL, AMBER) if k == 3 else (LIGHT_GREEN, TEAL)
        _rule_box(ax, xs[k], 8.5, w, h, face, edge, heading, lines, body_size=7.8 if k in (1, 2) else 8.2)
    for k in range(3):
        _flow_arrow(ax, xs[k] + w + 0.35, xs[k + 1] - 0.35, 8.5 + h / 2)

    path = save_figure(fig, "lesson08-procedure.pdf")
    plt.close(fig)
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 3: sigmoid, softplus, log-sigmoid and their derivatives
# ---------------------------------------------------------------------------
def figure_activations():
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    # (a) sigmoid and its derivative.
    x = np.linspace(-6.0, 6.0, 600)
    s = sigmoid(x)
    ds = s * (1.0 - s)
    ax1.plot(x, s, color=NAVY, lw=2.0, label=r"$\sigma(x)$")
    ax1.plot(x, ds, color=CORAL, lw=2.0, label=r"$\sigma'(x)=\sigma(1-\sigma)$")
    ax1.axhline(0.25, color=LINE_GRAY, ls=":", lw=0.9)
    ax1.scatter([0.0, 0.0], [0.5, 0.25], color=[STEEL, CORAL], s=20, zorder=6)
    ax1.annotate(
        r"max slope $1/4$ at $x=0$",
        xy=(0.0, 0.25),
        xytext=(0.55, 0.43),
        fontsize=8.3,
        color=CORAL,
        arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.text(-5.7, 0.075, r"$\sigma'\to0$", fontsize=8.0, color=CORAL, ha="left", va="center")
    ax1.set_xlim(-6.0, 6.0)
    ax1.set_ylim(-0.04, 1.10)
    ax1.set_xlabel("input $x$")
    ax1.set_ylabel("value or slope")
    ax1.set_title("(a) Sigmoid and its derivative")
    ax1.legend(loc="upper left", fontsize=8.0, handlelength=1.8, borderaxespad=0.3)
    polish_axes(ax1)

    # (b) softplus and log-sigmoid with their derivatives.
    x = np.linspace(-4.5, 4.5, 600)
    S = softplus(x)
    g = log_sigmoid(x)
    Sp = sigmoid(x)
    gp = 1.0 - Sp
    ax2.plot(x, S, color=NAVY, lw=2.0, label=r"$S(x)=\log(1+e^x)$")
    ax2.plot(x, Sp, color=STEEL, lw=1.55, ls="--", label=r"$S'(x)=\sigma(x)$")
    ax2.plot(x, g, color=CORAL, lw=2.0, label=r"$g(x)=\log\sigma(x)$")
    ax2.plot(x, gp, color=AMBER, lw=1.55, ls="--", label=r"$g'(x)=1-\sigma(x)$")
    ax2.plot(x, np.maximum(0.0, x), color=LINE_GRAY, lw=1.0, ls=":", label=r"$\max(0,x)$")
    ax2.axhline(0.0, color=LINE_GRAY, lw=0.6)
    ax2.scatter(
        [0.0, 0.0],
        [math.log(2.0), -math.log(2.0)],
        color=[STEEL, CORAL],
        s=20,
        zorder=6,
    )
    ax2.scatter([0.0], [0.5], color=AMBER, s=20, zorder=6)
    ax2.annotate(
        r"$S'(0)=g'(0)=\frac{1}{2}$",
        xy=(0.0, 0.5),
        xytext=(-4.25, 2.55),
        fontsize=8.2,
        color=AMBER,
        arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax2.set_xlim(-4.5, 4.5)
    ax2.set_ylim(-4.6, 4.6)
    ax2.set_xlabel("input $x$")
    ax2.set_ylabel("value or slope")
    ax2.set_title("(b) Softplus, log-sigmoid and slopes")
    ax2.legend(
        loc="lower right",
        fontsize=6.9,
        handlelength=1.6,
        labelspacing=0.18,
        borderaxespad=0.25,
    )
    polish_axes(ax2)

    path = save_figure(fig, "lesson08-activations.pdf")
    plt.close(fig)
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 4: kinks and one-sided slopes
# ---------------------------------------------------------------------------
def figure_kinks():
    use_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 2.55))

    # (a) ReLU.
    x = np.linspace(-2.1, 2.1, 600)
    ax1.plot(x, relu(x), color=NAVY, lw=2.1, zorder=3)
    ax1.scatter([0.0], [0.0], color=CORAL, s=34, zorder=5)
    ax1.text(-1.85, 0.34, "left slope $0$", fontsize=8.2, color=STEEL, ha="left")
    ax1.text(0.28, 0.42, "right slope $1$", fontsize=8.2, color=CORAL, ha="left")
    ax1.text(
        0.0,
        2.18,
        r"at $0$: subgradients $[0,1]$",
        fontsize=8.2,
        color=NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=SOFT_BLUE, edgecolor="none"),
    )
    ax1.set_xlim(-2.1, 2.1)
    ax1.set_ylim(-0.30, 2.48)
    ax1.set_xlabel("$x$")
    ax1.set_ylabel(r"$\mathrm{ReLU}(x)$")
    ax1.set_title("(a) ReLU: slopes 0 and 1", fontsize=9.4)
    polish_axes(ax1)

    # (b) |x|.
    ax2.plot(x, absval(x), color=NAVY, lw=2.1, zorder=3)
    ax2.scatter([0.0], [0.0], color=CORAL, s=34, zorder=5)
    ax2.text(-1.98, 0.58, "left slope $-1$", fontsize=8.2, color=STEEL, ha="left")
    ax2.text(0.72, 0.50, "right slope $+1$", fontsize=8.2, color=CORAL, ha="left")
    ax2.text(
        0.0,
        2.18,
        r"at $0$: subgradients $[-1,1]$",
        fontsize=8.2,
        color=NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=SOFT_BLUE, edgecolor="none"),
    )
    ax2.set_xlim(-2.1, 2.1)
    ax2.set_ylim(-0.30, 2.48)
    ax2.set_xlabel("$x$")
    ax2.set_ylabel(r"$|x|$")
    ax2.set_title(r"(b) $|x|$: slopes $-1$ and $+1$", fontsize=9.4)
    polish_axes(ax2)

    # (c) max(x, 2x - 1).
    x = np.linspace(-0.4, 2.5, 600)
    ax3.plot(x, x, color=LINE_GRAY, lw=1.1, ls=":", zorder=1)
    ax3.plot(x, 2.0 * x - 1.0, color=LINE_GRAY, lw=1.1, ls="--", zorder=1)
    ax3.plot(x, max_kink(x), color=NAVY, lw=2.1, zorder=3)
    ax3.scatter([1.0], [1.0], color=CORAL, s=34, zorder=5)
    ax3.annotate(
        "left slope $1$",
        xy=(0.72, 0.72),
        xytext=(-0.32, 2.05),
        fontsize=8.2,
        color=STEEL,
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax3.annotate(
        "right slope $2$",
        xy=(1.62, 2.24),
        xytext=(1.35, 3.45),
        fontsize=8.2,
        color=CORAL,
        arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax3.text(
        0.85,
        4.22,
        r"at $x=1$ tie: $[1,2]$",
        fontsize=8.1,
        color=NAVY,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=SOFT_BLUE, edgecolor="none"),
    )
    ax3.set_xlim(-0.4, 2.5)
    ax3.set_ylim(-0.7, 4.6)
    ax3.set_xlabel("$x$")
    ax3.set_ylabel(r"$\max(x,2x-1)$")
    ax3.set_title(r"(c) $\max(x,2x-1)$: slopes 1, 2", fontsize=9.4)
    polish_axes(ax3)

    path = save_figure(fig, "lesson08-kinks.pdf")
    plt.close(fig)
    print("wrote", path.name)


# ---------------------------------------------------------------------------
# Figure 5: finite differences -- convergence and kink failure
# ---------------------------------------------------------------------------
def figure_finite_difference():
    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05))

    # (a) Forward and central errors at the smooth point x = 1.
    h = np.logspace(-12, -0.5, 240)
    fd_err = np.abs((f_main(X0 + h) - f_main(X0)) / h - df_main(X0))
    cd_err = np.abs((f_main(X0 + h) - f_main(X0 - h)) / (2 * h) - df_main(X0))
    ax1.loglog(h, fd_err, color=CORAL, lw=1.9, label=r"forward $\,(f(1+h)-f(1))/h$")
    ax1.loglog(h, cd_err, color=STEEL, lw=1.9, label=r"central $\,(f(1+h)-f(1-h))/(2h)$")
    href = np.array([2e-6, 2e-2])
    ax1.loglog(href, 0.5 * d2f_main(X0) * href, color=CORAL, ls=":", lw=0.9, alpha=0.8)
    ax1.loglog(href, d3f_main(X0) * href**2 / 6.0, color=STEEL, ls=":", lw=0.9, alpha=0.8)
    ax1.text(3e-6, 1.2e-4, r"$\propto h$", color=CORAL, fontsize=8.4)
    ax1.text(3e-6, 2.0e-9, r"$\propto h^2$", color=STEEL, fontsize=8.4)
    ax1.annotate(
        "round-off grows\nas $h\\to0$",
        xy=(2.0e-11, 2.5e-4),
        xytext=(1.4e-12, 2.5e-11),
        fontsize=7.9,
        color=GRAY,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.7, shrinkA=1, shrinkB=2),
    )
    best = int(np.argmin(cd_err))
    ax1.scatter([h[best]], [cd_err[best]], color=STEEL, s=20, zorder=6)
    ax1.annotate(
        f"best central: $h\\approx{h[best]:.1e}$\n" + f"error $\\approx{cd_err[best]:.1e}$",
        xy=(h[best], cd_err[best]),
        xytext=(1.5e-5, 1.2e-11),
        fontsize=7.7,
        color=STEEL,
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.8, shrinkA=1, shrinkB=3),
    )
    ax1.set_xlim(1e-12, 0.5)
    ax1.set_ylim(1e-12, 1e3)
    ax1.set_xlabel(r"step $h$")
    ax1.set_ylabel("absolute error in $f'(1)$")
    ax1.set_title("(a) Smooth point: truncation vs round-off", fontsize=9.4)
    ax1.legend(loc="upper left", fontsize=7.3, handlelength=1.6, borderaxespad=0.3)
    polish_axes(ax1)

    # (b) At a kink, symmetric differences average the one-sided slopes.
    groups = ["ReLU at $0$", "$|x|$ at $0$"]
    left = [0.0, -1.0]
    central = [0.5, 0.0]
    right = [1.0, 1.0]
    pos = np.arange(2)
    width = 0.24
    ax2.bar(pos - width, left, width, color=STEEL, edgecolor="white", linewidth=0.6,
            label="backward / left slope")
    ax2.bar(pos, central, width, color=AMBER, edgecolor="white", linewidth=0.6,
            label=r"central $(f(h)-f(-h))/(2h)$")
    ax2.bar(pos + width, right, width, color=CORAL, edgecolor="white", linewidth=0.6,
            label="forward / right slope")
    ax2.axhline(0.0, color=NAVY, lw=0.8)
    for k, (lval, cval, rval) in enumerate(zip(left, central, right)):
        for dx, val, col in ((-width, lval, STEEL), (0.0, cval, AMBER), (width, rval, CORAL)):
            dy = 0.06 if val >= 0 else -0.06
            ax2.text(
                pos[k] + dx,
                val + dy,
                f"{val:g}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8.2,
                color=col,
                fontweight="bold",
            )
    ax2.set_xticks(pos, groups, fontsize=9.0)
    ax2.set_xlim(-0.52, 1.52)
    ax2.set_ylim(-1.45, 1.62)
    ax2.set_ylabel("slope estimate")
    ax2.set_title("(b) Kink: symmetric difference is an average", fontsize=9.4)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        fontsize=6.6,
        handlelength=1.2,
        columnspacing=0.8,
        borderaxespad=0.0,
    )
    polish_axes(ax2, grid_axis="y")

    path = save_figure(fig, "lesson08-finite-difference.pdf")
    plt.close(fig)
    print("wrote", path.name)


def main():
    check_mathematics()
    figure_tangent()
    figure_procedure()
    figure_activations()
    figure_kinks()
    figure_finite_difference()


if __name__ == "__main__":
    main()
