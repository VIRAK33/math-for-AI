"""Deterministic numerical and conceptual figures for Lesson 20 (v2).

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson20.py

The script writes four vector PDFs beside itself:

* ``lesson20-concept.pdf``   trajectories of five optimisers on a kappa=100 valley;
* ``lesson20-bias.pdf``      Adam's bias correction and the worst-case update bound;
* ``lesson20-stepsize.pdf``  batch-noise floor and noisy step-size response;
* ``lesson20-cost.pdf``      optimiser state memory for a 7B-parameter model.

The two-step worked example, the bias-correction numbers, the update bound,
the memory ledger and the noisy step-size ordering are asserted, so rerunning
the script is an independent check of every number quoted in the lesson.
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
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Shared worked-example constants (the v1 numbers are preserved).
ETA = 0.1
BETA = 0.9
B1 = 0.9
B2 = 0.999
LAMBDA = 0.01
EPS = 1e-8

# 7B-parameter model, decimal GB (1 GB = 10^9 bytes).
P7 = 7.0e9
GB = 1.0e9
BF16 = 2.0
FP32 = 4.0

# Palette-only shading for the valley contours.
VALLEY_CMAP = LinearSegmentedColormap.from_list(
    "l20_valley", ["#FFFFFF", "#F2F6FC", "#DCE8F7", LIGHT_BLUE]
)


# ---------------------------------------------------------------------------
# Optimiser recurrences (all deterministic; used by the lesson and figures)
# ---------------------------------------------------------------------------
def run_optimiser(
    method: str,
    w0,
    grad,
    eta: float,
    steps: int,
    *,
    beta: float = BETA,
    b1: float = B1,
    b2: float = B2,
    eps: float = EPS,
    lam_w: float = 0.0,
) -> np.ndarray:
    """Return the trajectory ``w_0, ..., w_steps`` for a scalar or vector problem."""
    w = np.asarray(w0, dtype=float).copy()
    out = [w.copy()]
    u = np.zeros_like(w)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t in range(1, steps + 1):
        g = np.asarray(grad(w), dtype=float)
        if method == "sgd":
            w = w - eta * g
        elif method == "momentum":
            u = beta * u + g
            w = w - eta * u
        elif method == "nesterov":
            look = w - eta * beta * u
            u = beta * u + np.asarray(grad(look), dtype=float)
            w = w - eta * u
        elif method in ("adam", "adamw"):
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * g * g
            mhat = m / (1.0 - b1**t)
            vhat = v / (1.0 - b2**t)
            adaptive = eta * mhat / (np.sqrt(vhat) + eps)
            if method == "adamw":
                # Decoupled decay acts on the old weight w_t, as in PyTorch AdamW.
                w = w - eta * lam_w * w - adaptive
            else:
                w = w - adaptive
        else:  # pragma: no cover - guarded by callers
            raise ValueError(method)
        out.append(w.copy())
    return np.array(out)


# ---------------------------------------------------------------------------
# Worked-example ledger and independent assertions
# ---------------------------------------------------------------------------
def worked_example() -> None:
    """Verify the two-step ledger of Section 3 (w0=1, g=2, eta=0.1)."""
    w0 = np.array([1.0])
    g = lambda _w: np.array([2.0])  # constant gradient for two steps

    sgd = run_optimiser("sgd", w0, g, ETA, 2, eps=0.0)
    mom = run_optimiser("momentum", w0, g, ETA, 2, beta=BETA, eps=0.0)
    nag = run_optimiser("nesterov", w0, g, ETA, 2, beta=BETA, eps=0.0)
    adam = run_optimiser("adam", w0, g, ETA, 2, b1=B1, b2=B2, eps=0.0)
    adamw = run_optimiser("adamw", w0, g, ETA, 2, b1=B1, b2=B2, eps=0.0, lam_w=LAMBDA)

    assert np.allclose(sgd[:, 0], [1.0, 0.8, 0.6]), sgd
    assert np.allclose(mom[:, 0], [1.0, 0.8, 0.42]), mom
    assert np.allclose(nag[:, 0], mom[:, 0]), (nag, mom)
    assert np.allclose(adam[:, 0], [1.0, 0.9, 0.8]), adam
    assert np.allclose(adamw[:, 0], [1.0, 0.899, 0.798101]), adamw

    # The Adam moments at t=1 and t=2, checked independently.
    m1, v1 = 0.1 * 2.0, 0.001 * 4.0
    m2, v2 = B1 * m1 + 0.1 * 2.0, B2 * v1 + 0.001 * 4.0
    assert np.isclose(m1, 0.2) and np.isclose(v1, 0.004)
    assert np.isclose(m2, 0.38) and np.isclose(v2, 0.007996)
    assert np.isclose(m1 / (1 - B1), 2.0) and np.isclose(v1 / (1 - B2), 4.0)
    assert np.isclose(m2 / (1 - B1**2), 2.0) and np.isclose(v2 / (1 - B2**2), 4.0)

    # AdamW: adaptive part 0.1 and decoupled decay 0.001, then 0.000899.
    assert np.isclose(1.0 - 0.1 - 0.1 * LAMBDA * 1.0, 0.899)
    assert np.isclose(0.899 - 0.1 - 0.1 * LAMBDA * 0.899, 0.798101)

    # The epsilon convention: sqrt(vhat) + eps, not sqrt(vhat + eps).
    adam_eps = run_optimiser("adam", w0, g, ETA, 1, b1=B1, b2=B2, eps=EPS)
    assert np.isclose(adam_eps[1, 0], 0.9000000005, atol=1e-12)
    # Partial bias correction (correct v only) gives the 0.1*eta first step.
    assert np.isclose((0.1 * 2.0) / np.sqrt(4.0), 0.1)
    # AdamW half-life and the decay factor after 10^5 steps.
    assert np.isclose(np.log(2.0) / (-np.log(1.0 - ETA * LAMBDA)), 692.80054918, atol=1e-6)
    assert np.isclose((1.0 - ETA * LAMBDA) ** 100000, 3.53852769e-44, rtol=1e-6)

    print("[worked example]")
    print("  SGD       w1=0.800000  w2=0.600000")
    print("  Momentum  u1=2.000000  w1=0.800000  u2=3.800000  w2=0.420000")
    print("  Nesterov  identical to momentum for a constant gradient")
    print("  Adam      m1=0.200000 v1=0.004000 -> ratio 1 -> w1=0.900000")
    print("            m2=0.380000 v2=0.007996 -> ratio 1 -> w2=0.800000")
    print("  AdamW     w1=0.899000  w2=0.798101")
    print("  with eps=1e-8, g=2: Adam w1=0.9000000005 (ratio 1-5e-9)")
    print("  AdamW half-life 692.801 steps; 0.999^100000 = 3.538528e-44")


# ---------------------------------------------------------------------------
# Figure 1: five optimisers on an ill-conditioned quadratic
# ---------------------------------------------------------------------------
def figure_concept() -> Path:
    lam = np.array([1.0, 100.0])
    wstar = np.array([0.8, -0.6])
    w0 = np.array([-1.4, 1.2])
    steps = 120
    grad = lambda w: lam * (w - wstar)

    lanes = [
        ("SGD", "sgd", 0.015, NAVY, "-"),
        ("Momentum", "momentum", 0.02, CORAL, "-"),
        ("Nesterov", "nesterov", 0.01, AMBER, "-"),
        ("Adam", "adam", 0.05, TEAL, "-"),
        ("AdamW", "adamw", 0.05, PURPLE, "--"),
    ]
    trajectories = {}
    for name, method, eta, _color, _ls in lanes:
        kw = {"lam_w": 0.1} if method == "adamw" else {}
        trajectories[name] = run_optimiser(method, w0, grad, eta, steps, **kw)

    # Assertions on the endpoints quoted in the text and caption.
    final = {name: tr[-1] for name, tr in trajectories.items()}
    assert np.isclose(final["SGD"][0], 0.44126782, atol=1e-6), final["SGD"]
    assert np.isclose(final["Momentum"][0], 0.80402537, atol=1e-6), final["Momentum"]
    assert np.isclose(final["Nesterov"][0], 0.80245946, atol=1e-6), final["Nesterov"]
    assert np.isclose(final["Adam"][0], 0.80165265, atol=1e-6), final["Adam"]
    assert np.isclose(final["AdamW"][0], 0.74092538, atol=1e-6), final["AdamW"]
    assert abs(final["AdamW"][0] - wstar[0]) > 10 * abs(final["Adam"][0] - wstar[0])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.25), gridspec_kw={"width_ratios": [1.12, 1.0]})

    x = np.linspace(-2.25, 2.35, 360)
    y = np.linspace(-2.75, 2.65, 360)
    X, Y = np.meshgrid(x, y)
    Z = 0.5 * (lam[0] * (X - wstar[0]) ** 2 + lam[1] * (Y - wstar[1]) ** 2)
    levels = np.geomspace(0.02, 200.0, 44)
    ax.contourf(X, Y, Z, levels=levels, cmap=VALLEY_CMAP, alpha=0.95, zorder=0)
    ax.contour(X, Y, Z, levels=levels[::5], colors=STEEL, linewidths=0.5, alpha=0.35, zorder=1)

    for name, _method, _eta, color, ls in lanes:
        tr = trajectories[name]
        ax.plot(
            tr[:, 0], tr[:, 1], color=color, ls=ls, lw=1.55, zorder=4,
            marker="o", ms=2.6, markevery=12, alpha=0.95, label=name,
        )
    ax.plot([wstar[0]], [wstar[1]], marker="*", ms=13, color=AMBER,
            markeredgecolor="white", markeredgewidth=0.7, zorder=8)
    ax.plot([w0[0]], [w0[1]], marker="o", ms=5.5, color=NAVY, zorder=9)
    ax.annotate("start", (w0[0], w0[1]), xytext=(8, 8), textcoords="offset points",
                fontsize=8, color=NAVY, fontweight="bold")
    ax.annotate(r"$w^\star$", (wstar[0], wstar[1]), xytext=(7, -12),
                textcoords="offset points", fontsize=9, color=NAVY, fontweight="bold")
    ax.set_xlim(-2.25, 2.35)
    ax.set_ylim(-2.75, 2.65)
    ax.set_xlabel(r"$w_1$ (curvature $1$)")
    ax.set_ylabel(r"$w_2$ (curvature $100$)")
    ax.set_title("Trajectories on $f=\\frac{1}{2}[(w_1-0.8)^2+100(w_2+0.6)^2]$", fontsize=10)
    ax.legend(loc="upper right", ncol=2, fontsize=8, handlelength=2.1,
              columnspacing=0.9, borderaxespad=0.3)
    polish_axes(ax, grid_axis=None)

    for name, _method, _eta, color, ls in lanes:
        tr = trajectories[name]
        ax2.semilogy(np.arange(steps + 1), np.abs(tr[:, 0] - wstar[0]), color=color,
                     ls=ls, lw=1.55, label=name)
    ax2.set_xlabel("step $t$")
    ax2.set_ylabel(r"distance along the flat coordinate $|w_{1,t}-0.8|$")
    ax2.set_title("Slow-mode progress", fontsize=10)
    ax2.set_xlim(0, steps)
    ax2.set_ylim(1e-3, 3.0)
    ax2.grid(True, which="major", axis="both")
    polish_axes(ax2, grid_axis="both")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, handlelength=2.0,
               columnspacing=0.8, borderaxespad=0.3)

    print("[trajectories]")
    for name in final:
        print(f"  {name:9s} final w=({final[name][0]:.6f}, {final[name][1]:.6f})")
    return save_figure(fig, "lesson20-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: Adam bias correction and the worst-case update bound
# ---------------------------------------------------------------------------
def update_bound(t: np.ndarray, b1: float = B1, b2: float = B2) -> np.ndarray:
    """Tight bound sqrt(sum_k p_k^2/q_k) on |mhat|/sqrt(vhat) at step t."""
    c1 = (1.0 - b1) / (1.0 - b1**t)
    c2 = (1.0 - b2) / (1.0 - b2**t)
    r = b1 * b1 / b2
    return np.sqrt(c1 * c1 / c2 * (1.0 - r**t) / (1.0 - r))


def figure_bias() -> Path:
    t = np.arange(1, 401)
    uncorrected = (1.0 - B1**t) / np.sqrt(1.0 - B2**t)
    assert np.isclose(uncorrected[0], 3.1622776601683795, atol=1e-12)
    t_peak = int(t[np.argmax(uncorrected)])
    peak = float(uncorrected.max())
    assert t_peak == 12 and np.isclose(peak, 6.56852025246924, atol=1e-10)

    tt = np.geomspace(1.0, 1e5, 500)
    bound = update_bound(tt)
    limit = np.sqrt((1.0 - B1) ** 2 / (1.0 - B2) / (1.0 - B1 * B1 / B2))
    assert np.isclose(limit, 7.2702918, atol=1e-6)
    assert np.isclose(bound[0], 1.0, atol=1e-12)
    assert np.isclose(update_bound(1000.0), 5.7811602, atol=1e-6)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95))

    ax.semilogx(t, uncorrected, color=CORAL, lw=1.9, label="uncorrected $m_t/\\sqrt{v_t}$")
    ax.axhline(1.0, color=NAVY, lw=1.4, ls="--", label="bias-corrected $\\hat m_t/\\sqrt{\\hat v_t}=1$")
    ax.scatter([1, t_peak], [uncorrected[0], peak], color=[CORAL, CORAL], s=26, zorder=5)
    ax.annotate(f"$t=1$: {uncorrected[0]:.3f}", (1, uncorrected[0]), xytext=(8, -16),
                textcoords="offset points", fontsize=8, color=GRAY)
    ax.annotate(f"peak {peak:.3f} at $t={t_peak}$", (t_peak, peak), xytext=(12, -2),
                textcoords="offset points", fontsize=8, color=GRAY)
    ax.set_xlim(1, 400)
    ax.set_ylim(0.0, 7.4)
    ax.set_xlabel("step $t$")
    ax.set_ylabel("uncorrected step $|m_t|/\\sqrt{v_t}$")
    ax.set_title("(a) Constant gradient $g=1$: the uncorrected transient", fontsize=10)
    ax.legend(loc="lower left", fontsize=8)
    polish_axes(ax, grid_axis="both")

    ax2.semilogx(tt, bound, color=STEEL, lw=1.9, label="tight worst-case bound $B_t$")
    ax2.axhline(limit, color=CORAL, lw=1.3, ls="--", label=f"limit {limit:.3f}")
    ax2.axhline(1.0, color=NAVY, lw=1.1, ls=":", label="$B=1$ when $\\beta_1=\\beta_2$")
    ax2.scatter([1.0, 1000.0], [1.0, update_bound(1000.0)], color=STEEL, s=24, zorder=5)
    ax2.annotate("1.000 at $t=1$", (1.0, 1.0), xytext=(6, -13),
                 textcoords="offset points", fontsize=8, color=GRAY)
    ax2.annotate(f"{update_bound(1000.0):.3f} at $t=1000$", (1000.0, update_bound(1000.0)),
                 xytext=(-10, 10), textcoords="offset points", fontsize=8, color=GRAY, ha="right")
    ax2.set_xlim(1, 1e5)
    ax2.set_ylim(0.0, 8.1)
    ax2.set_xlabel("step $t$")
    ax2.set_ylabel("worst-case $|\\hat m_t|/\\sqrt{\\hat v_t}$")
    ax2.set_title("(b) $\\beta_1=0.9$, $\\beta_2=0.999$: the bound is not 1", fontsize=10)
    ax2.legend(loc="upper left", fontsize=8)
    polish_axes(ax2, grid_axis="both")

    print("[bias correction]")
    print(f"  uncorrected at t=1: {uncorrected[0]:.6f}; peak {peak:.6f} at t={t_peak}")
    print(f"  corrected constant-gradient ratio: 1 at every t")
    print(f"  update bound: t=1 -> 1; t=1000 -> {update_bound(1000.0):.6f}; limit {limit:.6f}")
    return save_figure(fig, "lesson20-bias.pdf")


# ---------------------------------------------------------------------------
# Figure 3: batch-noise floor and noisy step-size response
# ---------------------------------------------------------------------------
def _noise_floor(eta: np.ndarray, batch: np.ndarray, lam: float = 1.0, sigma2: float = 1.0) -> np.ndarray:
    return np.sqrt(eta * sigma2 / (lam * batch * (2.0 - eta * lam)))


def _noisy_loss(method: str, eta: float, seeds=range(12), steps: int = 100,
                w0: float = -1.4, wstar: float = 0.8, sigma: float = 1.0) -> float:
    """Average loss over the last 20 steps and over fixed seeds for a noisy 1D quadratic."""
    losses = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        w = w0
        u = m = v = 0.0
        tail = []
        for t in range(1, steps + 1):
            g = (w - wstar) + rng.normal(0.0, sigma)
            if method == "sgd":
                w = w - eta * g
            elif method == "momentum":
                u = BETA * u + g
                w = w - eta * u
            elif method == "adam":
                m = B1 * m + (1 - B1) * g
                v = B2 * v + (1 - B2) * g * g
                w = w - eta * (m / (1 - B1**t)) / (np.sqrt(v / (1 - B2**t)) + EPS)
            if not np.isfinite(w) or abs(w) > 1e6:
                tail = [np.inf] * 20
                break
            if t > steps - 20:
                tail.append(0.5 * (w - wstar) ** 2)
        losses.append(float(np.mean(tail)))
    return float(np.mean(losses))


def figure_stepsize() -> Path:
    batch = np.geomspace(1.0, 1000.0, 320)
    eta0 = 0.01
    fixed = _noise_floor(np.full_like(batch, eta0), batch)
    linear = _noise_floor(np.minimum(eta0 * batch, 1.9), batch)
    root = _noise_floor(np.minimum(eta0 * np.sqrt(batch), 1.9), batch)
    baseline = np.sqrt(eta0 / (2.0 - eta0))
    assert np.isclose(fixed[0], baseline, atol=1e-12)
    # B=100 values quoted in the caption.
    assert np.isclose(_noise_floor(np.array([eta0]), np.array([100.0]))[0], 0.0070888121, atol=1e-9)
    assert np.isclose(_noise_floor(np.array([1.0]), np.array([100.0]))[0], 0.1, atol=1e-12)
    assert np.isclose(_noise_floor(np.array([0.1]), np.array([100.0]))[0], 0.0229415734, atol=1e-9)

    etas = np.geomspace(1e-3, 4.0, 72)
    curves = {}
    for method in ("sgd", "momentum", "adam"):
        curves[method] = np.array([_noisy_loss(method, e) for e in etas])
    best = {k: float(etas[int(np.argmin(v))]) for k, v in curves.items()}
    assert best["momentum"] < best["sgd"] < best["adam"], best
    for k in curves:
        assert 0.003 < float(np.min(curves[k])) < 0.02, (k, float(np.min(curves[k])))
        assert np.isfinite(curves[k][0])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))

    ax.loglog(batch, fixed, color=NAVY, lw=1.9, label="fixed $\\eta=0.01$")
    ax.loglog(batch, linear, color=CORAL, lw=1.9, label="linear $\\eta=0.01\\,B$ (capped at $1.9$)")
    ax.loglog(batch, root, color=TEAL, lw=1.9, label="square-root $\\eta=0.01\\sqrt{B}$ (capped)")
    ax.axhline(baseline, color=GRAY, lw=1.0, ls=":", label=f"baseline {baseline:.4f}")
    ax.set_xlabel("batch size $B$")
    ax.set_ylabel("stationary error standard deviation")
    ax.set_title("(a) Noise floor of SGD on $f=\\frac{1}{2}w^2$ ($\\sigma^2=1$)", fontsize=10)
    ax.set_ylim(1e-3, 0.5)
    ax.scatter([190.0], [np.sqrt(1.9 / (190.0 * 0.1))], color=CORAL, s=24, zorder=6)
    ax.annotate("cap $\\eta=1.9$", (190.0, np.sqrt(1.9 / (190.0 * 0.1))),
                xytext=(-8, 9), textcoords="offset points", fontsize=7.8,
                color=GRAY, ha="right")
    ax.legend(loc="lower left", fontsize=7.6)
    polish_axes(ax, grid_axis="both")

    colors = {"sgd": NAVY, "momentum": CORAL, "adam": TEAL}
    labels = {
        "sgd": f"SGD (best $\\eta\\approx{best['sgd']:.3f}$)",
        "momentum": f"Momentum (best $\\eta\\approx{best['momentum']:.4f}$)",
        "adam": f"Adam (best $\\eta\\approx{best['adam']:.3f}$)",
    }
    for method in ("sgd", "momentum", "adam"):
        y = np.clip(curves[method], 1e-3, 1e2)
        ax2.loglog(etas, y, color=colors[method], lw=1.8, label=labels[method])
        j = int(np.argmin(curves[method]))
        ax2.scatter([etas[j]], [max(curves[method][j], 1e-3)], color=colors[method],
                    s=30, zorder=6, edgecolor="white", linewidth=0.6)
    ax2.set_xlabel("step size $\\eta$")
    ax2.set_ylabel("average loss over the last 20 of 100 steps")
    ax2.set_title("(b) Noisy 1D quadratic, 12 fixed seeds", fontsize=10)
    ax2.set_xlim(1e-3, 4.0)
    ax2.set_ylim(1e-3, 1e2)
    ax2.legend(loc="upper left", fontsize=7.8)
    polish_axes(ax2, grid_axis="both")

    print("[step size]")
    print("  noise floor at B=100: fixed eta 0.007089, linear 0.100000, sqrt 0.022942")
    print(f"  noisy best step sizes: {best}")
    for method in curves:
        print(f"  {method:8s} minimum average loss {np.min(curves[method]):.6f}")
    return save_figure(fig, "lesson20-stepsize.pdf")


# ---------------------------------------------------------------------------
# Figure 4: optimiser state memory for a 7B model
# ---------------------------------------------------------------------------
def figure_cost() -> Path:
    methods = ["SGD", "SGD+mom.", "Adam", "AdamW"]
    state_bf16 = np.array([0.0, 14.0, 28.0, 28.0])
    state_fp32 = np.array([0.0, 28.0, 56.0, 56.0])
    params = np.full(4, P7 * BF16 / GB)
    grads = np.full(4, P7 * BF16 / GB)
    master = np.full(4, P7 * FP32 / GB)
    total_bf16 = params + grads + state_bf16
    total_fp32 = params + grads + master + state_fp32
    assert np.allclose(params, 14.0)
    assert np.allclose(total_bf16, [28.0, 42.0, 56.0, 56.0]), total_bf16
    assert np.allclose(total_fp32, [56.0, 84.0, 112.0, 112.0]), total_fp32

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=False)
    y = np.arange(len(methods))[::-1]
    bar_h = 0.56

    def draw(ax, master_values, state_values, totals, title):
        ax.barh(y, params, height=bar_h, color=NAVY, label="parameters (bf16)")
        ax.barh(y, grads, left=params, height=bar_h, color=STEEL, label="gradients (bf16)")
        if master_values is not None:
            ax.barh(y, master_values, left=params + grads, height=bar_h,
                    color=LIGHT_BLUE, edgecolor=STEEL, linewidth=0.5, label="fp32 master weights")
        offset = params + grads + (master_values if master_values is not None else 0.0)
        ax.barh(y, state_values, left=offset, height=bar_h, color=CORAL,
                label="optimiser state")
        for yi, total in zip(y, totals):
            ax.text(total + 1.5, yi, f"{total:.0f} GB", va="center", ha="left",
                    fontsize=8.5, color=NAVY, fontweight="bold")
        ax.axvline(80.0, color=GRAY, lw=1.1, ls="--")
        ax.text(80.0 + 1.2, y[-1] + 0.52, "80 GB device", fontsize=7.6, color=GRAY)
        ax.set_yticks(y)
        ax.set_yticklabels(methods)
        ax.set_xlim(0, 130)
        ax.set_xlabel("memory (GB, $10^9$ bytes)")
        ax.set_title(title, fontsize=10)
        polish_axes(ax, grid_axis="x")

    draw(ax, None, state_bf16, total_bf16, "(a) bf16 parameters, gradients and state")
    draw(ax2, master, state_fp32, total_fp32, "(b) mixed precision: fp32 master and moments")
    handles = [
        Patch(facecolor=NAVY, label="parameters (bf16)"),
        Patch(facecolor=STEEL, label="gradients (bf16)"),
        Patch(facecolor=LIGHT_BLUE, edgecolor=STEEL, linewidth=0.5,
              label="fp32 master weights"),
        Patch(facecolor=CORAL, label="optimiser state"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8.2,
               frameon=False, handlelength=1.7, columnspacing=1.3)
    print("[memory]")
    print("  7B model, GB = 10^9 bytes; one bf16 tensor = 14 GB, one fp32 tensor = 28 GB")
    print(f"  bf16 bookkeeping totals: {total_bf16.tolist()}")
    print(f"  mixed-precision totals:  {total_fp32.tolist()}")
    return save_figure(fig, "lesson20-cost.pdf")


def main() -> None:
    use_style()
    worked_example()
    paths = [figure_concept(), figure_bias(), figure_stepsize(), figure_cost()]
    print("[written]")
    for path in paths:
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
