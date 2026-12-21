"""Deterministic numerical and conceptual figures for Lesson 22 (v2).

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson22.py

The script writes five vector PDFs beside itself:

* ``lesson22-concept.pdf``       classical complexity trade-off, bias--variance and double descent;
* ``lesson22-procedure.pdf``     annotated ridge worked example, from data to validation choice;
* ``lesson22-ridge.pdf``         training/validation error and per-direction shrinkage vs lambda;
* ``lesson22-regularisers.pdf``  weight-decay trajectories, dropout scaling and exact ensemble gap,
                                  and the bias--variance decomposition of the worked design;
* ``lesson22-geometry.pdf``      L2 circle vs L1 diamond and the soft-threshold operator.

Every number quoted in the lesson is printed to stdout as well, and key statements are
asserted, so rerunning the script is an independent check.
"""
from __future__ import annotations

import itertools
import os
import sys
import tempfile
from pathlib import Path

# Set a writable Matplotlib cache before importing visual_style / pyplot.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mathai-v2-mpl"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from visual_style import (  # noqa: E402
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_AMBER,
    LIGHT_BLUE,
    LIGHT_GREEN,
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

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

# ---------------------------------------------------------------------------
# Worked-example data and shared analytic functions
# ---------------------------------------------------------------------------
S = np.array([9.0, 4.0, 1.0])            # nonzero eigenvalues of X^T X
B = np.array([9.0, 8.0, 1.0])            # X^T y
Y2 = 26.0                                # y^T y
S_V = np.array([9.0, 4.0, 1.0])          # validation X_v^T X_v
B_V = np.array([8.1, 6.0, 0.75])         # validation X_v^T y_v
Y2_V = 18.3525                           # validation y_v^T y_v
N_TRAIN = 12
N_VALID = 12
LAMBDAS = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 9.0])
SIGMA2 = 1.5
W_STAR = np.array([1.0, 2.0, 1.0])


def ridge_state(lam: float) -> dict[str, np.ndarray | float]:
    """All intermediate ridge quantities at one lambda."""
    w = B / (S + lam)
    w2 = float(w @ w)
    penalty = float(lam * w2)
    rss = float(Y2 - 2.0 * B @ w + w @ (S * w))
    val_rss = float(Y2_V - 2.0 * B_V @ w + w @ (S_V * w))
    return {
        "w": w,
        "shrink": S / (S + lam),
        "w2": w2,
        "penalty": penalty,
        "rss": rss,
        "train_mse": rss / N_TRAIN,
        "objective": rss + penalty,
        "val_mse": val_rss / N_VALID,
        "df": float(np.sum(S / (S + lam))),
    }


def bias_variance(lam: float | np.ndarray):
    """Exact expected-test decomposition for the worked design under y = Xw* + noise."""
    lam_arr = np.asarray(lam, dtype=float)
    lam_col = lam_arr[..., None]
    bias = -lam_col / (S + lam_col) * W_STAR
    bias2 = np.sum(S * bias**2, axis=-1) / N_TRAIN
    var = SIGMA2 * np.sum(S**2 / (S + lam_col) ** 2, axis=-1) / N_TRAIN
    return bias2, var, SIGMA2 + bias2 + var


def _double_descent(n: int = 40, m: int = 1200, sigma: float = 0.4,
                    reps: int = 40, seed: int = 22):
    """Seeded least-squares double descent on isotropic Gaussian features.

    For every feature count d the interpolating solution is the minimum-norm least-squares
    solution (OLS for d <= n, pseudo-inverse for d > n).  Test risk is averaged over repeats.
    """
    rng = np.random.default_rng(seed)
    ds = np.unique(np.r_[np.arange(1, 51), np.arange(52, 82, 2), np.arange(85, 201, 5)])
    test = np.empty(ds.size)
    train = np.empty(ds.size)
    for j, d in enumerate(ds):
        errs = np.empty(reps)
        trs = np.empty(reps)
        for r in range(reps):
            w = rng.normal(size=d)
            w = w / np.linalg.norm(w)
            X = rng.normal(size=(n, d))
            X_test = rng.normal(size=(m, d))
            y = X @ w + sigma * rng.normal(size=n)
            y_test = X_test @ w + sigma * rng.normal(size=m)
            what = np.linalg.pinv(X) @ y
            errs[r] = np.mean((X_test @ what - y_test) ** 2)
            trs[r] = np.mean((X @ what - y) ** 2)
        test[j] = float(np.mean(errs))
        train[j] = float(np.mean(trs))
    return ds, test, train


# ---------------------------------------------------------------------------
# Figure 1: conceptual complexity curves, bias--variance, double descent
# ---------------------------------------------------------------------------
def figure_concept() -> Path:
    fig = plt.figure(figsize=(10.6, 3.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.18], wspace=0.36)

    # (a) classical U-shape
    ax = fig.add_subplot(gs[0, 0])
    c = np.linspace(0.0, 1.0, 401)
    train = 0.08 + 0.9 * (1.0 - c) ** 2
    val = 0.16 + 0.75 * (1.0 - c) ** 2 + 0.75 * c**6
    ax.fill_between(c, train, val, where=val >= train, color=LIGHT_RED, alpha=0.75, lw=0)
    ax.plot(c, train, color=STEEL, lw=1.9, label="training error")
    ax.plot(c, val, color=CORAL, lw=2.0, label="validation error")
    cstar = c[np.argmin(val)]
    ax.axvline(cstar, color=GRAY, lw=0.9, ls=":")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    polish_axes(ax, grid_axis=None)
    ax.set_xlabel("model capacity / complexity")
    ax.set_ylabel("error")
    ax.set_title("(a) Classical U-shape (schematic)", fontsize=9.6)
    ax.text(0.03, 0.44, "underfit", fontsize=7.2, color=GRAY, transform=ax.transAxes)
    ax.text(0.86, 0.93, "overfit", fontsize=7.2, color=GRAY, transform=ax.transAxes)
    ax.annotate("generalisation gap", xy=(0.86, 0.29), xytext=(0.62, 0.56),
                textcoords="axes fraction", fontsize=7.2, color="#8E3D39",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.annotate("optimum", xy=(cstar, float(val[np.argmin(val)])),
                xytext=(0.36, 0.72), textcoords="axes fraction",
                fontsize=7.2, color=NAVY, ha="right",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.legend(loc="upper center", fontsize=6.7, handlelength=1.5, borderaxespad=0.1)

    # (b) bias--variance decomposition (schematic)
    ax = fig.add_subplot(gs[0, 1])
    noise = 0.12
    bias2 = 0.8 * (1.0 - c) ** 2
    var = 0.05 + 0.5 * c**4
    ax.plot(c, bias2, color=CORAL, lw=1.8, label=r"bias$^2$")
    ax.plot(c, var, color=STEEL, lw=1.8, label="variance")
    ax.plot(c, noise + bias2 + var, color=NAVY, lw=2.0, label="expected test error")
    ax.axhline(noise, color=GRAY, lw=0.9, ls="--")
    ax.text(0.62, noise + 0.03, r"noise $\sigma^2$", fontsize=7.0, color=GRAY)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks([])
    ax.set_yticks([])
    polish_axes(ax, grid_axis=None)
    ax.set_xlabel("model capacity / complexity")
    ax.set_title(r"(b) Bias--variance (squared loss)", fontsize=9.6)
    ax.legend(loc="upper center", fontsize=6.7, handlelength=1.5, borderaxespad=0.1, ncol=2)

    # (c) seeded double descent
    ax = fig.add_subplot(gs[0, 2])
    ds, test, train_dd = _double_descent()
    ax.semilogy(ds, test, color=CORAL, lw=1.8, label="test MSE")
    ax.semilogy(ds, np.maximum(train_dd, 1e-4), color=STEEL, lw=1.4, ls="--",
                label="train MSE (floor $10^{-4}$)")
    ax.axvline(40, color=GRAY, lw=0.9, ls=":")
    peak = int(np.argmax(test))
    ax.annotate(f"peak {test[peak]:.1f}\nat $d=n=40$", xy=(ds[peak], test[peak]),
                xytext=(65, 30), textcoords="data", fontsize=7.0, color="#8E3D39",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.text(135, 0.0022, "second descent", fontsize=7.0, color=GRAY, ha="center")
    ax.set_xlim(0, 200)
    ax.set_ylim(5e-5, 4e2)
    ax.set_xlabel(r"features $d$  ($n=40$ examples)")
    ax.set_ylabel("MSE (log scale)")
    ax.set_title("(c) Double descent (seeded least squares)", fontsize=9.6)
    polish_axes(ax)
    ax.legend(loc="upper right", fontsize=6.7, handlelength=1.7, borderaxespad=0.2)

    return save_figure(fig, "lesson22-concept.pdf")


# ---------------------------------------------------------------------------
# Figure 2: annotated procedure for the worked ridge example
# ---------------------------------------------------------------------------
def _box(ax, cx, cy, w, h, lines, fc="white", ec=LINE_GRAY, fs=8.4, tc=NAVY,
         weight="normal", lw=0.8):
    patch = FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.022",
        fc=fc, ec=ec, lw=lw, zorder=3,
    )
    ax.add_patch(patch)
    ax.text(cx, cy, "\n".join(lines), ha="center", va="center", fontsize=fs, color=tc,
            zorder=4, linespacing=1.35, fontweight=weight)


def _arrow(ax, p0, p1, *args, **kwargs):
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=0.9,
                        color=GRAY, shrinkA=2, shrinkB=2, zorder=5, *args, **kwargs)
    )


def figure_procedure() -> Path:
    fig, ax = plt.subplots(figsize=(10.2, 4.45))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    lanes = [
        (0.79, 0.22, "DATA"),
        (0.54, 0.22, "RIDGE"),
        (0.275, 0.24, "SELECT"),
        (0.07, 0.13, "CHECK"),
    ]
    for y, h, label in lanes:
        ax.add_patch(Rectangle((0.0, y - h / 2), 1.0, h, fc=SOFT_BLUE, ec="none",
                               alpha=0.55, zorder=0))
        ax.text(0.012, y, label, rotation=90, va="center", ha="center",
                fontsize=6.8, color=GRAY, fontweight="bold")

    _box(ax, 0.26, 0.79, 0.42, 0.175, [
        r"Training summaries ($n=12$)",
        r"$X^\top X=\mathrm{diag}(9,4,1)$",
        r"$X^\top y=(9,8,1)$,  $y^\top y=26$",
        r"OLS: $w=(1,2,1)$,  train RSS $=0$",
    ], fc="white", fs=8.2)
    _box(ax, 0.745, 0.79, 0.43, 0.175, [
        r"Validation summaries ($m=12$)",
        r"$X_v^\top X_v=\mathrm{diag}(9,4,1)$",
        r"$X_v^\top y_v=(8.1,6,0.75)$",
        r"$y_v^\top y_v=18.3525$",
    ], fc="white", fs=8.2)
    _box(ax, 0.255, 0.54, 0.45, 0.185, [
        r"Ridge path:  $w(\lambda)=\left(\dfrac{9}{9+\lambda},\dfrac{8}{4+\lambda},\dfrac{1}{1+\lambda}\right)$",
        r"shrinkage on direction $i$:  $s_i/(s_i+\lambda)$,  $s=(9,4,1)$",
        r"at $\lambda=1$:  shrink $(0.9,0.8,0.5)$",
    ], fc="white", fs=8.1)
    _box(ax, 0.735, 0.54, 0.435, 0.185, [
        r"At $\lambda=1$:  $w=(0.9,1.6,0.5)$",
        r"$\|w\|^2=0.81+2.56+0.25=3.62$",
        r"penalty $=\lambda\|w\|^2=3.62$",
        r"train MSE $=0.98/12=0.0817$",
    ], fc="white", fs=8.4)
    _arrow(ax, (0.484, 0.54), (0.513, 0.54))
    _arrow(ax, (0.26, 0.700), (0.26, 0.636))
    _arrow(ax, (0.73, 0.445), (0.73, 0.377))

    _box(ax, 0.255, 0.275, 0.425, 0.195, [
        r"Validation MSE at $\lambda=1$",
        r"$\|X_vw-y_v\|^2=18.3525-2(17.265)+17.78$",
        r"$=1.6025$",
        r"$\mathrm{MSE}_v=1.6025/12=0.13354$",
    ], fc="white", fs=8.4)
    _box(ax, 0.735, 0.275, 0.465, 0.195, [
        r"Grid $\lambda\in\{0,\,0.5,\,1,\,2,\,3,\,9\}$",
        r"$\mathrm{MSE}_v$:  $0.2210,\ 0.1530,\ \mathbf{0.1335},\ 0.1537,\ 0.2052,\ 0.5411$",
        r"selected $\lambda=1$;  fine minimum $\lambda\approx1.13$",
        r"at $0.13284$ (gain $0.0007$: flat bottom)",
    ], fc=AMBER_FILL, ec=AMBER, fs=8.4)
    _arrow(ax, (0.47, 0.275), (0.50, 0.275))

    _box(ax, 0.5, 0.065, 0.93, 0.085, [
        r"Checks:  $(S+I)w=b$ gives $(10\cdot0.9,\;5\cdot1.6,\;2\cdot0.5)=(9,8,1)$;  "
        r"$J=26-b^\top w=26-21.4=4.6$;  $\mathrm{df}(1)=0.9+0.8+0.5=2.2$ of $3$",
    ], fc=LIGHT_GREEN, ec=GREEN, fs=8.2)
    _arrow(ax, (0.74, 0.175), (0.74, 0.112))

    return save_figure(fig, "lesson22-procedure.pdf")


# ---------------------------------------------------------------------------
# Figure 3: ridge diagnostics for the worked design
# ---------------------------------------------------------------------------
def figure_ridge() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.85))

    ax = axes[0]
    lam_lin = np.linspace(0.0, 9.5, 381)
    tr = np.empty_like(lam_lin)
    va = np.empty_like(lam_lin)
    for k, lam in enumerate(lam_lin):
        st = ridge_state(float(lam))
        tr[k] = st["train_mse"]
        va[k] = st["val_mse"]
    ax.plot(lam_lin, tr, color=STEEL, lw=1.8, label="training MSE")
    ax.plot(lam_lin, va, color=CORAL, lw=2.0, label="validation MSE")
    states = [ridge_state(float(l)) for l in LAMBDAS]
    ax.plot(LAMBDAS, [s["train_mse"] for s in states], "o", ms=4.2, color=STEEL,
            markerfacecolor="white", markeredgewidth=1.1)
    ax.plot(LAMBDAS, [s["val_mse"] for s in states], "o", ms=4.2, color=CORAL,
            markerfacecolor="white", markeredgewidth=1.1)
    ax.axvline(1.0, color=GRAY, lw=0.9, ls=":")
    ax.annotate("selected $\\lambda=1$\nval MSE $=0.13354$", xy=(1.0, 0.13354),
                xytext=(2.1, 0.31), fontsize=8.0, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.annotate("interpolation\n$\\lambda=0$: val MSE $=0.22104$", xy=(0.0, 0.22104),
                xytext=(0.18, 0.62), fontsize=8.0, color="#8E3D39",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.set_xlim(0.0, 9.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("ridge strength $\\lambda$")
    ax.set_ylabel("mean squared error")
    ax.set_title("(a) Training error rises while validation error turns up", fontsize=9.7)
    ax.legend(loc="lower right", fontsize=8.0, handlelength=1.8)
    polish_axes(ax)

    ax = axes[1]
    lam_log = np.logspace(-2.0, 2.6, 501)
    colors = [NAVY, STEEL, AMBER]
    labels = ["$s_1=9$ (strong direction)", "$s_2=4$", "$s_3=1$ (weak direction)"]
    for s, color, label in zip(S, colors, labels):
        ax.semilogx(lam_log, s / (s + lam_log), color=color, lw=2.0 if s == 1 else 1.7,
                    label=label)
    ax.axvline(1.0, color=GRAY, lw=0.9, ls=":")
    for s, color in zip(S, colors):
        ax.plot([1.0], [s / (s + 1.0)], "o", ms=4.8, color=color, zorder=6)
    ax.text(1.08, 0.92, "$0.9$", fontsize=8.0, color=NAVY)
    ax.text(1.08, 0.72, "$0.8$", fontsize=8.0, color=STEEL)
    ax.text(1.08, 0.40, "$0.5$", fontsize=8.0, color="#8A5A12")
    ax.set_xlim(1e-2, 4e2)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("ridge strength $\\lambda$ (log scale)")
    ax.set_ylabel("shrinkage factor $s_i/(s_i+\\lambda)$")
    ax.set_title("(b) Weak directions are shrunk hardest", fontsize=9.7)
    ax.legend(loc="lower left", fontsize=7.6, handlelength=1.8)
    polish_axes(ax)

    return save_figure(fig, "lesson22-ridge.pdf")


# ---------------------------------------------------------------------------
# Figure 4: weight decay, dropout and bias--variance
# ---------------------------------------------------------------------------
def _adam_trajectory(w0: float, lr: float, lam: float, steps: int,
                     coupled: bool) -> np.ndarray:
    """Scalar Adam (coupled L2) or AdamW (decoupled decay) on L_data + (lam/2) w^2.

    L_data(w) = (w + 1)^2 / 2 has gradient w + 1, so at w = 1 the data gradient is 2.
    """
    w = w0
    m = 0.0
    v = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    out = [w]
    for t in range(1, steps + 1):
        g_data = w + 1.0
        g = g_data + (lam * w if coupled else 0.0)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        mhat = m / (1.0 - beta1**t)
        vhat = v / (1.0 - beta2**t)
        w = w - lr * mhat / (np.sqrt(vhat) + eps)
        if not coupled:
            w = w - lr * lam * w
        out.append(w)
    return np.asarray(out)


def _dropout_exact(p: float):
    """Exact expectation and SD of a small tanh network over all 2^8 dropout masks."""
    h = np.array([np.tanh(0.4 + 0.35 * j) for j in range(8)])
    v = 2.0 * np.ones(8)
    full = float(np.tanh(np.sum(h * v) / 8.0))
    vals = np.empty(2**8)
    weights = np.empty(2**8)
    for k, bits in enumerate(itertools.product([0, 1], repeat=8)):
        mask = np.asarray(bits, dtype=float)
        kept = int(mask.sum())
        weights[k] = (1.0 - p) ** kept * p ** (8 - kept)
        pre = np.sum(mask / (1.0 - p) * h * v) / 8.0
        vals[k] = np.tanh(pre)
    mean = float(np.sum(weights * vals))
    sd = float(np.sqrt(np.sum(weights * (vals - mean) ** 2)))
    return full, mean, sd


def figure_regularisers() -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 5.85))

    # (a) weight-decay trajectories
    ax = axes[0, 0]
    lr = 0.05
    lam = 0.1
    steps = 40
    w_sgd = np.empty(steps + 1)
    w_sgd[0] = 1.0
    for t in range(steps):
        w_sgd[t + 1] = w_sgd[t] - lr * ((w_sgd[t] + 1.0) + lam * w_sgd[t])
    adam = _adam_trajectory(1.0, lr, lam, steps, coupled=True)
    adamw = _adam_trajectory(1.0, lr, lam, steps, coupled=False)
    tt = np.arange(steps + 1)
    ax.plot(tt, w_sgd, color=GREEN, lw=2.0, label="SGD, coupled $=$ decoupled")
    ax.plot(tt, adam, color=AMBER, lw=1.8, ls="--", label="Adam with $\\lambda w$ in gradient")
    ax.plot(tt, adamw, color=STEEL, lw=1.8, label="AdamW, decoupled decay")
    ax.axhline(-1.0 / (1.0 + lam), color=GRAY, lw=0.9, ls=":")
    ax.text(39.5, -1.0 / (1.0 + lam) + 0.045, "optimum $-0.909$", ha="right",
            fontsize=7.4, color=GRAY)
    ax.set_xlim(0, steps)
    ax.set_ylim(-1.0, 1.08)
    ax.set_xlabel("step")
    ax.set_ylabel("weight $w$")
    ax.set_title("(a) Decay inside vs outside the adaptive step", fontsize=9.6)
    ax.text(0.03, 0.06, "$w_0=1$, data gradient $2$, $\\lambda=0.1$, $\\eta=0.05$",
            transform=ax.transAxes, fontsize=7.4, color=GRAY)
    ax.legend(loc="upper right", fontsize=7.0, handlelength=1.7, borderaxespad=0.2)
    polish_axes(ax)

    # (b) dropout mean activation
    ax = axes[0, 1]
    p = np.linspace(0.0, 0.9, 181)
    ax.plot(p, 1.0 - p, color=NAVY, lw=2.0,
            label="plain train / scaled inference: $1-p$")
    ax.plot(p, np.ones_like(p), color=CORAL, lw=1.8, ls="--",
            label="unscaled inference / inverted train: $1$")
    ax.axvline(0.5, color=GRAY, lw=0.9, ls=":")
    ax.plot([0.5], [0.5], "o", ms=5.0, color=NAVY, zorder=6)
    ax.annotate("$p=0.5$: $\\mathbb{E}[\\tilde a]=0.5a$", xy=(0.5, 0.5),
                xytext=(0.56, 0.25), fontsize=7.8, color=NAVY,
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.text(0.03, 0.37, "inference without scaling\nis $(1-p)^{-1}$ too large",
            transform=ax.transAxes, fontsize=7.3, color="#8E3D39", va="top")
    ax.set_xlim(0.0, 0.9)
    ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("drop probability $p$")
    ax.set_ylabel("expected activation $/\\,a$")
    ax.set_title("(b) Dropout expectation: train vs inference", fontsize=9.6)
    ax.legend(loc="lower left", fontsize=6.9, handlelength=1.7, borderaxespad=0.2)
    polish_axes(ax)

    # (c) exact ensemble gap
    ax = axes[1, 0]
    ps = np.array([0.2, 0.5, 0.8])
    full, means, sds, gaps = [], [], [], []
    for pp in ps:
        f, mu, sd = _dropout_exact(float(pp))
        full.append(f)
        means.append(mu)
        sds.append(sd)
        gaps.append(f - mu)
    x = np.arange(3)
    bars = ax.bar(x, gaps, width=0.52, color=[LIGHT_AMBER, AMBER, "#8A5A12"],
                  edgecolor=AMBER, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["$p=0.2$", "$p=0.5$", "$p=0.8$"])
    for xi, gap in zip(x, gaps):
        ax.text(xi, gap + 0.006, f"{gap:.4f}", ha="center", fontsize=8.0, color=NAVY)
    ax.set_ylim(0.0, 0.235)
    ax.set_ylabel("$f_{\\mathrm{full}}-\\mathbb{E}_m[f_m(x)]$")
    ax.set_title("(c) Scaled inference is not the exact mask average", fontsize=9.6)
    ax.text(0.03, 0.94, "toy 8-unit tanh network, $x=1$\n$f_{\\mathrm{full}}=0.9292$",
            transform=ax.transAxes, va="top", fontsize=7.4, color=GRAY)
    polish_axes(ax)

    # (d) bias--variance decomposition
    ax = axes[1, 1]
    lam_grid = np.logspace(-1.3, 1.2, 301)
    b2, va, tot = bias_variance(lam_grid)
    ax.fill_between(lam_grid, 0.0, SIGMA2, color="#E6EAF0", label="noise $\\sigma^2=1.5$")
    ax.fill_between(lam_grid, SIGMA2, SIGMA2 + b2, color=LIGHT_RED, label="bias$^2$")
    ax.fill_between(lam_grid, SIGMA2 + b2, tot, color=LIGHT_BLUE, label="variance")
    ax.plot(lam_grid, tot, color=NAVY, lw=1.8, label="expected test MSE")
    ax.axvline(1.0, color=GRAY, lw=0.9, ls=":")
    b2_1, va_1, tot_1 = bias_variance(1.0)
    ax.plot([1.0], [tot_1], "o", ms=4.8, color=CORAL, zorder=6)
    ax.annotate("$\\lambda=1$:\n$1.5+0.0817+0.2125=1.7942$", xy=(1.0, tot_1),
                xytext=(1.55, 2.83), fontsize=7.3, color=NAVY, va="top",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.set_xscale("log")
    ax.set_xlim(0.05, 15.8)
    ax.set_ylim(1.4, 2.9)
    ax.set_xlabel("ridge strength $\\lambda$ (log scale)")
    ax.set_ylabel("expected test MSE")
    ax.set_title("(d) Bias--variance decomposition (noise $\\sigma^2=1.5$)", fontsize=9.6)
    ax.legend(loc="upper left", fontsize=6.9, handlelength=1.5, borderaxespad=0.2)
    polish_axes(ax)

    # Keep the arrays available to main() for printed checks.
    fig._lesson22_stats = {  # type: ignore[attr-defined]
        "sgd": w_sgd,
        "adam": adam,
        "adamw": adamw,
        "ps": ps,
        "full": np.asarray(full),
        "means": np.asarray(means),
        "sds": np.asarray(sds),
        "gaps": np.asarray(gaps),
        "bv_total_at_1": float(tot_1),
    }
    return save_figure(fig, "lesson22-regularisers.pdf")


# ---------------------------------------------------------------------------
# Figure 5: L1 / L2 geometry and soft-thresholding
# ---------------------------------------------------------------------------
def _loss_contours(ax, levels):
    x = np.linspace(-1.0, 2.2, 351)
    y = np.linspace(-1.0, 1.4, 321)
    X, Y = np.meshgrid(x, y)
    F = 9.0 * (X - 1.5) ** 2 + 4.0 * (Y - 0.6) ** 2
    ax.contour(X, Y, F, levels=levels, colors=STEEL, linewidths=0.7, alpha=0.75)


def figure_geometry() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55))

    # L2 geometry
    ax = axes[0]
    r = float(np.hypot(0.9, 0.24))
    levels = [0.06, 0.2, 0.45, 0.8, 1.25, 1.8, 2.5, 3.3, 4.2, 5.2, 6.4]
    _loss_contours(ax, levels)
    ax.add_patch(Circle((0, 0), r, fc=LIGHT_BLUE, ec=STEEL, lw=1.3, alpha=0.55, zorder=2))
    ax.plot([0, 0.9], [0, 0.24], color=STEEL, lw=0.9, ls="--")
    ax.scatter([1.5], [0.6], s=32, color=NAVY, zorder=6)
    ax.annotate("OLS $\\hat w$", xy=(1.5, 0.6), xytext=(1.58, 0.85), fontsize=8.0, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax.scatter([0.9], [0.24], s=42, color=CORAL, zorder=7)
    ax.annotate("ridge $w_\\lambda$\n$(0.9,0.24)$", xy=(0.9, 0.24), xytext=(0.03, 0.58),
                fontsize=7.7, color="#8E3D39",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.set_title("(a) L2: circle constraint, smooth shrinkage", fontsize=9.5)
    ax.set_aspect("equal")

    # L1 geometry
    ax = axes[1]
    _loss_contours(ax, levels)
    diamond = Polygon([(r, 0), (0, r), (-r, 0), (0, -r)], closed=True,
                      fc=LIGHT_AMBER, ec=AMBER, lw=1.3, alpha=0.62, zorder=2)
    ax.add_patch(diamond)
    ax.scatter([1.5], [0.6], s=32, color=NAVY, zorder=6)
    ax.annotate("OLS $\\hat w$", xy=(1.5, 0.6), xytext=(1.58, 0.85), fontsize=8.0, color=NAVY,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax.scatter([r], [0.0], s=44, color=CORAL, zorder=7)
    ax.annotate("L1 $w_\\lambda$\n$(%.3f,0)$" % r, xy=(r, 0.0), xytext=(0.04, -0.72),
                fontsize=7.7, color="#8E3D39",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.plot([0.9], [0.24], "o", ms=5.0, markerfacecolor="white", markeredgecolor=STEEL,
            markeredgewidth=1.1, zorder=8)
    ax.annotate("L2 point\n(not on diamond)", xy=(0.9, 0.24), xytext=(1.02, -0.62),
                fontsize=7.4, color=STEEL,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.set_title("(b) L1: diamond constraint, axis vertex", fontsize=9.5)
    ax.set_aspect("equal")

    for ax in axes[:2]:
        ax.set_xlim(-1.0, 2.2)
        ax.set_ylim(-1.0, 1.4)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=7, colors=GRAY)
        ax.set_xlabel("$w_1$", fontsize=8)
        ax.set_ylabel("$w_2$", fontsize=8)
        polish_axes(ax, grid_axis=None)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Soft-thresholding operator
    ax = axes[2]
    b = np.linspace(-3.0, 3.0, 601)
    tau = 0.4
    w_l1 = np.sign(b) * np.maximum(np.abs(b) - tau, 0.0)
    w_l2 = b / (1.0 + 0.8)
    ax.axvspan(-tau, tau, color=LIGHT_AMBER, alpha=0.8, lw=0)
    ax.plot(b, b, color=LINE_GRAY, lw=0.9, ls=":")
    ax.plot(b, w_l1, color=CORAL, lw=2.0, label="L1: $\\mathrm{sign}(b)\\max(|b|-\\lambda/2,0)$")
    ax.plot(b, w_l2, color=STEEL, lw=1.7, label="L2: $b/(1+\\lambda)$")
    ax.axhline(0.0, color=GRAY, lw=0.6)
    ax.axvline(0.0, color=GRAY, lw=0.6)
    ax.annotate("dead zone $|b|\\leq\\lambda/2=0.4$", xy=(0.0, 0.05),
                xytext=(-2.9, 1.45), fontsize=7.6, color="#8A5A12",
                arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(-2.6, 2.6)
    ax.set_xlabel("$b=X^\\top y$ (orthonormal design)")
    ax.set_ylabel("coefficient estimate")
    ax.set_title("(c) Soft-thresholding vs ridge shrinkage", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=6.8, handlelength=1.6, borderaxespad=0.2)
    polish_axes(ax)

    fig._lesson22_geometry = {  # type: ignore[attr-defined]
        "radius": r,
        "l2_w": (0.9, 0.24),
        "l1_w": (r, 0.0),
    }
    return save_figure(fig, "lesson22-geometry.pdf")


# ---------------------------------------------------------------------------
# Numerical checks printed for the lesson text
# ---------------------------------------------------------------------------
def _check_worked_example() -> None:
    print("Worked example: ridge table")
    print("lambda   shrinkages            w                          ||w||^2  penalty  trainMSE  J        valMSE")
    for lam in LAMBDAS:
        st = ridge_state(float(lam))
        print(f"{lam:4.1f}  "
              f"({st['shrink'][0]:.4f},{st['shrink'][1]:.4f},{st['shrink'][2]:.4f})  "
              f"({st['w'][0]:.6f},{st['w'][1]:.6f},{st['w'][2]:.6f})  "
              f"{st['w2']:.6f}  {st['penalty']:.6f}  {st['train_mse']:.6f}  "
              f"{st['objective']:.6f}  {st['val_mse']:.8f}")
        # Optimality: (S + lambda I) w = b and J = y^T y - b^T w.
        assert np.allclose((S + lam) * st["w"], B, atol=1e-12)
        assert np.isclose(st["objective"], Y2 - B @ st["w"], atol=1e-11)

    st1 = ridge_state(1.0)
    assert np.allclose(st1["w"], [0.9, 1.6, 0.5])
    assert np.isclose(st1["w2"], 3.62)
    assert np.isclose(st1["penalty"], 3.62)
    assert np.isclose(st1["rss"], 0.98)
    assert np.isclose(st1["objective"], 4.6)
    assert np.isclose(st1["train_mse"], 0.98 / 12.0)
    assert np.isclose(st1["val_mse"], 0.13354166666666666)
    assert np.isclose(st1["df"], 2.2)
    assert np.isclose(ridge_state(0.0)["val_mse"], 0.22104166666666667)
    assert np.isclose(ridge_state(0.0)["rss"], 0.0)
    assert np.isclose(ridge_state(3.0)["val_mse"], 0.20522534013605443)

    lam_fine = np.linspace(0.0, 10.0, 20001)
    val_fine = np.array([ridge_state(float(l))["val_mse"] for l in lam_fine])
    k = int(np.argmin(val_fine))
    print(f"Fine validation minimum: lambda={lam_fine[k]:.4f}, valMSE={val_fine[k]:.8f}; "
          f"grid lambda=1 valMSE={st1['val_mse']:.8f}")
    assert 1.10 < lam_fine[k] < 1.16
    assert np.isclose(val_fine[k], 0.1328354401583045, atol=1e-8)
    assert 0.0 < st1["val_mse"] - val_fine[k] < 0.001


def _check_original_scope() -> None:
    # 100 examples, 1000 features: a seeded full-row-rank design fits perfectly.
    rng = np.random.default_rng(2200)
    X = rng.normal(size=(100, 1000))
    w_true = rng.normal(size=1000)
    y = X @ w_true
    singular = np.linalg.svd(X, compute_uv=False)
    rank = int(np.sum(singular > 1e-8))
    assert rank == 100
    w_pinv = np.linalg.pinv(X) @ y
    assert np.max(np.abs(X @ w_pinv - y)) < 1e-9
    null_vec = rng.normal(size=1000)
    null_vec = null_vec - X.T @ np.linalg.solve(X @ X.T, X @ null_vec)
    assert np.linalg.norm(X @ null_vec) < 1e-9
    print(f"100x1000 seeded design: rank={rank}, zero eigenvalues={1000 - rank}, "
          f"max residual={np.max(np.abs(X @ w_pinv - y)):.2e}, "
          f"||w_pinv||={np.linalg.norm(w_pinv):.6f}, "
          f"||w_pinv+null||={np.linalg.norm(w_pinv + null_vec):.6f}, "
          f"interpolates: {np.linalg.norm(X @ (w_pinv + null_vec) - y):.2e}")
    assert np.linalg.norm(X @ (w_pinv + null_vec) - y) < 1e-8
    assert np.linalg.norm(w_pinv + null_vec) > np.linalg.norm(w_pinv)
    assert 1000 - rank == 900

    # Original build/checks/s22.py, reproduced exactly (seed 0, 10x10, 20 steps).
    rng = np.random.default_rng(0)
    W = rng.normal(size=(10, 10))
    n0 = np.linalg.norm(W)
    for _ in range(20):
        W = W - 0.1 * 0.01 * W
    ratio = np.linalg.norm(W) / n0
    assert np.linalg.norm(W) < n0
    mask = rng.random(W.shape) > 0.5
    assert mask.shape == W.shape
    print(f"s22 check: ||W_20||/||W_0||={ratio:.9f} (0.999^20={0.999**20:.9f}), "
          f"mask shape={mask.shape}, kept={int(mask.sum())}/100")
    assert np.isclose(ratio, 0.999**20)


def _check_weight_decay_and_dropout() -> None:
    w0, g_data, lam, eta = 1.0, 2.0, 0.1, 0.1
    # Convention J = L_data + (lambda/2) w^2  -> gradient lambda*w.
    g_half = g_data + lam * w0
    w_coupled_half = w0 - eta * g_half
    w_decoupled_half = w0 - eta * g_data - eta * lam * w0
    assert np.isclose(g_half, 2.1)
    assert np.isclose(w_coupled_half, 0.79)
    assert np.isclose(w_decoupled_half, 0.79)
    # Convention J = L_data + lambda w^2 -> gradient 2*lambda*w; matching decay is 2*eta*lambda*w.
    g_full = g_data + 2.0 * lam * w0
    w_coupled_full = w0 - eta * g_full
    w_decoupled_full = w0 - eta * g_data - 2.0 * eta * lam * w0
    assert np.isclose(g_full, 2.2)
    assert np.isclose(w_coupled_full, 0.78)
    assert np.isclose(w_decoupled_full, 0.78)
    print(f"Weight decay step: (lambda/2) convention g={g_half:.2f}, w'={w_coupled_half:.2f}; "
          f"lambda w^2 convention g={g_full:.2f} (+10%), w'={w_coupled_full:.2f}; "
          "coupled=decoupled for plain SGD")

    # Adaptive difference at the same starting point.
    lr, steps = 0.05, 40
    w_sgd = np.empty(steps + 1)
    w_sgd[0] = w0
    for t in range(steps):
        w_sgd[t + 1] = w_sgd[t] - lr * ((w_sgd[t] + 1.0) + lam * w_sgd[t])
    adam = _adam_trajectory(w0, lr, lam, steps, coupled=True)
    adamw = _adam_trajectory(w0, lr, lam, steps, coupled=False)
    print(f"Adam vs AdamW (lr={lr}, lambda={lam}): step 10: {adam[10]:.6f} vs {adamw[10]:.6f}; "
          f"step 20: {adam[20]:.6f} vs {adamw[20]:.6f}; "
          f"step 40: {adam[40]:.6f} vs {adamw[40]:.6f}")
    assert adam[10] - adamw[10] > 0.02
    assert abs(adam[40] - adamw[40]) > 0.01
    assert np.isclose(w_sgd[1], 1.0 - 0.05 * 2.1)

    # Dropout expectation and variance (original p=0.5 and p=0.2 exercise).
    for p, a in [(0.5, 1.0), (0.2, 5.0)]:
        mean_plain = (1.0 - p) * a
        var_plain = a**2 * p * (1.0 - p)
        var_inv = a**2 * p / (1.0 - p)
        print(f"Dropout p={p}, a={a}: plain E={mean_plain:.4f}, variance={var_plain:.4f}; "
              f"inverted E={a:.4f}, variance={var_inv:.4f}; "
              f"inference multiply by {1-p:.1f}")
    assert np.isclose((1 - 0.5), 0.5)
    assert np.isclose(25.0 * 0.2 * 0.8, 4.0)
    assert np.isclose(25.0 * 0.2 / 0.8, 6.25)
    print("Dropout p=0.2: variance of plain masked activation a=5 is 4; "
          "variance of mean of 100 independent units is 0.04 (sd 0.2).")

    # Exact mask expectation in the small tanh network.
    for p in (0.2, 0.5, 0.8):
        f, mu, sd = _dropout_exact(p)
        print(f"Toy tanh dropout p={p}: full={f:.6f}, exact mask mean={mu:.6f}, "
              f"gap={f-mu:.6f}, mask sd={sd:.6f}")
        assert 0.0 < f - mu
    f02, m02, _ = _dropout_exact(0.2)
    f05, m05, _ = _dropout_exact(0.5)
    f08, m08, _ = _dropout_exact(0.8)
    assert np.isclose(f02, 0.929243, atol=1e-6)
    assert np.isclose(m02, 0.916083, atol=1e-6)
    assert np.isclose(m05, 0.876915, atol=1e-6)
    assert np.isclose(m08, 0.737082, atol=1e-6)


def _check_bias_variance() -> None:
    b2, var, tot = bias_variance(np.array([0.0, 1.0, 3.0]))
    assert np.isclose(b2[0], 0.0)
    assert np.isclose(var[0], 0.375)
    assert np.isclose(tot[0], 1.875)
    assert np.isclose(b2[1], 0.98 / 12.0)
    assert np.isclose(var[1], 0.2125)
    assert np.isclose(tot[1], 1.7941666666666667)
    print(f"Bias-variance at lambda=1: bias^2={b2[1]:.6f}, var={var[1]:.6f}, "
          f"total={tot[1]:.6f} (noise 1.5)")

    # Seeded Monte Carlo check of the analytic decomposition.
    rng = np.random.default_rng(220)
    reps = 60000
    eps = rng.normal(size=(reps, 3)) * np.sqrt(SIGMA2)
    for lam in (0.0, 1.0, 3.0):
        w_hat = (S * W_STAR + np.sqrt(S) * eps) / (S + lam)
        bias = w_hat.mean(axis=0) - W_STAR
        var_hat = w_hat.var(axis=0)
        b2_mc = float(np.sum(S * bias**2) / N_TRAIN)
        var_mc = float(np.sum(S * var_hat) / N_TRAIN)
        b2_th, var_th, _ = bias_variance(lam)
        print(f"  MC lambda={lam}: bias^2={b2_mc:.5f} (exact {b2_th:.5f}), "
              f"var={var_mc:.5f} (exact {var_th:.5f})")
        assert abs(b2_mc - b2_th) < 0.01
        assert abs(var_mc - var_th) < 0.01


def _check_l1_and_early_stopping() -> None:
    # L1 soft threshold, unhalved objective J = ||Xw-y||^2 + lambda ||w||_1, X^T X = I.
    b = np.array([2.0, -0.3, 0.3])
    lam = 0.8
    tau = lam / 2.0
    w_unhalved = np.sign(b) * np.maximum(np.abs(b) - tau, 0.0)
    data_unhalved = float(np.sum((w_unhalved - b) ** 2))
    pen_unhalved = float(lam * np.sum(np.abs(w_unhalved)))
    w_wrong = np.sign(b) * np.maximum(np.abs(b) - lam, 0.0)
    data_wrong = float(np.sum((w_wrong - b) ** 2))
    pen_wrong = float(lam * np.sum(np.abs(w_wrong)))
    w_halved = np.sign(b) * np.maximum(np.abs(b) - lam, 0.0)
    obj_halved = 0.5 * data_wrong + lam * np.sum(np.abs(w_halved))
    print(f"L1: b={b.tolist()}, lambda={lam}, threshold lambda/2={tau}: "
          f"w={w_unhalved.tolist()}, data={data_unhalved:.2f}, penalty={pen_unhalved:.2f}, "
          f"J={data_unhalved + pen_unhalved:.2f}; "
          f"wrong threshold lambda gives w={w_wrong.tolist()}, J={data_wrong + pen_wrong:.2f}")
    assert np.allclose(w_unhalved, [1.6, 0.0, 0.0])
    assert np.isclose(data_unhalved, 0.34)
    assert np.isclose(pen_unhalved, 1.28)
    assert np.isclose(data_unhalved + pen_unhalved, 1.62)
    assert np.isclose(obj_halved, 1.37)
    assert np.allclose(w_halved, [1.2, 0.0, 0.0])

    # Early stopping: GD from zero on a quadratic has spectral filter 1-(1-eta*s)^t.
    eta, t = 0.05, 20
    s = S
    f = 1.0 - (1.0 - eta * s) ** t
    ridge = s / (s + 1.0)  # lambda = 1/(eta*t) = 1
    implied = s * (1.0 - f) / f
    print(f"Early stopping eta={eta}, t={t}: filters={f.tolist()}; "
          f"implied lambdas={implied.tolist()}; ridge at lambda=1: {ridge.tolist()}")
    assert np.allclose(f, [0.99999358, 0.98847078, 0.64151408], atol=1e-8)
    assert not np.allclose(f, ridge, atol=0.05)
    # Equal singular values: a single lambda matches exactly.
    s_eq = np.array([9.0, 9.0, 9.0])
    f_eq = 1.0 - (1.0 - eta * s_eq) ** t
    lam_eq = s_eq[0] * (1.0 - f_eq[0]) / f_eq[0]
    assert np.allclose(f_eq, s_eq / (s_eq + lam_eq))
    print(f"Equal-s case: filter={f_eq[0]:.9f}, equivalent lambda={lam_eq:.9e} (exact)")


def _check_double_descent() -> None:
    ds, test, train = _double_descent()
    peak = int(np.argmax(test))
    print(f"Double descent (n=40, reps=40, seed=22): peak at d={int(ds[peak])}, "
          f"test MSE={test[peak]:.4f}; "
          f"d=39/40/41 test={test[np.where(ds==39)[0][0]]:.3f}/"
          f"{test[peak]:.3f}/{test[np.where(ds==41)[0][0]]:.3f}; "
          f"d=80 test={test[np.where(ds==80)[0][0]]:.4f}; "
          f"d=40 train={train[peak]:.2e}")
    assert int(ds[peak]) == 40
    assert test[peak] > 50.0
    assert test[np.where(ds == 80)[0][0]] < 0.02 * test[peak]
    assert train[peak] < 1e-6
    # Train error at d=40 is exact zero (up to round-off).
    print("Double-descent checks passed: interpolation threshold at d=n=40, second descent after it.")


def main() -> None:
    use_style()
    paths = [
        figure_concept(),
        figure_procedure(),
        figure_ridge(),
        figure_regularisers(),
        figure_geometry(),
    ]
    print("Lesson 22 v2 figures written:")
    for path in paths:
        print(f"  {path.name}")

    _check_worked_example()
    _check_original_scope()
    _check_weight_decay_and_dropout()
    _check_bias_variance()
    _check_l1_and_early_stopping()
    _check_double_descent()
    print("All Lesson 22 numerical assertions passed.")


if __name__ == "__main__":
    main()
