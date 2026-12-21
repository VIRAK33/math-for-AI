"""Generate the deterministic vector figures for Lesson 23 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson23.py

Every numerical claim used in the lesson text is asserted here.  There is no
randomness; reruns are byte-identical.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_AMBER,
    LIGHT_BLUE,
    LINE_GRAY,
    NAVY,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

OUTDIR = Path(__file__).resolve().parent

U16 = float(np.finfo(np.float16).eps / 2)
U32 = float(np.finfo(np.float32).eps / 2)
U64 = float(np.finfo(np.float64).eps / 2)


# ---------------------------------------------------------------------------
# Numerical ledger and assertions
# ---------------------------------------------------------------------------
def stable_softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    d = z - z.max()
    e = np.exp(d)
    return e / e.sum()


def naive_softmax(z, dtype=np.float64) -> np.ndarray:
    z = np.asarray(z, dtype=dtype)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        e = np.exp(z)
        return e / e.sum()


def var_naive(x, dtype):
    x = np.asarray(x, dtype=dtype)
    mu = np.mean(x, dtype=dtype)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return (np.mean((x * x).astype(dtype), dtype=dtype) - mu * mu).astype(dtype)


def var_two_pass(x, dtype):
    x = np.asarray(x, dtype=dtype)
    mu = np.mean(x, dtype=dtype)
    return np.mean(((x - mu) * (x - mu)).astype(dtype), dtype=dtype).astype(dtype)


def central_diff(h, dtype):
    w = dtype(2.0)
    hh = dtype(h)
    return ((w + hh) ** 3 - (w - hh) ** 3) / (dtype(2.0) * hh)


def forward_diff(h, dtype):
    w = dtype(2.0)
    hh = dtype(h)
    return ((w + hh) ** 3 - w**3) / hh


def check_ledger() -> None:
    """Assert every number quoted in the lesson and used in the figures."""
    # Main worked example: z = (1000, 1001, 999).
    z = np.array([1000.0, 1001.0, 999.0])
    m = z.max()
    d = z - m
    e = np.exp(d)
    S = e.sum()
    p = e / S
    lnS = math.log(S)
    lse = m + lnS
    assert np.allclose(d, [-1.0, 0.0, -2.0], atol=0, rtol=0)
    assert abs(S - 1.5032147244080551) < 1e-13
    assert np.allclose(e, [0.36787944117144233, 1.0, 0.1353352832366127], atol=1e-15)
    assert np.allclose(p, [0.24472847105479767, 0.6652409557748218, 0.09003057317038046],
                       atol=1e-12)
    assert abs(lnS - 0.4076059644443804) < 1e-12
    assert abs(lse - 1001.4076059644444) < 1e-10
    assert np.allclose(d - lnS, [-1.4076059644443804, -0.4076059644443804, -2.4076059644443804],
                       atol=1e-12)
    assert abs((lse - z[2]) - 2.4076059644443806) < 1e-10
    assert np.isnan(naive_softmax(z)).all()
    assert np.isnan(naive_softmax(np.array([1000.0, 1001.0]))).all()

    # S23 check: z = (1000, 1001) in float64.
    p2 = stable_softmax(np.array([1000.0, 1001.0]))
    assert np.allclose(p2, [0.2689414213699951, 0.7310585786300049], atol=1e-12)

    # Float32 log-softmax with a common offset 1e6.
    c = np.float32(1e6)
    zc = (c + np.array([1000.0, 1001.0, 999.0], dtype=np.float32)).astype(np.float32)
    mc = zc.max()
    dc = (zc - mc).astype(np.float32)
    ec = np.exp(dc)
    Sc = np.sum(ec, dtype=np.float32)
    lsec = (mc + np.log(Sc)).astype(np.float32)
    bad = (zc - lsec).astype(np.float32)
    good = (dc - np.log(Sc)).astype(np.float32)
    assert np.allclose(bad, [-1.4375, -0.4375, -2.4375], atol=1e-6)
    assert np.allclose(good, [-1.4076059, -0.40760595, -2.407606], atol=1e-5)

    # Variance with a large offset: exact variance is 1.25.
    d4 = np.array([1.0, 2.0, 3.0, 4.0])
    x32 = (np.float32(1e4) + d4.astype(np.float32)).astype(np.float32)
    assert float(var_naive(x32, np.float32)) == -8.0
    assert abs(float(var_two_pass(x32, np.float32)) - 1.25) < 1e-6
    assert float(np.mean(x32, dtype=np.float32)) == 10002.5
    assert float(np.mean((x32 * x32).astype(np.float32), dtype=np.float32)) == 100050000.0
    assert float(np.mean(x32, dtype=np.float32) ** 2) == 100050008.0

    x64 = (np.float64(1e8) + d4.astype(np.float64)).astype(np.float64)
    assert float(var_naive(x64, np.float64)) == 2.0
    assert abs(float(var_two_pass(x64, np.float64)) - 1.25) < 1e-12

    x16 = (np.float16(100) + d4.astype(np.float16)).astype(np.float16)
    assert float(var_naive(x16, np.float16)) == 0.0
    assert abs(float(var_two_pass(x16, np.float16)) - 1.25) < 1e-3
    x16big = (np.float16(130) + d4.astype(np.float16)).astype(np.float16)
    assert not np.isfinite(float(var_naive(x16big, np.float16)))
    assert abs(float(var_two_pass(x16big, np.float16)) - 1.25) < 1e-3

    # Finite differences for f(w) = w^3 at w = 2 (analytic derivative 12).
    assert abs(float(central_diff(1e-5, np.float64)) - 12.0) < 1e-9
    assert abs(float(central_diff(1e-5, np.float64)) - 12.0) < 1e-9
    assert float(central_diff(1e-9, np.float32)) == 0.0
    assert abs(float(central_diff(1e-9, np.float64)) - 12.0) > 5e-7
    assert abs(float(central_diff(1e-8, np.float64)) - 12.0) > 1e-7
    assert abs(float(central_diff(1e-2, np.float32)) - 12.0) < 2e-4

    # Gradient clipping examples.
    g = np.array([30.0, 40.0])
    assert abs(np.linalg.norm(g) - 50.0) < 1e-12
    assert np.allclose(g * (5.0 / 50.0), [3.0, 4.0])
    assert np.allclose(g * (1.0 / 50.0), [0.6, 0.8])
    g32 = np.array([3e20, 4e20, 0.0], dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        naive_norm = np.sqrt(np.sum(g32 * g32, dtype=np.float32))
    assert not np.isfinite(float(naive_norm))
    amax = float(np.max(np.abs(g32)))
    scaled_norm = amax * math.sqrt(float(np.sum((g32 / amax) ** 2, dtype=np.float32)))
    assert abs(scaled_norm - 5e20) < 1e15
    clipped = (g32 * np.float32(1.0 / scaled_norm)).astype(np.float32)
    assert np.allclose(clipped, [0.6, 0.8, 0.0], atol=1e-6)

    # Stable sigmoid / softplus checks in float32.
    xneg = np.float32(-20)
    t = np.exp(xneg)
    assert float(np.log1p(t)) == float(np.float32(2.0611537e-9))
    assert float(np.log(np.float32(1) + t)) == 0.0
    complement = float(
        np.float32(1) - np.float32(1) / (np.float32(1) + np.exp(xneg))
    )
    assert complement == 0.0

    # Float16 collapse of close large logits before the shift.
    a16 = np.array([10000, 10001, 9999], dtype=np.float16)
    assert (a16 == np.float16(10000)).all()

    # IEEE / bfloat16 parameters used in Table 1.
    f32 = np.finfo(np.float32)
    f64 = np.finfo(np.float64)
    f16 = np.finfo(np.float16)
    assert f16.nmant + 1 == 11 and f32.nmant + 1 == 24 and f64.nmant + 1 == 53
    assert abs(U32 - 2**-24) < 1e-20 and abs(U64 - 2**-53) < 1e-30
    assert abs(math.log(float(f32.max)) - 88.72283905206835) < 1e-10
    assert abs(math.log(float(f64.max)) - 709.782712893384) < 1e-9
    assert abs(math.log(float(f16.max)) - 11.089866488461016) < 1e-10
    assert abs(math.log(2) * (f64.minexp - f64.nmant) - (-744.4400719213812)) < 1e-9
    assert abs(math.log(2) * (f32.minexp - f32.nmant) - (-103.27892990343184)) < 1e-9


# ---------------------------------------------------------------------------
# Figure 1: the finite exponent window and the shifted softmax
# ---------------------------------------------------------------------------
def concept() -> None:
    use_style()
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.0, 2.78), gridspec_kw={"width_ratios": [1.8, 1.0]}
    )

    rows = [
        ("float64\n($\\ln\\Omega=709.8$)", 1.0, np.finfo(np.float64)),
        ("float32\n($\\ln\\Omega=88.7$)", 0.0, np.finfo(np.float32)),
    ]
    for label, y, info in rows:
        lo_sub = math.log10(float(info.smallest_subnormal))
        lo_norm = math.log10(float(info.tiny))
        hi = math.log10(float(info.max))
        axa.barh(y, lo_norm - lo_sub, left=lo_sub, height=0.30, color=LIGHT_AMBER,
                 edgecolor=AMBER, linewidth=0.7, zorder=3)
        axa.barh(y, hi - lo_norm, left=lo_norm, height=0.30, color=LIGHT_BLUE,
                 edgecolor=STEEL, linewidth=0.7, zorder=3)
        axa.plot([hi], [y], marker="D", color=NAVY, markersize=4.0, zorder=5)

    exp1000_log10 = 1000.0 / math.log(10.0)
    axa.axvline(exp1000_log10, color=CORAL, linestyle="--", linewidth=1.0, zorder=2)
    axa.text(exp1000_log10 - 8, 1.70, r"$e^{1000}\approx10^{434}$ (overflow)",
             ha="right", va="center", color=CORAL, fontsize=8.2, fontweight="bold")
    axa.text(-338, 1.70, r"underflow $\to0$", ha="left", va="center", color=GRAY, fontsize=7.8)
    axa.set_yticks([1.0, 0.0], [r[0] for r in rows], fontsize=8.2)
    axa.set_ylim(-0.62, 1.95)
    axa.set_xlim(-340, 470)
    axa.set_xticks([-300, -200, -100, 0, 100, 200, 300, 400])
    axa.set_xlabel(r"magnitude $10^{x}$ (log scale)", fontsize=9)
    axa.set_title("(a) Finite exponent window", fontsize=9.5)
    axa.text(-335, -0.52, "diamonds: largest finite value", fontsize=7.2, color=GRAY)
    polish_axes(axa, grid_axis="x")

    labels = [r"$e^{-2}$", r"$e^{-1}$", r"$e^{0}$", r"$S$"]
    values = [math.exp(-2), math.exp(-1), 1.0, 1.5032147244080551]
    colours = [STEEL, STEEL, STEEL, TEAL]
    xb = np.arange(len(values))
    axb.bar(xb, values, width=0.62, color=colours, edgecolor=NAVY, linewidth=0.65)
    for xi, v in zip(xb, values):
        axb.text(xi, v + 0.035, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0,
                 color=NAVY, fontweight="bold")
    axb.set_xticks(xb, labels, fontsize=9)
    axb.set_ylim(0, 1.78)
    axb.set_ylabel("value", fontsize=9)
    axb.set_title(r"(b) Shifted by $m=1001$", fontsize=9.5)
    axb.axhline(1.0, color=LINE_GRAY, linestyle=":", linewidth=0.8)
    polish_axes(axb, grid_axis="y")

    save_figure(fig, "lesson23-concept.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 3: stable sigmoid and softplus (epsilon placement)
# ---------------------------------------------------------------------------
def activations() -> None:
    use_style()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # (a) Three float32 sigmoid formulas on x in [-25, 0].
    x = np.linspace(-25.0, 0.0, 601, dtype=np.float32)
    xd = x.astype(np.float64)
    ref = np.where(xd >= 0, 1.0 / (1.0 + np.exp(-xd)), np.exp(xd) / (1.0 + np.exp(xd)))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        direct = (np.float32(1) / (np.float32(1) + np.exp(-x))).astype(np.float64)
        complement = (
            np.float32(1) - np.float32(1) / (np.float32(1) + np.exp(x))
        ).astype(np.float64)
        branch = np.where(
            x >= 0,
            np.float32(1) / (np.float32(1) + np.exp(-x)),
            np.exp(x) / (np.float32(1) + np.exp(x)),
        ).astype(np.float64)

    def rel(v):
        return np.maximum(np.abs(v - ref) / ref, 1e-11)

    axa.semilogy(x, rel(direct), color=STEEL, linewidth=1.7,
                 label=r"$1/(1+e^{-x})$ (and the branch form)")
    axa.semilogy(x, rel(complement), color=CORAL, linewidth=2.0,
                 label=r"$1-1/(1+e^{x})$ (complement)")
    axa.axhline(U32, color=LINE_GRAY, linestyle="--", linewidth=0.8)
    axa.text(-24.4, U32 * 1.6, r"$u=5.96\times10^{-8}$", fontsize=7.3, color=GRAY)
    axa.plot([-20.0], [1.0], "o", color=CORAL, markersize=4.5)
    axa.annotate("$x=-20$: true $2.06\\times10^{-9}$;\ncomplement returns $0$",
                 xy=(-20.0, 1.0), xytext=(-16.5, 1.7e-3), fontsize=7.5, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.8, shrinkB=3),
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none",
                           alpha=0.9))
    axa.set_xlim(-25, 0)
    axa.set_ylim(1e-9, 45)
    axa.set_xlabel(r"logit $x$", fontsize=9)
    axa.set_ylabel("relative error in float32", fontsize=9)
    axa.set_title("(a) $\\sigma(x)$: the complement form cancels", fontsize=9.5)
    axa.legend(loc="upper left", fontsize=6.9, handlelength=1.4, borderaxespad=0.25,
               framealpha=0.95, facecolor="white", edgecolor="none")
    polish_axes(axa)

    # (b) softplus correction log(1+e^{-t}) vs log1p(e^{-t}).
    t = np.linspace(0.05, 40.0, 500)
    tf = t.astype(np.float32)
    ref_sp = np.log1p(np.exp(-t))
    naive32 = np.log(np.float32(1) + np.exp(-tf)).astype(np.float64)
    lp32 = np.log1p(np.exp(-tf)).astype(np.float64)
    naive64 = np.log(1.0 + np.exp(-t))
    lp64 = np.log1p(np.exp(-t))

    def relsp(v):
        return np.maximum(np.abs(v - ref_sp) / ref_sp, 1e-18)

    axb.loglog(t, relsp(naive32), color=CORAL, linewidth=1.6, linestyle="--",
               label=r"$\log(1+t)$, float32")
    axb.loglog(t, relsp(lp32), color=TEAL, linewidth=1.9, label=r"$\log1p(t)$, float32")
    axb.loglog(t, relsp(naive64), color=AMBER, linewidth=1.5, linestyle="--",
               label=r"$\log(1+t)$, float64")
    axb.loglog(t, relsp(lp64), color=STEEL, linewidth=1.7, label=r"$\log1p(t)$, float64")
    thr32 = -math.log(U32 / 2)
    thr64 = -math.log(U64 / 2)
    axb.axvline(thr32, color=CORAL, linestyle=":", linewidth=0.8)
    axb.axvline(thr64, color=AMBER, linestyle=":", linewidth=0.8)
    axb.text(thr32 + 0.8, 1.45, "float32: 0", ha="left", va="center",
             fontsize=7.0, color=CORAL)
    axb.text(39.5, 1.45, "float64: 0", ha="right", va="center", fontsize=7.0, color=AMBER)
    axb.set_xlim(0.05, 40)
    axb.set_ylim(1e-18, 2.2)
    axb.set_xlabel(r"$t=|x|$", fontsize=9)
    axb.set_ylabel(r"relative error of $\log(1+e^{-t})$", fontsize=9)
    axb.set_title(r"(b) softplus tail: $\log1p$ preserves small terms", fontsize=9.5)
    axb.legend(loc="upper left", fontsize=6.9, handlelength=1.4, labelspacing=0.25,
               borderaxespad=0.25)
    polish_axes(axb)

    save_figure(fig, "lesson23-activations.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 4: cancellation in the naive variance
# ---------------------------------------------------------------------------
def variance() -> None:
    use_style()
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    d4 = np.array([1.0, 2.0, 3.0, 4.0])
    true_var = 1.25

    for dtype, lo, hi, n, c_naive, c_two, name in [
        (np.float32, 1.0, 6.0, 130, CORAL, TEAL, "float32"),
        (np.float64, 1.0, 10.0, 170, AMBER, STEEL, "float64"),
    ]:
        Ms = np.logspace(lo, hi, n)
        err_naive, err_two = [], []
        for M in Ms:
            x = (dtype(M) + d4.astype(dtype)).astype(dtype)
            a = float(var_naive(x, dtype))
            b = float(var_two_pass(x, dtype))
            err_naive.append(abs(a - true_var) / true_var if np.isfinite(a) else np.nan)
            err_two.append(abs(b - true_var) / true_var)
        axa.loglog(Ms, np.maximum(err_naive, 1e-17), ".", markersize=3.2, color=c_naive,
                   label=f"naive, {name}")

    guide32 = np.logspace(1.0, 6.0, 60)
    guide64 = np.logspace(1.0, 10.0, 80)
    axa.loglog(guide32, U32 * guide32**2 / true_var, "--", color=GRAY, linewidth=0.75)
    axa.loglog(guide64, U64 * guide64**2 / true_var, "--", color=GRAY, linewidth=0.75)
    axa.text(7e3, 2.5e2, r"dashed: $uM^2/\mathrm{Var}$", fontsize=7.0, color=GRAY)
    axa.axhline(U32, color=TEAL, linestyle=":", linewidth=0.7)
    axa.axhline(U64, color=STEEL, linestyle=":", linewidth=0.7)
    axa.text(12, U32 * 1.7, r"$u_{32}$: two-pass floor", fontsize=7.0, color=TEAL)
    axa.text(12, U64 * 1.7, r"$u_{64}$: two-pass floor", fontsize=7.0, color=STEEL)
    axa.plot([1e4], [abs(-8.0 - true_var) / true_var], "o", markersize=7.0,
             markerfacecolor="none", markeredgecolor=CORAL, markeredgewidth=1.0)
    axa.annotate(r"$M=10^4$: $-8.0$ vs $1.25$", xy=(1e4, 7.4), xytext=(2.5e2, 2.0e-5),
                 fontsize=7.4, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.75))
    axa.plot([1e8], [abs(2.0 - true_var) / true_var], "o", markersize=7.0,
             markerfacecolor="none", markeredgecolor=AMBER, markeredgewidth=1.0)
    axa.annotate(r"$M=10^8$: $2.0$ vs $1.25$", xy=(1e8, 0.6), xytext=(4.0e6, 4.0e-7),
                 fontsize=7.4, color=AMBER,
                 arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=0.75))
    axa.set_xlim(8, 2e10)
    axa.set_ylim(1e-17, 1e5)
    axa.set_xlabel(r"offset $M$ in $x_i=M+(1,2,3,4)$", fontsize=8.6)
    axa.set_ylabel("relative error of variance", fontsize=8.6)
    axa.set_title(r"(a) Naive $E[X^2]-\mu^2$ versus two-pass", fontsize=9.5)
    axa.legend(loc="upper left", fontsize=7.0, handlelength=1.2, borderaxespad=0.25,
               framealpha=0.95, facecolor="white", edgecolor="none")
    polish_axes(axa)

    # (b) float16: naive estimate versus two-pass as the offset grows.
    Ms16 = np.arange(10, 260, 10, dtype=np.float16)
    naive16, two16 = [], []
    for M in Ms16:
        x = (M + d4.astype(np.float16)).astype(np.float16)
        with np.errstate(over="ignore", invalid="ignore"):
            naive16.append(float(var_naive(x, np.float16)))
            two16.append(float(var_two_pass(x, np.float16)))
    finite = np.array([v if np.isfinite(v) else np.nan for v in naive16], dtype=float)
    axb.plot(Ms16.astype(float), finite, "o", markersize=3.8, color=CORAL,
             label="naive $E[X^2]-\\mu^2$")
    axb.plot(Ms16.astype(float), two16, "s", markersize=3.2, color=TEAL,
             label="two-pass")
    axb.axhline(true_var, color=NAVY, linestyle="--", linewidth=0.9)
    axb.text(12, true_var + 0.07, "true variance $1.25$", fontsize=7.4, color=NAVY)
    overflow = [m for m, v in zip(Ms16.astype(float), naive16) if not np.isfinite(v)]
    axb.plot(overflow, [2.55] * len(overflow), "x", markersize=4.2, color=CORAL)
    axb.annotate("naive $=\\infty$: the float16 sum\nof squares exceeds 65504",
                 xy=(180, 2.55), xytext=(65, 2.05), fontsize=7.0, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.75))
    axb.annotate("naive $=0$ for $M=50\\ldots120$", xy=(95, 0.0), xytext=(28, 0.55),
                 fontsize=7.0, color=CORAL,
                 arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.75))
    axb.set_xlim(0, 260)
    axb.set_ylim(-0.12, 2.78)
    axb.set_xlabel("offset $M$", fontsize=8.6)
    axb.set_ylabel("variance estimate (float16)", fontsize=8.6)
    axb.set_title("(b) float16: two-pass survives at 1.25", fontsize=9.5)
    axb.legend(loc="lower right", fontsize=7.2, handlelength=1.3, borderaxespad=0.25,
               framealpha=0.95, facecolor="white", edgecolor="none")
    polish_axes(axb)

    save_figure(fig, "lesson23-variance.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 5: finite-difference step trade-off and gradient clipping
# ---------------------------------------------------------------------------
def numerics() -> None:
    use_style()
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.95))

    # (a) |D(h) - 12| for f(w)=w^3 at w=2.
    hs64 = np.logspace(-14, -1, 240)
    e64 = np.array([abs(float(central_diff(h, np.float64)) - 12.0) for h in hs64])
    hs32 = np.logspace(-7.3, -1, 170)
    e32 = np.array([abs(float(central_diff(h, np.float32)) - 12.0) for h in hs32])
    hf64 = np.logspace(-10, -0.6, 150)
    ef64 = np.array([abs(float(forward_diff(h, np.float64)) - 12.0) for h in hf64])

    axa.loglog(hs64, np.maximum(e64, 1e-13), color=STEEL, linewidth=1.5,
               label="central, float64")
    axa.loglog(hs32, np.maximum(e32, 1e-13), color=CORAL, linewidth=1.5,
               label="central, float32")
    axa.loglog(hf64, np.maximum(ef64, 1e-13), color=AMBER, linewidth=1.3, linestyle="--",
               label="forward, float64")
    # Reference slopes.
    hh = np.logspace(-9, -2.5, 40)
    axa.loglog(hh, hh**2, color=LINE_GRAY, linewidth=0.8, linestyle=":")
    axa.text(3e-4, 2.5e-6, r"truncation $\propto h^2$", fontsize=7.0, color=GRAY)
    hr = np.logspace(-14, -6, 40)
    axa.loglog(hr, 8 * U64 / hr, color=LINE_GRAY, linewidth=0.8, linestyle="-.")
    axa.text(2e-12, 1.5e1, r"rounding $\propto u/h$", fontsize=7.0, color=GRAY)
    hstar64 = (8 * U64) ** (1 / 3)
    hstar32 = (8 * U32) ** (1 / 3)
    axa.axvline(hstar64, color=STEEL, linestyle=":", linewidth=0.8)
    axa.axvline(hstar32, color=CORAL, linestyle=":", linewidth=0.8)
    axa.text(hstar64 * 1.5, 4e-12, r"$h^*_{64}$", fontsize=7.2, color=STEEL)
    axa.text(hstar32 * 0.42, 4e-12, r"$h^*_{32}$", fontsize=7.2, color=CORAL)
    axa.set_xlim(1e-14, 1e-1)
    axa.set_ylim(1e-13, 3e1)
    axa.set_xlabel(r"step $h$", fontsize=8.8)
    axa.set_ylabel(r"$|D(h)-12|$", fontsize=8.8)
    axa.set_title(r"(a) $f(w)=w^3$ at $w=2$: $h\approx(8u)^{1/3}$", fontsize=9.5)
    axa.legend(loc="lower left", fontsize=6.9, handlelength=1.4, borderaxespad=0.25)
    polish_axes(axa)

    # (b) global norm clipping map.
    a = np.logspace(-0.6, 2.3, 300)
    axb.loglog(a, a, color=LINE_GRAY, linestyle="--", linewidth=0.9, label="no clipping")
    axb.loglog(a, np.minimum(a, 1.0), color=CORAL, linewidth=1.8, label=r"$c=1$")
    axb.loglog(a, np.minimum(a, 5.0), color=STEEL, linewidth=1.8, label=r"$c=5$")
    for y, col, val in [(1.0, CORAL, r"$c=1$: $1/50$"), (5.0, STEEL, r"$c=5$: $0.1$")]:
        axb.plot([50.0], [y], "o", color=col, markersize=4.8)
        axb.annotate(val, xy=(50.0, y), xytext=(5.5, y * 0.42 + 0.12), fontsize=7.2, color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
    axb.plot([50.0], [50.0], "o", color=GRAY, markersize=4.2)
    axb.text(52, 66, r"unclipped $(50)$", fontsize=7.0, color=GRAY)
    axb.set_xlim(0.25, 200)
    axb.set_ylim(0.25, 200)
    axb.set_xlabel(r"unclipped norm $\|g\|_2$", fontsize=8.8)
    axb.set_ylabel(r"clipped norm $\|\mathrm{clip}_c(g)\|_2$", fontsize=8.8)
    axb.set_title(r"(b) global norm clipping: scale $=\min(1,c/\|g\|)$", fontsize=9.5)
    axb.legend(loc="upper left", fontsize=7.2, handlelength=1.4, borderaxespad=0.25)
    polish_axes(axb)

    save_figure(fig, "lesson23-numerics.pdf", OUTDIR)


def main() -> None:
    check_ledger()
    concept()
    activations()
    variance()
    numerics()
    print("Lesson 23 figures: all ledger assertions passed; wrote 4 vector PDFs.")


if __name__ == "__main__":
    main()
