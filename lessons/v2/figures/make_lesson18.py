"""Generate the deterministic vector figures for Lesson 18 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson18.py

Every plotted number is computed below, and ``verify()`` asserts the key
values that appear in the lesson text before any figure is written.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LIGHT_PURPLE,
    LINE_GRAY,
    NAVY,
    SOFT_BLUE,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

OUTDIR = Path(__file__).resolve().parent
LN2 = float(np.log(2.0))


# ---------------------------------------------------------------------------
# Information-theoretic primitives (all in nats)
# ---------------------------------------------------------------------------
def entropy(p) -> float:
    p = np.asarray(p, dtype=float)
    m = p > 0
    return float(-(p[m] * np.log(p[m])).sum())


def cross_entropy(p, q) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    return float(-(p[m] * np.log(q[m])).sum())


def kl(p, q) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    m = p > 0
    with np.errstate(divide="ignore"):
        return float((p[m] * np.log(p[m] / q[m])).sum())


def binary_entropy(t):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    m = (t > 0) & (t < 1)
    tm = t[m]
    out[m] = -tm * np.log(tm) - (1 - tm) * np.log(1 - tm)
    return out


def assert_close(name: str, got: float, want: float, tol: float = 1e-9) -> None:
    if not np.isfinite(got) or abs(got - want) > tol:
        raise AssertionError(f"{name}: got {got!r}, expected {want!r}")
    print(f"  {name:>28s} = {got:.9f}  (expected {want:.9f})")


def verify() -> None:
    """Assert every headline number quoted in lesson-18-v2.tex."""
    print("Lesson 18 numerical ledger")
    p = np.array([0.5, 0.5])
    q = np.array([0.9, 0.1])
    r = np.array([0.6, 0.4])
    s = np.array([0.99, 0.01])

    assert_close("H(p)", entropy(p), LN2)
    assert_close("H(q)", entropy(q), np.log(10.0) - 1.8 * np.log(3.0))
    assert_close("H(r)", entropy(r), 0.6730116670092565)
    assert_close("H(s)", entropy(s), 0.05600153435484735)
    assert_close("CE(p,q)", cross_entropy(p, q), np.log(10.0 / 3.0))
    assert_close("KL(p||q)", kl(p, q), np.log(5.0 / 3.0))
    assert_close("KL(q||p)", kl(q, p), 0.3680642071684971)
    assert_close("CE(p,r)", cross_entropy(p, r), 0.7135581778200728)
    assert_close("KL(p||r)", kl(p, r), 0.020410997260127586)
    assert_close("KL(r||p)", kl(r, p), 0.020135513550688863)
    assert_close("CE(p,s)", cross_entropy(p, s), 2.307610260920796)
    assert_close("KL(p||s)", kl(p, s), 1.614463080360851)
    assert_close("KL(s||p)", kl(s, p), 0.637145646205098)
    assert_close("PPL(p,q)", float(np.exp(cross_entropy(p, q))), 10.0 / 3.0)

    # Binary entropy, its derivative and the Jensen gap.
    assert_close("h(0.5)", float(binary_entropy(0.5)), LN2)
    assert_close("h(0.9)", float(binary_entropy(0.9)), 0.3250829733914482)
    assert_close("h(0.1)", float(binary_entropy(0.1)), 0.3250829733914482)
    assert_close("h(0.25)", float(binary_entropy(0.25)), 0.5623351446188083)
    assert_close("h'(0.9)", float(np.log(0.1 / 0.9)), -2.1972245773362196)
    a, b, lam = np.array([0.9, 0.1]), np.array([0.1, 0.9]), 0.5
    mix = lam * a + (1 - lam) * b
    gap = entropy(mix) - (lam * entropy(a) + (1 - lam) * entropy(b))
    assert_close("Jensen gap", gap, 0.3680642071684971)

    # Direction, triangle inequality and support.
    P, R, Q = np.array([0.99, 0.01]), np.array([0.01, 0.99]), np.array([0.5, 0.5])
    assert_close("KL(P||Q)", kl(P, Q), 0.637145646205098)
    assert_close("KL(Q||R)", kl(Q, R), 1.614463080360851)
    assert_close("KL(P||R)", kl(P, R), 4.5032174531318985)
    assert kl(P, R) > kl(P, Q) + kl(Q, R), "triangle inequality should fail"
    pz, qz = np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.25, 0.25])
    assert_close("KL(pz||qz)", kl(pz, qz), 0.34657359027997264)
    assert np.isinf(kl(qz, pz)), "KL(qz||pz) should be infinite"
    u = np.ones(3) / 3.0
    qe = 0.9 * qz + 0.1 * u
    assert_close("KL(pz||q_0.1)", kl(pz, qe), 0.3471294547063179)
    pd = np.array([0.495, 0.495, 0.01])
    assert_close("KL(qz||p_0.01)", kl(qz, pd), 0.63896991296719)

    # Gaussian KL(N(mu, sigma^2) || N(0,1)).
    def gkl(mu, sig):
        return 0.5 * (mu**2 + sig**2 - 1.0 - np.log(sig**2))

    for mu, sig, want in [
        (0.0, 1.0, 0.0),
        (2.0, 1.0, 2.0),
        (0.5, 1.0, 0.125),
        (0.0, 0.5, 0.3181471805599453),
        (0.0, 2.0, 0.8068528194400547),
        (1.0, 2.0, 1.3068528194400547),
    ]:
        assert_close(f"KL(N({mu},{sig}^2)||N(0,1))", gkl(mu, sig), want)

    # Lesson 15 spam table: rows free/not-free, columns spam/not-spam.
    J = np.array([[0.21, 0.04], [0.09, 0.66]])
    px, py = J.sum(1), J.sum(0)
    hx, hy, hxy = entropy(px), entropy(py), entropy(J.ravel())
    assert_close("H(free)", hx, 0.5623351446188083)
    assert_close("H(spam)", hy, 0.6108643020548934)
    assert_close("H(free,spam)", hxy, 0.9474463579236763)
    contrib = J * np.log(J / (px[:, None] * py[None, :]))
    mi = float(contrib.sum())
    assert_close("I(free;spam)", mi, 0.22575308875002548)
    assert_close("H(spam|free)", hxy - hx, 0.38511121330486797)
    assert_close("H(free|spam)", hxy - hy, 0.33658205586878287)
    assert mi <= min(hx, hy) + 1e-12, "MI bound"
    assert_close("H(0.4) (v1 slip)", entropy([0.4, 0.6]), 0.6730116670092565)
    assert_close("H(0.3)", entropy([0.3, 0.7]), 0.6108643020548934)

    # Perplexity ledger.
    assert_close("exp(2.30)", float(np.exp(2.30)), 9.974182454814718)
    assert_close("ln(50000)", float(np.log(50000.0)), 10.819778284410283)
    assert_close("2.30/ln2", 2.30 / LN2, 3.3181985940446155)
    print("All Lesson 18 values verified.\n")


# ---------------------------------------------------------------------------
# Figure 1: surprisal and entropy as expected surprisal
# ---------------------------------------------------------------------------
def conceptual() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 2.95))

    # (a) surprisal curve I(p) = -ln p.
    pr = np.linspace(0.004, 1.0, 800)
    ax_a.plot(pr, -np.log(pr), color=NAVY, linewidth=2.0, zorder=3)
    ax_a.fill_between(pr, 0, -np.log(pr), color=LIGHT_BLUE, alpha=0.35, zorder=1)
    pts = [(0.9, 0.30, "left"), (0.5, 1.22, "left"), (0.1, 2.72, "left"), (0.01, 4.15, "left")]
    for px, ty, ha in pts:
        py = -np.log(px)
        ax_a.plot([px], [py], "o", color=CORAL, markersize=5.0, zorder=5)
        ax_a.annotate(
            f"{px:g} → {py:.3f}",
            xy=(px, py),
            xytext=(px + (0.05 if px > 0.02 else 0.10), ty),
            fontsize=8.0,
            color=CORAL,
            fontweight="bold",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.7, shrinkA=0, shrinkB=2),
        )
    ax_a.text(
        0.985,
        4.78,
        "a certain outcome ($p=1$)\nhas zero surprise",
        ha="right",
        va="top",
        fontsize=7.7,
        color=GRAY,
    )
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 5.0)
    ax_a.set_xlabel(r"probability $p$ of the outcome")
    ax_a.set_ylabel(r"surprisal $-\ln p$ (nats)")
    ax_a.set_title(r"(a) Surprisal of one outcome: $I(p)=-\ln p$", fontsize=9.7)
    polish_axes(ax_a)

    # (b) entropy = p-weighted average of the surprise bars.
    p = np.array([0.5, 0.25, 0.125, 0.125])
    surp = -np.log(p)
    x = np.arange(4)
    ax_b.bar(
        x,
        surp,
        width=0.62,
        color=LIGHT_BLUE,
        edgecolor=STEEL,
        linewidth=0.9,
        zorder=2,
        label=r"surprisal $I_k=-\ln p_k$",
    )
    ax_b.bar(
        x,
        p * surp,
        width=0.34,
        color=STEEL,
        edgecolor=NAVY,
        linewidth=0.7,
        zorder=3,
        label=r"weighted $p_k I_k$",
    )
    for xi, ik, wk in zip(x, surp, p * surp):
        ax_b.text(xi, ik + 0.055, f"{ik:.3f}", ha="center", va="bottom", color=NAVY,
                  fontsize=7.8, fontweight="bold")
        if wk > 0.3:
            ax_b.text(xi, wk / 2, f"{wk:.3f}", ha="center", va="center", color="white",
                      fontsize=7.2, fontweight="bold")
    h = entropy(p)
    ax_b.axhline(h, color=CORAL, linestyle="--", linewidth=1.2, zorder=4)
    ax_b.axhline(np.log(4.0), color=LINE_GRAY, linestyle=":", linewidth=1.0, zorder=1)
    ax_b.text(-0.52, 2.94, f"dashed: $H(p)={h:.3f}$ nats $=1.75$ bits",
              ha="left", va="top", color=CORAL, fontsize=7.4, fontweight="bold")
    ax_b.text(-0.52, 2.66, r"dotted: maximum for 4 outcomes, $\ln 4=1.386$",
              ha="left", va="top", color=GRAY, fontsize=7.2)
    ax_b.set_xticks(x, [f"outcome {i+1}\n$p={pk:g}$" for i, pk in enumerate(p)], fontsize=8.0)
    ax_b.set_xlim(-0.6, 3.6)
    ax_b.set_ylim(0, 3.45)
    ax_b.set_ylabel("surprisal (nats)")
    ax_b.set_title(r"(b) Entropy is the $p$-weighted mean of surprisal", fontsize=9.7)
    ax_b.legend(loc="upper center", ncol=2, fontsize=7.0, handlelength=1.1,
                columnspacing=1.0, borderaxespad=0.15)
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson18-conceptual.pdf", OUTDIR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: annotated procedure for the worked identity
# ---------------------------------------------------------------------------
def _card(ax, x0, y0, w, h, fc, ec, heading, lines, *, head_size=8.0,
          line_size=7.05, bold_last=False) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=1.3",
            linewidth=1.0,
            edgecolor=ec,
            facecolor=fc,
            zorder=2,
        )
    )
    ax.text(x0 + w / 2, y0 + h - 6.0, heading, ha="center", va="center",
            fontsize=head_size, fontweight="bold", color=NAVY, zorder=3)
    step = 9.2 if len(lines) == 3 else 8.0
    first = y0 + h - 16.0
    for k, line in enumerate(lines):
        ax.text(
            x0 + w / 2,
            first - k * step,
            line,
            ha="center",
            va="center",
            fontsize=line_size,
            color=NAVY,
            zorder=3,
            fontweight=("bold" if (bold_last and k == len(lines) - 1) else "normal"),
        )


def procedure() -> None:
    use_style()
    fig = plt.figure(figsize=(7.0, 3.35))
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    xs = [0.8, 26.2, 51.6, 77.0]
    w, y_top, h_top = 22.0, 68.0, 29.0
    top = [
        (LIGHT_BLUE, STEEL, r"1 $\cdot$ Entropy of $p$",
         [r"$H(p)=0.693147$ nats", r"$=1$ bit $=\ln 2$"]),
        (LIGHT_GREEN, TEAL, r"2 $\cdot$ Divergence",
         [r"$\mathrm{KL}(p\Vert q)=0.510826$", r"$=\ln(5/3)$ nats"]),
        (AMBER_FILL, AMBER, r"3 $\cdot$ Cross-entropy",
         [r"$H(p,q)=1.203973$ nats", r"$=\ln(10/3)=1.737$ bits"]),
        (LIGHT_PURPLE, "#7B61A8", r"4 $\cdot$ Perplexity",
         [r"$e^{H(p,q)}=3.3333$", r"$=10/3$"]),
    ]
    for x0, (fc, ec, heading, lines) in zip(xs, top):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y_top), w, h_top,
                boxstyle="round,pad=0.0,rounding_size=1.5",
                linewidth=1.15, edgecolor=ec, facecolor=fc, zorder=2,
            )
        )
        ax.text(x0 + w / 2, y_top + h_top - 6.6, heading, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=NAVY, zorder=3)
        ax.text(x0 + w / 2, y_top + h_top - 15.2, lines[0], ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=NAVY, zorder=3)
        ax.text(x0 + w / 2, y_top + h_top - 22.8, lines[1], ha="center", va="center",
                fontsize=7.4, color=NAVY, zorder=3)

    # Connectors and operation labels between the top boxes.
    labels = ["+", "=", r"$\exp(\cdot)$"]
    for k, lab in enumerate(labels):
        x_from = xs[k] + w + 0.15
        x_to = xs[k + 1] - 0.15
        ax.add_patch(
            FancyArrowPatch(
                (x_from, y_top + h_top / 2), (x_to, y_top + h_top / 2),
                arrowstyle="-|>", mutation_scale=9, linewidth=1.2, color=GRAY, zorder=1,
            )
        )
        ax.text((x_from + x_to) / 2, y_top + h_top / 2 + 3.0, lab, ha="center", va="bottom",
                fontsize=8.2, color=GRAY, fontweight="bold")

    # Per-outcome ledgers below the first three boxes.
    ledgers = [
        ["$k=1$: $-0.5\\ln 0.5=0.346574$", "$k=2$: $-0.5\\ln 0.5=0.346574$",
         r"sum $=0.693147$"],
        ["$k=1$: $0.5\\ln(0.5/0.9)=-0.293893$", "$k=2$: $0.5\\ln(0.5/0.1)=+0.804719$",
         r"sum $=+0.510826$"],
        ["$k=1$: $-0.5\\ln 0.9=0.052680$", "$k=2$: $-0.5\\ln 0.1=1.151293$",
         r"sum $=1.203973$"],
    ]
    card_fc = [SOFT_BLUE, "#F1FAF7", "#FDF8EE"]
    card_ec = [STEEL, TEAL, AMBER]
    y_card, h_card = 11.0, 48.0
    for k in range(3):
        _card(ax, xs[k], y_card, w, h_card, card_fc[k], card_ec[k],
              r"per-outcome ledger", ledgers[k], bold_last=True)
        ax.add_patch(
            FancyArrowPatch(
                (xs[k] + w / 2, y_top - 0.2), (xs[k] + w / 2, y_card + h_card + 0.2),
                arrowstyle="-|>", mutation_scale=8, linewidth=0.9, color=LINE_GRAY, zorder=1,
            )
        )

    _card(ax, xs[3], y_card, w, h_card, "#F7F3FB", "#7B61A8", "checks and contrast",
          [r"$0.693147+0.510826$", r"$=1.203973$  ✓",
           r"swap: $\mathrm{KL}(q\Vert p)=0.368064$",
           r"$\mathrm{CE}(q,p)=\ln 2=0.693147$"],
          line_size=7.0)

    save_figure(fig, "lesson18-procedure.pdf", OUTDIR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: binary entropy, concavity and the Jensen gap
# ---------------------------------------------------------------------------
def binary_entropy_figure() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.85))

    # (a) h(p) with a chord between p=0.1 and p=0.9.
    t = np.linspace(1e-5, 1 - 1e-5, 900)
    h = binary_entropy(t)
    ax_a.plot(t, h, color=NAVY, linewidth=2.0, zorder=4, label=r"$h(p)$")
    ha, hb = float(binary_entropy(0.1)), float(binary_entropy(0.9))
    chord_mid = 0.5 * (ha + hb)
    ax_a.plot([0.1, 0.9], [ha, hb], color=CORAL, linestyle="--", linewidth=1.4, zorder=3,
              label="chord")
    ax_a.fill_between([0.1, 0.9], [ha, hb], binary_entropy([0.1, 0.9]), color=CORAL, alpha=0.10)
    ax_a.plot([0.1, 0.9, 0.5], [ha, hb, chord_mid], "o", color=CORAL, markersize=4.2, zorder=5)
    ax_a.plot([0.5], [LN2], "o", color=STEEL, markersize=5.5, zorder=6)
    ax_a.annotate(
        "", xy=(0.5, LN2 - 0.012), xytext=(0.5, chord_mid + 0.012),
        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.0, shrinkA=0, shrinkB=0),
    )
    ax_a.text(0.535, 0.475, "Jensen gap\n$0.368064$ nats", color=CORAL, fontsize=7.9,
              fontweight="bold", ha="left", va="center")
    ax_a.annotate(
        r"maximum at $p=\frac{1}{2}$:" "\n" r"$0.693147$ nats $=1$ bit",
        xy=(0.5, LN2), xytext=(0.55, 0.735), fontsize=7.8, color=STEEL,
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.8, shrinkB=2),
    )
    ax_a.text(0.985, 0.025, r"$h(0)=h(1)=0$", fontsize=7.8, color=GRAY, ha="right", va="bottom")
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 0.84)
    ax_a.set_xlabel(r"$p=P(X=1)$")
    ax_a.set_ylabel("binary entropy (nats)")
    ax_a.set_title(r"(a) $h(p)$ is concave: every chord lies below it", fontsize=9.4)
    ax_a.legend(loc="upper left", fontsize=7.1, handlelength=1.4, borderaxespad=0.2)
    polish_axes(ax_a)
    sec = ax_a.secondary_yaxis(
        "right", functions=(lambda v: v / LN2, lambda v: v * LN2)
    )
    sec.set_ylabel("entropy (bits)", color=GRAY, fontsize=9)
    sec.tick_params(colors=GRAY, labelsize=8)

    # (b) mixing p=(0.9,0.1) and r=(0.1,0.9) with weight lambda.
    lam = np.linspace(0.0, 1.0, 500)
    h_mix = binary_entropy(0.1 + 0.8 * lam)
    avg = np.full_like(lam, ha)
    ax_b.fill_between(lam, avg, h_mix, color=LIGHT_GREEN, alpha=0.8, zorder=1,
                      label="Jensen gap")
    ax_b.plot(lam, h_mix, color=NAVY, linewidth=2.0, zorder=4,
              label=r"$h(\lambda p+(1-\lambda)r)$")
    ax_b.plot(lam, avg, color=CORAL, linestyle="--", linewidth=1.6, zorder=3,
              label=r"$\lambda h(p)+(1-\lambda)h(r)$")
    ax_b.plot([0.5], [LN2], "o", color=STEEL, markersize=5.5, zorder=5)
    ax_b.plot([0.5], [ha], "o", color=CORAL, markersize=5.0, zorder=5)
    ax_b.annotate(
        "", xy=(0.5, LN2 - 0.012), xytext=(0.5, ha + 0.012),
        arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.0, shrinkA=0, shrinkB=0),
    )
    ax_b.text(0.535, 0.505, "Jensen gap\n$0.368064$ nats", color=TEAL, fontsize=7.9,
              fontweight="bold", ha="left", va="center")
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 0.80)
    ax_b.set_xlabel(r"mixing weight $\lambda$ in $m=\lambda p+(1-\lambda)r$")
    ax_b.set_ylabel("binary entropy (nats)")
    ax_b.set_title(r"(b) Mixing two laws cannot lower entropy", fontsize=9.4)
    ax_b.legend(loc="lower center", fontsize=7.1, handlelength=1.3, borderaxespad=0.2)
    polish_axes(ax_b)

    save_figure(fig, "lesson18-binary-entropy.pdf", OUTDIR)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: KL asymmetry and the directional cross-entropy decomposition
# ---------------------------------------------------------------------------
def kl_asymmetry() -> None:
    use_style()
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [1.04, 1.0]}
    )

    q = np.array([0.9, 0.1])
    t = np.linspace(0.004, 0.996, 900)
    pt = np.stack([t, 1 - t], axis=1)
    fwd = np.array([kl(x, q) for x in pt])
    rev = np.array([kl(q, x) for x in pt])
    ax_a.plot(t, fwd, color=STEEL, linewidth=2.0, zorder=4, label=r"$\mathrm{KL}(p_t\Vert q)$")
    ax_a.plot(t, rev, color=CORAL, linewidth=2.0, linestyle="--", zorder=4,
              label=r"$\mathrm{KL}(q\Vert p_t)$")
    # Mark the two informative values at t = 1/2 and the crossing at t = 1/10.
    ax_a.plot([0.5, 0.5], [kl([0.5, 0.5], q), kl(q, [0.5, 0.5])], "o", color=NAVY, markersize=4.5,
              zorder=6)
    ax_a.annotate(
        r"$t=\frac{1}{2}$: $0.510826$ (steel)" "\n" r"$0.368064$ (coral)",
        xy=(0.5, 0.44), xytext=(0.53, 1.55), fontsize=7.8, color=NAVY,
        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8, shrinkA=2, shrinkB=4),
    )
    ax_a.plot([0.1], [kl([0.1, 0.9], q)], "o", color=TEAL, markersize=4.5, zorder=6)
    ax_a.annotate(
        "crossing at $t=0.1$:\nrelabelling symmetry",
        xy=(0.1, 1.7578), xytext=(0.22, 2.08), fontsize=7.4, color=TEAL,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.8, shrinkA=2, shrinkB=3),
    )
    ax_a.plot([0.9], [0.0], "o", color=GREEN, markersize=4.8, zorder=6)
    ax_a.text(0.02, 0.07, r"both vanish at $t=0.9$ ($p_t=q$)", fontsize=7.4, color=GREEN,
              ha="left", va="bottom")
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 3.0)
    ax_a.set_xlabel(r"$t$ in $p_t=(t,1-t)$")
    ax_a.set_ylabel("KL divergence (nats)")
    ax_a.set_title(r"(a) Same pair, two directions, two values", fontsize=9.4)
    ax_a.legend(loc="upper center", fontsize=7.4, handlelength=1.5, borderaxespad=0.25)
    polish_axes(ax_a)

    # (b) stacked cross-entropy bars for directed pairs.
    p = np.array([0.5, 0.5])
    r = np.array([0.99, 0.01])
    pairs = [
        ("CE$(p,q)$", p, q),
        ("CE$(q,p)$", q, p),
        ("CE$(p,r)$", p, r),
        ("CE$(r,p)$", r, p),
    ]
    x = np.arange(len(pairs))
    ent = np.array([entropy(a) for _, a, _ in pairs])
    div = np.array([kl(a, b) for _, a, b in pairs])
    ax_b.bar(x, ent, width=0.62, color=STEEL, edgecolor="white", linewidth=0.8,
             label=r"$H(\mathrm{first})$")
    ax_b.bar(x, div, width=0.62, bottom=ent, color=CORAL, edgecolor="white", linewidth=0.8,
             label=r"$\mathrm{KL}(\mathrm{first}\Vert\mathrm{second})$")
    for xi, e, d in zip(x, ent, div):
        total = e + d
        ax_b.text(xi, total + 0.045, f"{total:.4f}", ha="center", va="bottom", color=NAVY,
                  fontsize=8.2, fontweight="bold")
        if d > 0.15:
            ax_b.text(xi, e + d / 2, f"{d:.3f}", ha="center", va="center", color="white",
                      fontsize=7.2, fontweight="bold")
        if e > 0.12:
            ax_b.text(xi, e / 2, f"{e:.3f}", ha="center", va="center", color="white",
                      fontsize=7.2, fontweight="bold")
    ax_b.set_xticks(x, [name for name, _, _ in pairs], fontsize=8.3)
    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(0, 2.75)
    ax_b.set_ylabel("cross-entropy (nats)")
    ax_b.set_title("(b) Direction changes the floor and the penalty", fontsize=9.4)
    ax_b.legend(loc="upper left", fontsize=7.2, handlelength=1.3, borderaxespad=0.25)
    polish_axes(ax_b, grid_axis="y")

    save_figure(fig, "lesson18-kl-asymmetry.pdf", OUTDIR)
    plt.close(fig)


def main() -> None:
    verify()
    conceptual()
    procedure()
    binary_entropy_figure()
    kl_asymmetry()


if __name__ == "__main__":
    main()
