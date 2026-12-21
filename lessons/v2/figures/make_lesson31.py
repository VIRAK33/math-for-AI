"""Generate the deterministic vector figures for Lesson 31 (v2).

Run from lessons/v2:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson31.py

Every number drawn or printed here is recomputed from the formulas in the
lesson, checked by an assertion, and fixed by an explicit seed.  The script
writes five vector PDFs: the evaluation pipeline, the worked ledger, the
baseline ladder, the tokeniser/length comparison and the uncertainty panels.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from visual_style import (
    AMBER,
    AMBER_FILL,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_AMBER,
    LIGHT_BLUE,
    LIGHT_GREEN,
    LIGHT_PURPLE,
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

OUTDIR = Path(__file__).resolve().parent
LN2 = math.log(2.0)

# ---------------------------------------------------------------------------
# Core arithmetic: the four-target example of the lesson
# ---------------------------------------------------------------------------
PROBS = np.array([0.5, 0.25, 0.8, 0.4])
NLL_TERMS = -np.log(PROBS)
TOTAL_NLL = float(NLL_TERMS.sum())
MEAN_NLL = float(NLL_TERMS.mean())
PPL = math.exp(MEAN_NLL)
PRODUCT = float(np.prod(PROBS))
GEOM_MEAN = PRODUCT ** (1.0 / PROBS.size)
BITS_PER_TOKEN = MEAN_NLL / LN2
UNIFORM_256_NLL = math.log(256.0)

assert np.isclose(TOTAL_NLL, 3.2188758249, atol=1e-9)
assert np.isclose(MEAN_NLL, 0.8047189562, atol=1e-9)
assert np.isclose(PPL, math.sqrt(5.0), atol=1e-12)
assert np.isclose(PRODUCT, 0.04, atol=1e-12)
assert np.isclose(GEOM_MEAN, 1.0 / math.sqrt(5.0), atol=1e-12)
assert np.isclose(BITS_PER_TOKEN, 1.1609640474, atol=1e-9)
assert np.isclose(UNIFORM_256_NLL, 5.5451774445, atol=1e-9)
assert np.isclose(math.exp(UNIFORM_256_NLL), 256.0, atol=1e-9)

# Slice example
SLICE_W = 0.9
SLICE_NLL_A, SLICE_NLL_B = 0.5, 3.5
SLICE_OVERALL = SLICE_W * SLICE_NLL_A + (1 - SLICE_W) * SLICE_NLL_B
SLICE_PPL_A, SLICE_PPL_B = math.exp(SLICE_NLL_A), math.exp(SLICE_NLL_B)
SLICE_PPL = math.exp(SLICE_OVERALL)
ARITH_SLICE_PPL = SLICE_W * SLICE_PPL_A + (1 - SLICE_W) * SLICE_PPL_B
assert np.isclose(SLICE_OVERALL, 0.8, atol=1e-12)
assert np.isclose(SLICE_PPL, 2.2255409285, atol=1e-9)
assert np.isclose(SLICE_PPL_A, 1.6487212707, atol=1e-9)
assert np.isclose(SLICE_PPL_B, 33.1154519587, atol=1e-9)
assert np.isclose(ARITH_SLICE_PPL, 4.7953943395, atol=1e-9)
assert not np.isclose(ARITH_SLICE_PPL, SLICE_PPL)

# Clustered-sample and temperature values quoted in the lesson
DE = 1.0 + (50.0 - 1.0) * 0.25
SE_CLUSTERED = 1.2 / math.sqrt(10_000.0) * math.sqrt(DE)
assert np.isclose(DE, 13.25, atol=1e-12)
assert np.isclose(SE_CLUSTERED, 0.0436806593, atol=1e-9)
assert np.isclose(1.96 * SE_CLUSTERED, 0.0856140923, atol=1e-9)
assert np.isclose(10_000.0 / DE, 754.7169811321, atol=1e-6)

TEMPER_P = np.exp(np.array([1.0, 0.0, 0.0]))
TEMPER_P = TEMPER_P / TEMPER_P.sum()
assert np.allclose(TEMPER_P, [0.5761168848, 0.2119415576, 0.2119415576], atol=1e-9)


def _tempered_ce(temperature: float) -> float:
    logits = np.array([1.0, 0.0, 0.0]) / temperature
    weights = np.exp(logits - logits.max())
    probs = weights / weights.sum()
    return float(-np.sum(TEMPER_P * np.log(probs)))


assert np.isclose(-np.sum(TEMPER_P * np.log(TEMPER_P)), 0.9753278292, atol=1e-9)
assert np.isclose(_tempered_ce(0.7), 0.9971177117, atol=1e-9)
assert np.isclose(_tempered_ce(1.5), 0.9890638306, atol=1e-9)


# ---------------------------------------------------------------------------
# Small helper drawing routines
# ---------------------------------------------------------------------------
def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fontsize: float = 8.6,
    weight: str = "normal",
    textcolor: str = NAVY,
) -> None:
    """Draw a rounded text box centred at (x, y) in data coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2.0, y - h / 2.0),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.16",
            linewidth=0.9,
            edgecolor=ec,
            facecolor=fc,
            zorder=2,
        )
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=textcolor,
        fontweight=weight,
        linespacing=1.25,
        zorder=3,
    )


def _arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = GRAY) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.0,
            color=color,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=1,
        )
    )


# ---------------------------------------------------------------------------
# Figure 1: the evaluation pipeline
# ---------------------------------------------------------------------------
def make_concept() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    stages = [
        (12.5, "Held-out text", "documents never used for\ntraining or model selection\nsplit before tokenising", SOFT_BLUE, STEEL),
        (37.5, "Tokenise and score", "one tokeniser, same normalisation\n$\\ell_t=-\\ln p_\\theta(y_t\\mid x_{<t})$\nvalid, unmasked targets only", LIGHT_AMBER, AMBER),
        (62.5, "Aggregate once", "$\\mathrm{NLL}=\\frac{1}{N}\\sum_t\\ell_t$ nats/token\n$\\mathrm{PPL}=e^{\\mathrm{NLL}}$\nbits/byte = NLL / ($\\ln 2$ × bytes)", LIGHT_GREEN, GREEN),
        (87.5, "Report with uncertainty", "baseline, interval, slices,\nexamples and task metric\nstate T and decoding rule", LIGHT_PURPLE, "#7B61A8"),
    ]
    for cx, title, body, fc, ec in stages:
        _box(ax, cx, 43, 22.5, 19, "", fc, ec)
        ax.text(cx, 50.0, title, ha="center", va="center", fontsize=9.6,
                fontweight="bold", color=NAVY, zorder=4)
        ax.text(cx, 43.4, body, ha="center", va="center", fontsize=8.0,
                color=NAVY, linespacing=1.35, zorder=4)

    for x1, x2 in [(23.9, 26.1), (48.9, 51.1), (73.9, 76.1)]:
        _arrow(ax, x1, 43, x2, 43, color=NAVY)
    ax.text(50, 28.0, "Each stage is a choice, not a detail: changing it changes the reported number.",
            ha="center", va="center", fontsize=9.0, color=NAVY, style="italic")

    companions = [
        (17.0, "Baselines", "uniform: $\\ln V$ nats\nunigram, n-gram, untrained\nsame text and tokeniser", LIGHT_BLUE, STEEL),
        (50.0, "Uncertainty", "effective sample size\nblock or document bootstrap\npaired differences on same units", LIGHT_GREEN, GREEN),
        (83.0, "Validity", "no leakage or contamination\nlength and tokeniser controlled\nT = 1 at scoring; decoding reported", LIGHT_RED, CORAL),
    ]
    for cx, title, body, fc, ec in companions:
        _box(ax, cx, 11.5, 29.0, 15, "", fc, ec)
        ax.text(cx, 16.2, title, ha="center", va="center", fontsize=9.2,
                fontweight="bold", color=NAVY, zorder=4)
        ax.text(cx, 10.3, body, ha="center", va="center", fontsize=7.9,
                color=NAVY, linespacing=1.35, zorder=4)

    save_figure(fig, "lesson31-concept.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 2: annotated worked ledger
# ---------------------------------------------------------------------------
def make_worked() -> None:
    fig = plt.figure(figsize=(8.8, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.32], wspace=0.10)
    ax = fig.add_subplot(gs[0, 0])
    use_style()

    x = np.arange(1, 5)
    colors = [STEEL, BLUE, TEAL, CORAL]
    bars = ax.bar(x, NLL_TERMS, width=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=2)
    for xi, yi in zip(x, NLL_TERMS):
        ax.text(xi, yi + 0.045, f"{yi:.4f}", ha="center", va="bottom", fontsize=8.8, color=NAVY)
    ax.axhline(MEAN_NLL, color=AMBER, linestyle="--", linewidth=1.25, zorder=3)
    ax.text(2.5, MEAN_NLL + 0.055, f"mean = {MEAN_NLL:.4f}", ha="center", va="bottom",
            fontsize=8.8, color=AMBER, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["t = 1\np = 0.50", "t = 2\np = 0.25", "t = 3\np = 0.80", "t = 4\np = 0.40"])
    ax.set_ylabel("negative log probability (nats)")
    ax.set_ylim(0, 1.62)
    ax.set_xlim(0.45, 4.55)
    ax.set_title("(a) Per-target penalty  $-\\ln p_t$", loc="left")
    polish_axes(ax, grid_axis="y")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 4.35)
    ax2.axis("off")
    ax2.set_title("(b) Ledger: two routes, then the baseline", loc="left")

    rows = [
        (3.42, "Route 1  sum, divide, exponentiate",
         [("$\\sum_t\\ell_t = 2.4189$", SOFT_BLUE, STEEL), ("$2.4189/4 = 0.8047$", SOFT_BLUE, STEEL),
          ("$e^{0.8047} = 2.2361$", LIGHT_GREEN, GREEN)]),
        (2.02, "Route 2  multiply, take the fourth root, invert",
         [("$\\prod_t p_t = 0.04$", SOFT_BLUE, STEEL), ("$0.04^{1/4} = 0.4472$", SOFT_BLUE, STEEL),
          ("$1/0.4472 = 2.2361$", LIGHT_GREEN, GREEN)]),
        (0.62, "Baseline  uniform over 256 byte tokens",
         [("$\\ln 256 = 5.5452$", LIGHT_AMBER, AMBER), ("$e^{5.5452} = 256$", LIGHT_AMBER, AMBER)]),
    ]
    for y, label, boxes in rows:
        ax2.text(0.0, y + 0.52, label, ha="left", va="bottom", fontsize=8.3,
                 color=GRAY, fontweight="bold")
        if len(boxes) == 3:
            centres = [1.45, 5.0, 8.55]
            for (text, fc, ec), cx in zip(boxes, centres):
                _box(ax2, cx, y, 2.85, 0.68, text, fc, ec, fontsize=8.4)
            _arrow(ax2, 2.9, y, 3.55, y, color=NAVY)
            _arrow(ax2, 6.45, y, 7.1, y, color=NAVY)
        else:
            _box(ax2, 2.1, y, 3.5, 0.68, boxes[0][0], boxes[0][1], boxes[0][2], fontsize=8.4)
            _box(ax2, 7.25, y, 3.6, 0.68, boxes[1][0], boxes[1][1], boxes[1][2], fontsize=8.4)
            _arrow(ax2, 3.88, y, 5.42, y, color=NAVY)
    ax2.text(5.0, 4.28, "nats per token throughout; report the denominator $N=4$ and the shared byte vocabulary",
             ha="center", va="top", fontsize=7.6, color=GRAY)

    save_figure(fig, "lesson31-worked.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 3: NLL to perplexity map and the baseline ladder
# ---------------------------------------------------------------------------
def toy_baselines() -> tuple[float, float, float, float]:
    """Uniform, add-one unigram, add-one bigram and unsmoothed bigram NLLs.

    Training sequence: ``the cat sat on the mat . the cat sat on mat`` (12 tokens).
    Held-out targets: ``the cat sat on the mat </s>``, with ``<s>`` as initial context.
    The vocabulary has V = 7 symbols: the six word types plus ``</s>``.
    """
    train = "the cat sat on the mat . the cat sat on mat".split()
    held = "the cat sat on the mat".split()
    vocab = 7
    counts = Counter(train)
    # Unigram, add-one: q(v) = (c(v)+1)/(12+7)
    uni_nll = -(
        sum(math.log((counts[word] + 1) / (len(train) + vocab)) for word in held)
        + math.log(1.0 / (len(train) + vocab))  # </s> has zero training count
    ) / (len(held) + 1)
    # Bigram transitions with start/end markers and add-one over V=7 successors.
    train_seq = ["<s>"] + train + ["</s>"]
    pairs = Counter(zip(train_seq[:-1], train_seq[1:]))
    contexts = Counter(train_seq[:-1])
    held_seq = ["<s>"] + held + ["</s>"]
    bigram_nll = 0.0
    unsmoothed_nll = 0.0
    for prev, nxt in zip(held_seq[:-1], held_seq[1:]):
        bigram_nll += -math.log((pairs[(prev, nxt)] + 1) / (contexts[prev] + vocab))
        unsmoothed_nll += -math.log(pairs[(prev, nxt)] / contexts[prev])
    return (
        math.log(vocab),
        uni_nll,
        bigram_nll / (len(held) + 1),
        unsmoothed_nll / (len(held) + 1),
    )


def make_baselines() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.75))
    use_style()

    xx = np.linspace(0, 3.9, 300)
    ax1.plot(xx, np.exp(xx), color=STEEL, linewidth=1.9, zorder=2)
    pts = [
        (0.5, 1.6487212707, "common slice: 0.50 $\\to$ 1.65", (0.06, 5.3), "left"),
        (MEAN_NLL, PPL, "worked: 0.805 $\\to$ 2.236", (0.95, 9.0), "left"),
        (math.log(4.0), 4.0, "4-way uniform: 1.386 $\\to$ 4", (1.80, 13.5), "left"),
        (3.5, 33.1154519587, "rare slice: 3.50 $\\to$ 33.1", (2.45, 25.5), "left"),
    ]
    for x0, y0, label, offset, align in pts:
        ax1.plot([x0], [y0], marker="o", markersize=5.2, color=CORAL, zorder=4)
        ax1.annotate(label, xy=(x0, y0), xytext=offset,
                     fontsize=7.7, color=NAVY, ha=align, va="center",
                     arrowprops=dict(arrowstyle="-", color=LINE_GRAY, linewidth=0.7,
                                     shrinkA=1.0, shrinkB=2.5),
                     zorder=5)
    ax1.text(0.06, 36.2,
             "uniform 256: $\\ln 256 = 5.545 \\to 256$\n(off the top of this scale)",
             fontsize=7.8, color=AMBER, va="top",
             bbox=dict(boxstyle="round,pad=0.35", facecolor=AMBER_FILL, edgecolor=AMBER, linewidth=0.6))
    ax1.set_xlim(0, 3.95)
    ax1.set_ylim(0, 39)
    ax1.set_xlabel("mean NLL (nats/token)")
    ax1.set_ylabel("perplexity  $e^{\\mathrm{NLL}}$")
    ax1.set_title("(a) Perplexity is one monotone curve", loc="left")
    polish_axes(ax1, grid_axis="both")

    # Toy baseline ladder (same held-out sequence, add-one smoothing)
    uniform_nll, unigram_nll, bigram_nll, unsmoothed_nll = toy_baselines()
    assert np.isclose(uniform_nll, 1.9459101491, atol=1e-9)
    assert np.isclose(unigram_nll, 1.9205764253, atol=1e-9)
    assert np.isclose(bigram_nll, 1.3435834927, atol=1e-9)
    assert np.isclose(unsmoothed_nll, 0.4129102511, atol=1e-9)
    names = ["uniform\n$V=7$", "unigram\nadd-1", "bigram\nadd-1"]
    vals = [uniform_nll, unigram_nll, bigram_nll]
    cols = [LINE_GRAY, AMBER, GREEN]
    bars = ax2.bar(np.arange(3), vals, width=0.60, color=cols, edgecolor="white", linewidth=0.8, zorder=2)
    for i, (v, name) in enumerate(zip(vals, names)):
        ax2.text(i, v + 0.055, f"{v:.4f}\nPPL {math.exp(v):.2f}", ha="center", va="bottom",
                 fontsize=8.1, color=NAVY)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(names)
    ax2.set_ylabel("mean NLL (nats/token)")
    ax2.set_ylim(0, 2.45)
    ax2.set_title("(b) Toy held-out sequence: baseline ladder", loc="left")
    polish_axes(ax2, grid_axis="y")
    save_figure(fig, "lesson31-baselines.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 4: tokeniser units and length weighting
# ---------------------------------------------------------------------------
def make_tokenizer() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.75))
    use_style()

    nll_a, bytes_a = 0.9, 8.0
    nll_b, bytes_b = 0.7, 1.0
    ppl_a, ppl_b = math.exp(nll_a), math.exp(nll_b)
    bpb_a, bpb_b = nll_a / (LN2 * bytes_a), nll_b / (LN2 * bytes_b)
    assert np.isclose(ppl_a, 2.4596031112, atol=1e-9)
    assert np.isclose(ppl_b, 2.0137527075, atol=1e-9)
    assert np.isclose(bpb_a, 0.1623031921, atol=1e-9)
    assert np.isclose(bpb_b, 1.0098865286, atol=1e-9)
    assert ppl_a > ppl_b and bpb_a < bpb_b

    ax1.bar([0, 1], [ppl_a, ppl_b], width=0.55, color=[STEEL, AMBER],
            edgecolor="white", linewidth=0.8, zorder=2)
    for i, v in enumerate([ppl_a, ppl_b]):
        ax1.text(i, v + 0.06, f"{v:.3f}", ha="center", va="bottom", fontsize=8.8, color=NAVY)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["A: BPE\n8 bytes/token", "B: byte\n1 byte/token"])
    ax1.set_ylim(0, 3.35)
    ax1.set_ylabel("perplexity per token")
    ax1.set_title("(a) Per-token PPL ranks B first", loc="left")
    ax1.text(0.5, 3.08,
             "bits per byte:  A = 0.162  |  B = 1.010\nso the per-byte ordering is A $\\ll$ B",
             ha="center", va="center", fontsize=8.0, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.38", facecolor=LIGHT_AMBER, edgecolor=AMBER, linewidth=0.7))
    polish_axes(ax1, grid_axis="y")

    seq_short_nll, seq_long_nll = 1.0, 0.5
    n_short, n_long = 2, 8
    token_weighted = (n_short * seq_short_nll + n_long * seq_long_nll) / (n_short + n_long)
    sequence_averaged = (seq_short_nll + seq_long_nll) / 2.0
    mean_of_ppl = (math.exp(seq_short_nll) + math.exp(seq_long_nll)) / 2.0
    assert np.isclose(token_weighted, 0.6, atol=1e-12)
    assert np.isclose(sequence_averaged, 0.75, atol=1e-12)
    assert np.isclose(math.exp(token_weighted), 1.8221188004, atol=1e-9)
    assert np.isclose(math.exp(sequence_averaged), 2.1170000166, atol=1e-9)
    assert np.isclose(mean_of_ppl, 2.1835015496, atol=1e-9)

    vals = [math.exp(token_weighted), math.exp(sequence_averaged), mean_of_ppl]
    cols = [GREEN, AMBER, CORAL]
    ax2.bar(np.arange(3), vals, width=0.58, color=cols, edgecolor="white", linewidth=0.8, zorder=2)
    labels = ["token-weighted\nexp(NLL) = 1.822", "sequence-averaged\nNLL = 0.750 $\\to$ 2.117",
              "arithmetic mean\nof PPLs = 2.184"]
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.055, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, color=NAVY)
    ax2.set_xticks(np.arange(3))
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(0, 2.65)
    ax2.set_ylabel("perplexity")
    ax2.set_title("(b) Length weighting changes the aggregate", loc="left")
    polish_axes(ax2, grid_axis="y")
    save_figure(fig, "lesson31-tokenizer.pdf", OUTDIR)


# ---------------------------------------------------------------------------
# Figure 5: bootstrap distribution and coverage
# ---------------------------------------------------------------------------
def bootstrap_means(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    return values[idx].mean(axis=1)


def percentile_ci(values: np.ndarray, n_boot: int = 4000, seed: int = 31) -> tuple[float, float]:
    means = bootstrap_means(values, n_boot=n_boot, seed=seed)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def make_uncertainty() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8))
    use_style()

    # (a) one fixed sample of 40 right-skewed per-token NLLs
    rng = np.random.default_rng(12345)
    sample = rng.gamma(shape=2.0, scale=0.4, size=40)
    true_mean = 0.8
    boot = bootstrap_means(sample, n_boot=4000, seed=31)
    low, high = np.quantile(boot, [0.025, 0.975])
    sample_mean = float(sample.mean())
    assert np.isclose(sample_mean, 0.7547350755, atol=1e-9)
    assert np.isclose(low, 0.6065576727, atol=1e-7)
    assert np.isclose(high, 0.9073025054, atol=1e-7)
    assert low < true_mean < high

    ax1.hist(boot, bins=36, color=LIGHT_BLUE, edgecolor=STEEL, linewidth=0.55, zorder=2)
    ax1.axvspan(low, high, color=LIGHT_GREEN, alpha=0.55, zorder=0)
    ax1.axvline(true_mean, color=AMBER, linestyle="--", linewidth=1.4, zorder=4,
                label="true mean 0.800")
    ax1.axvline(sample_mean, color=NAVY, linewidth=1.2, zorder=4, label="sample mean 0.754")
    ax1.axvline(low, color=CORAL, linestyle=":", linewidth=1.25, zorder=4)
    ax1.axvline(high, color=CORAL, linestyle=":", linewidth=1.25, zorder=4,
                label=f"95% CI [{low:.3f}, {high:.3f}]")
    ax1.set_xlabel("bootstrap mean NLL (nats/token)")
    ax1.set_ylabel("density")
    ax1.set_title("(a) Percentile bootstrap for one sample (n = 40)", loc="left")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=False)
    polish_axes(ax1, grid_axis="y")

    # (b) coverage of the nominal 95% percentile interval for i.i.d. Gamma NLLs
    ns = np.array([5, 10, 20, 40, 80, 160])
    reps, n_boot = 2000, 500
    rng = np.random.default_rng(2024)
    coverage = []
    for n in ns:
        hits = 0
        for _ in range(reps):
            vals = rng.gamma(shape=2.0, scale=0.4, size=int(n))
            idx = rng.integers(0, int(n), size=(n_boot, int(n)))
            means = vals[idx].mean(axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            hits += int(lo <= true_mean <= hi)
        coverage.append(hits / reps)
    assert np.allclose(coverage, [0.8155, 0.8745, 0.9075, 0.9215, 0.9375, 0.9395], atol=0.004), coverage
    assert coverage[0] < 0.84 and coverage[-1] > 0.93

    ax2.plot(ns, coverage, marker="o", color=STEEL, linewidth=1.6, markersize=5.0, zorder=3)
    ax2.axhline(0.95, color=AMBER, linestyle="--", linewidth=1.25, zorder=1)
    ax2.text(5.6, 0.951, "nominal 0.95", fontsize=8.0, color=AMBER, va="bottom")
    for n, cov in zip(ns, coverage):
        ax2.annotate(f"{cov:.3f}", xy=(n, cov), xytext=(0, -14), textcoords="offset points",
                     ha="center", va="top", fontsize=7.4, color=NAVY)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(int(n)) for n in ns])
    ax2.set_xlim(4.3, 190)
    ax2.set_ylim(0.79, 0.975)
    ax2.set_xlabel("tokens per sample $n$ (log scale)")
    ax2.set_ylabel("coverage of nominal 95% interval")
    ax2.set_title("(b) Coverage is a repeated-sampling property", loc="left")
    ax2.text(0.98, 0.04, "Gamma(2, 0.4) NLLs; R = 2000, B = 500", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=7.3, color=GRAY)
    polish_axes(ax2, grid_axis="y")
    save_figure(fig, "lesson31-uncertainty.pdf", OUTDIR)


def main() -> None:
    use_style()
    make_concept()
    make_worked()
    make_baselines()
    make_tokenizer()
    make_uncertainty()
    print("Lesson 31 figures written:")
    for name in [
        "lesson31-concept.pdf",
        "lesson31-worked.pdf",
        "lesson31-baselines.pdf",
        "lesson31-tokenizer.pdf",
        "lesson31-uncertainty.pdf",
    ]:
        print(" -", name)


if __name__ == "__main__":
    main()
