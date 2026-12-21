"""Numerical figures for Lesson 28 (v2): The Causal Transformer Block.

Run from lessons/v2 with:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson28.py

Every number is computed from the lesson's own examples; no randomness is used.
The outputs are three vector PDFs:
    lesson28-mask-heatmaps.pdf       T=3 weights: before, with mask, late mask
    lesson28-parameter-budget.pdf    135,808 default breakdown and compact model
    lesson28-causal-invariance.pdf   T=4 edit test and late-mask row sums
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from visual_style import (
    AMBER,
    BLUE,
    BLUE_CMAP,
    CORAL,
    GRAY,
    LINE_GRAY,
    NAVY,
    STEEL,
    TEAL,
    polish_axes,
    save_figure,
    use_style,
)

# ---------------------------------------------------------------------------
# Small attention helpers used by the figures
# ---------------------------------------------------------------------------
def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the numerically stable max subtraction."""
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def causal_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    *,
    late_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-head attention with d_h = Q.shape[1].

    late_mask=False: add the causal -inf mask to the scores, then softmax.
    late_mask=True:  softmax over the full row, then zero future weights.
    """
    T, d_h = Q.shape
    allowed = np.tril(np.ones((T, T), dtype=bool))
    scores = Q @ K.T / np.sqrt(d_h)
    if late_mask:
        weights = softmax_rows(scores)
        weights = np.where(allowed, weights, 0.0)
    else:
        masked_scores = np.where(allowed, scores, -np.inf)
        weights = softmax_rows(masked_scores)
    return weights, weights @ V


def as_fraction(value: float) -> str:
    """Exact labels for the T=3 equal-score example."""
    fractions = {0.0: "0", 1.0: "1", 0.5: "1/2", 1.0 / 3.0: "1/3", 2.0 / 3.0: "2/3"}
    for number, label in fractions.items():
        if abs(value - number) < 1e-12:
            return label
    return f"{value:.2f}"


# ---------------------------------------------------------------------------
# Figure 3: T=3 mask heatmaps
# ---------------------------------------------------------------------------
def make_mask_heatmaps() -> None:
    T = 3
    allowed = np.tril(np.ones((T, T), dtype=bool))
    scores = np.ones((T, T))  # q_t = k_j = 1, d_h = 1
    unmasked = softmax_rows(scores)
    causal, _ = causal_attention(np.ones((T, 1)), np.ones((T, 1)), np.ones((T, 1)))
    late_softmax = softmax_rows(scores)
    late = np.where(allowed, late_softmax, 0.0)

    panels = [
        (unmasked, "(a) Unmasked softmax(S)", "row sums all 1; future included"),
        (causal, "(b) Mask, then softmax", "row sums all 1; future excluded"),
        (late, "(c) Zeroing after softmax", "row sums 1/3, 2/3, 1"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), constrained_layout=True)
    for ax, (data, title, subtitle) in zip(axes, panels):
        ax.imshow(data, cmap=BLUE_CMAP, vmin=0.0, vmax=1.0, origin="upper")
        ax.set_xticks(range(T), [str(j) for j in range(1, T + 1)])
        ax.set_yticks(range(T), [str(t) for t in range(1, T + 1)])
        ax.set_xticks(np.arange(-0.5, T, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, T, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.0)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("key / value position $j$")
        ax.set_ylabel("query position $t$")
        ax.set_title(title, pad=18, fontsize=10.2)
        ax.text(
            0.5,
            1.035,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=CORAL if "(c)" in title else GRAY,
        )
        for i in range(T):
            for j in range(T):
                value = float(data[i, j])
                label = as_fraction(value) if not (value == 0 and "(b)" in title and j > i) else "0"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=12.0 if len(label) == 1 else 11.2,
                    color="white" if value > 0.55 else NAVY,
                    fontweight="bold" if value > 0 else "normal",
                )
    save_figure(fig, "lesson28-mask-heatmaps.pdf")


# ---------------------------------------------------------------------------
# Figure 4: parameter budget
# ---------------------------------------------------------------------------
def make_parameter_budget() -> None:
    fig = plt.figure(figsize=(7.8, 2.65), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0])

    # (a) default model by component
    ax = fig.add_subplot(grid[0, 0])
    categories = [
        "Token embedding",
        "Position embedding",
        "Attention projections\n(2 blocks)",
        "MLP matrices\n(2 blocks)",
        "LayerNorm weights + biases\n(5 layers)",
        "Untied output head",
    ]
    values = np.array([16_384, 4_096, 32_768, 65_536, 640, 16_384])
    colours = [STEEL, "#6B93C4", BLUE, "#8A78B5", AMBER, TEAL]
    ypos = np.arange(len(categories))
    bars = ax.barh(ypos, values, height=0.62, color=colours, edgecolor="white", linewidth=0.8)
    ax.set_yticks(ypos, categories, fontsize=8.3)
    ax.invert_yaxis()
    for bar, value in zip(bars, values):
        ax.text(
            value + 1_100,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}",
            va="center",
            ha="left",
            fontsize=8.3,
            color=NAVY,
            fontweight="bold",
        )
    ax.set_xlim(0, 82_000)
    ax.set_xlabel("trainable parameters", fontsize=8.8)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_title("(a) Default model: 135,808 parameters", fontsize=9.7)
    polish_axes(ax, grid_axis="x")
    ax.set_axisbelow(True)

    # (b) default vs compact configuration on a shared scale
    ax2 = fig.add_subplot(grid[0, 1])
    segments = (
        ("Embeddings", [20_480, 9_216], STEEL),
        ("Attention", [32_768, 4_096], BLUE),
        ("MLP", [65_536, 8_192], "#8A78B5"),
        ("LayerNorm", [640, 192], AMBER),
        ("Head", [16_384, 8_192], TEAL),
    )
    totals = [135_808, 29_888]
    for row, total in enumerate(totals):
        left = 0
        for _, values, colour in segments:
            width = values[row]
            ax2.barh(
                row,
                width,
                left=left,
                height=0.46,
                color=colour,
                edgecolor="white",
                linewidth=0.6,
            )
            left += width
        ax2.text(
            total + 2_200,
            row,
            f"{total:,}",
            va="center",
            ha="left",
            fontsize=8.4,
            color=NAVY,
            fontweight="bold",
        )
    ax2.set_yticks([0, 1], ["default", "compact"], fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 192_000)
    ax2.set_ylim(1.65, -0.62)
    ax2.set_xlabel("parameters (shared scale)", fontsize=8.8)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax2.tick_params(axis="x", labelsize=7.6)
    ax2.set_title("(b) Default vs compact", fontsize=9.7)
    polish_axes(ax2, grid_axis="x")
    ax2.set_axisbelow(True)

    save_figure(fig, "lesson28-parameter-budget.pdf")


# ---------------------------------------------------------------------------
# Figure 5: causal invariance and the late-mask leak (T=4, d_h=2)
# ---------------------------------------------------------------------------
def make_causal_invariance() -> None:
    # Lesson 28 second example: T=4, one head, d_h=2.
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, -1.0]])

    # Editing token 4 changes only its q, k and v rows.
    Q2, K2, V2 = Q.copy(), K.copy(), V.copy()
    Q2[3] = [0.0, 1.0]
    K2[3] = [3.0, 1.0]
    V2[3] = [0.0, 2.0]

    A, O = causal_attention(Q, K, V)
    A2, O2 = causal_attention(Q2, K2, V2)
    W_late, O_late = causal_attention(Q, K, V, late_mask=True)
    W_late2, O_late2 = causal_attention(Q2, K2, V2, late_mask=True)

    delta_correct = np.abs(O2 - O).max(axis=1)
    delta_late = np.abs(O_late2 - O_late).max(axis=1)
    positions = np.arange(1, 5)

    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(7.5, 2.6), gridspec_kw={"width_ratios": [1.28, 1.0]}, constrained_layout=True
    )

    width = 0.37
    bars_ok = ax.bar(
        positions - width / 2,
        delta_correct,
        width,
        color=STEEL,
        edgecolor="white",
        label="correct: mask before softmax",
    )
    bars_late = ax.bar(
        positions + width / 2,
        delta_late,
        width,
        color=CORAL,
        edgecolor="white",
        label="wrong: zero weights after softmax",
    )
    for bar, value in zip(bars_ok, delta_correct):
        if value < 1.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.035,
                "0" if value < 5e-4 else f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=NAVY,
                fontweight="bold",
            )
    for bar, value in zip(bars_late, delta_late):
        if value < 1.0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.035,
                "0" if value < 5e-4 else f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=CORAL,
                fontweight="bold",
            )
    ax.text(
        positions[-1] + 0.0,
        float(np.max(delta_correct)) + 0.035,
        f"{float(np.max(delta_correct)):.3f}",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=NAVY,
        fontweight="bold",
    )
    ax.set_xticks(positions, [str(t) for t in positions])
    ax.tick_params(axis="both", labelsize=8.6)
    ax.set_xlabel("query position $t$", fontsize=9.2)
    ax.set_ylabel("max $|\\Delta$ output$_t|$", fontsize=9.0)
    ax.set_ylim(0, 1.74)
    ax.set_title("(a) A future edit must not move earlier outputs", fontsize=9.6)
    ax.legend(loc="upper left", fontsize=7.4)
    ax.axvspan(0.45, 3.55, color="#F2F6FC", zorder=0)
    ax.text(2.0, 0.98, "positions 1–3: must stay exactly 0", ha="center", fontsize=7.8, color=GRAY)
    polish_axes(ax, grid_axis="y")
    ax.set_axisbelow(True)

    row_sums_ok = A.sum(axis=1)
    row_sums_late = W_late.sum(axis=1)
    row_sums_late2 = W_late2.sum(axis=1)
    ax2.plot(positions, row_sums_ok, "o-", color=STEEL, linewidth=1.6, markersize=5.5, label="correct (before and after edit)")
    ax2.plot(positions, row_sums_late, "s--", color=CORAL, linewidth=1.4, markersize=5.5, label="late mask, before edit")
    ax2.plot(positions, row_sums_late2, "s:", color="#E39A8F", linewidth=1.5, markersize=5.0, label="late mask, after edit")
    ax2.axhline(1.0, color=GRAY, linewidth=0.7, linestyle=":")
    ax2.set_xticks(positions, [str(t) for t in positions])
    ax2.tick_params(axis="both", labelsize=8.6)
    ax2.set_xlabel("query position $t$", fontsize=9.2)
    ax2.set_ylabel("row sum of attention weights", fontsize=9.0)
    ax2.set_ylim(0.0, 1.14)
    ax2.set_title("(b) Late-mask rows are unnormalised", fontsize=9.6)
    ax2.legend(loc="lower right", fontsize=6.8, handlelength=2.0, borderaxespad=0.5)
    ax2.annotate(
        f"{row_sums_late[0]:.3f} $\\to$ {row_sums_late2[0]:.3f}",
        xy=(1.0, row_sums_late[0]),
        xytext=(1.12, 0.31),
        fontsize=7.2,
        color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
    )
    ax2.annotate(
        f"{row_sums_late[1]:.3f} $\\to$ {row_sums_late2[1]:.3f}",
        xy=(2.0, row_sums_late[1]),
        xytext=(1.55, 0.57),
        fontsize=7.2,
        color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
    )
    ax2.annotate(
        f"{row_sums_late[2]:.3f} $\\to$ {row_sums_late2[2]:.3f}",
        xy=(3.0, row_sums_late[2]),
        xytext=(2.35, 0.80),
        fontsize=7.2,
        color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
    )
    ax2.text(4.0, 1.035, "all 1", ha="center", va="bottom", fontsize=7.8, color=STEEL, fontweight="bold")
    polish_axes(ax2, grid_axis="y")
    ax2.set_axisbelow(True)

    save_figure(fig, "lesson28-causal-invariance.pdf")


def main() -> None:
    use_style()
    make_mask_heatmaps()
    make_parameter_budget()
    make_causal_invariance()


if __name__ == "__main__":
    main()
