"""Generate the numerical figures for Lesson 01 (Tensors and Shapes).

Run from the v2 directory:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson01.py

The script writes two vector PDFs beside itself:

    lesson01-parameters.pdf   parameter budgets of the classifier and the block
    lesson01-scaling.pdf      free axes: activations and scores grow, parameters do not

Every count is computed here from the dimensions stated in the lesson, so the
figures and the text cannot drift apart.  PDF timestamps are suppressed, which
makes the output byte-for-byte reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import visual_style as vs

# --------------------------------------------------------------------------
# Dimensions used in lesson-01-v2.tex (keep these in step with the text)
# --------------------------------------------------------------------------
# Worked example: text classifier
B_CLASS, T_CLASS, D_CLASS, M_CLASS, K_CLASS = 32, 16, 64, 128, 10
V_EMB = 20_000

# Second example: pre-norm transformer block
B_BLOCK, T_BLOCK, D_MODEL, H_HEADS, D_HEAD, D_FF = 8, 128, 512, 4, 64, 2048

# Parameter counts, all from "entries m*k plus m bias entries".
PARAM_CLASS = {
    r"$W_1$ (64$\to$128)": M_CLASS * D_CLASS,
    r"$b_1$": M_CLASS,
    r"$W_2$ (128$\to$10)": K_CLASS * M_CLASS,
    r"$b_2$": K_CLASS,
}
TOTAL_CLASS = sum(PARAM_CLASS.values())  # 9,610

PARAM_BLOCK = {
    r"Q, K, V projections": 3 * H_HEADS * (D_MODEL * D_HEAD + D_HEAD),
    r"$W_O$ (256$\to$512)": (H_HEADS * D_HEAD) * D_MODEL + D_MODEL,
    r"FFN up (512$\to$2048)": D_MODEL * D_FF + D_FF,
    r"FFN down (2048$\to$512)": D_FF * D_MODEL + D_MODEL,
    r"Layer norm $\times 2$": 2 * (2 * D_MODEL),
}
TOTAL_BLOCK = sum(PARAM_BLOCK.values())  # 2,627,328

# Stored activations of the classifier for a batch of size B, T=16 fixed:
# X (B,T,d) after the lookup, A (B,T,m) after ReLU, Z (B,T,K) logits.
ACT_PER_SAMPLE = T_CLASS * (D_CLASS + M_CLASS + K_CLASS)  # 3,232
# Attention scores: h * B * T^2 entries, B and h fixed.
SCORE_COEF = H_HEADS * B_BLOCK  # 32


def save_figure(fig, filename: str) -> Path:
    """Save a vector PDF without timestamps (byte-reproducible across runs)."""
    path = HERE / filename
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)
    return path


def parameter_budget() -> Path:
    """Horizontal bars: where the trainable parameters sit in each model."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.9, 3.62))
    fig.get_layout_engine().set(h_pad=0.25, hspace=0.32)

    # (a) text classifier ---------------------------------------------------
    labels1 = list(PARAM_CLASS)
    vals1 = np.array(list(PARAM_CLASS.values()))
    colors1 = [vs.STEEL, vs.BLUE, vs.TEAL, vs.AMBER]
    y1 = np.arange(len(labels1))[::-1]
    bars1 = ax1.barh(y1, vals1, height=0.62, color=colors1, edgecolor="white")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1)
    ax1.set_xlim(0, vals1.max() * 1.30)
    ax1.set_xticks([0, 2000, 4000, 6000, 8000])
    ax1.set_xticklabels(["0", "2k", "4k", "6k", "8k"])
    ax1.bar_label(
        bars1,
        labels=[f"{int(v):,}" for v in vals1],
        padding=4,
        fontsize=9.0,
        color=vs.NAVY,
    )
    ax1.set_title(
        f"(a)  Text classifier: {TOTAL_CLASS:,} trainable parameters",
        loc="left",
    )
    ax1.set_xlabel("trainable parameters (linear scale)")
    ax1.grid(False)
    ax1.grid(True, axis="x")
    ax1.set_axisbelow(True)
    ax1.text(
        0.99,
        0.06,
        "frozen embedding table: 20,000 $\\times$ 64 = 1,280,000 entries\n(counted as 0 trainable)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=vs.GRAY,
    )

    # (b) transformer block -------------------------------------------------
    labels2 = list(PARAM_BLOCK)
    vals2 = np.array(list(PARAM_BLOCK.values()))
    colors2 = [vs.STEEL, vs.BLUE, vs.TEAL, vs.GREEN, vs.AMBER]
    y2 = np.arange(len(labels2))[::-1]
    bars2 = ax2.barh(y2, vals2, height=0.62, color=colors2, edgecolor="white")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels2)
    ax2.set_xlim(0, vals2.max() * 1.30)
    ax2.set_xticks([0, 250_000, 500_000, 750_000, 1_000_000])
    ax2.set_xticklabels(["0", "250k", "500k", "750k", "1.0M"])
    ax2.bar_label(
        bars2,
        labels=[f"{int(v):,}" for v in vals2],
        padding=4,
        fontsize=9.0,
        color=vs.NAVY,
    )
    ax2.set_title(
        f"(b)  Transformer block: {TOTAL_BLOCK:,} parameters",
        loc="left",
    )
    ax2.set_xlabel("trainable parameters (linear scale)")
    ax2.grid(False)
    ax2.grid(True, axis="x")
    ax2.set_axisbelow(True)
    share_ffn = PARAM_BLOCK[r"FFN up (512$\to$2048)"] + PARAM_BLOCK[r"FFN down (2048$\to$512)"]
    share_att = PARAM_BLOCK[r"Q, K, V projections"] + PARAM_BLOCK[r"$W_O$ (256$\to$512)"]
    share_ln = PARAM_BLOCK[r"Layer norm $\times 2$"]
    ax2.text(
        0.99,
        0.05,
        f"FFN {100 * share_ffn / TOTAL_BLOCK:.1f}%  "
        f"attention {100 * share_att / TOTAL_BLOCK:.1f}%  "
        f"layer norms {100 * share_ln / TOTAL_BLOCK:.2f}%",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=vs.GRAY,
    )

    for ax in (ax1, ax2):
        vs.polish_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", labelsize=8.5)
        for spine in ("left",):
            ax.spines[spine].set_visible(False)

    return save_figure(fig, "lesson01-parameters.pdf")


def free_axes_scaling() -> Path:
    """Line plots: parameters stay fixed while activations grow with B and T."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.68))

    # (a) batch size --------------------------------------------------------
    B_vals = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    acts = ACT_PER_SAMPLE * B_vals
    ax1.plot(
        B_vals,
        acts,
        "-o",
        color=vs.STEEL,
        linewidth=1.7,
        markersize=4.2,
        label="stored activations $X,A,Z$: $3{,}232\\,B$",
        zorder=3,
    )
    ax1.axhline(
        TOTAL_CLASS,
        color=vs.NAVY,
        linewidth=1.7,
        linestyle="--",
        label=f"trainable parameters: {TOTAL_CLASS:,}",
        zorder=2,
    )
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(B_vals)
    ax1.set_xticklabels([str(int(b)) for b in B_vals])
    ax1.set_ylim(1_500, 1.2e6)
    ax1.set_yticks([2_000, 10_000, 100_000, 1_000_000])
    ax1.set_yticklabels(["2k", "10k", "100k", "1M"])
    ax1.set_xlabel("batch size $B$ (log scale; $T=16$ fixed)")
    ax1.set_ylabel("numbers in the forward pass (log scale)")
    ax1.set_title("(a)  Classifier: the batch axis is free", loc="left")
    ax1.annotate(
        "B = 32: 103,424 stored numbers\n= 10.8$\\times$ the 9,610 parameters",
        xy=(32, ACT_PER_SAMPLE * 32),
        xytext=(1.25, 4.2e5),
        fontsize=8.0,
        color=vs.NAVY,
        arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.8),
        ha="left",
        va="center",
    )
    ax1.legend(loc="lower right", fontsize=7.0, handlelength=1.8)

    # (b) sequence length ---------------------------------------------------
    T_vals = np.array([16, 32, 64, 128, 256, 512])
    scores = SCORE_COEF * T_vals**2
    ax2.plot(
        T_vals,
        scores,
        "-o",
        color=vs.TEAL,
        linewidth=1.7,
        markersize=4.2,
        label="attention-score entries $hB T^2 = 32\\,T^2$",
        zorder=3,
    )
    ax2.axhline(
        TOTAL_BLOCK,
        color=vs.NAVY,
        linewidth=1.7,
        linestyle="--",
        label=f"trainable block parameters: {TOTAL_BLOCK:,}",
        zorder=2,
    )
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(T_vals)
    ax2.set_xticklabels([str(int(t)) for t in T_vals])
    ax2.set_ylim(4_000, 3.0e7)
    ax2.set_yticks([10_000, 100_000, 1_000_000, 10_000_000])
    ax2.set_yticklabels(["10k", "100k", "1M", "10M"])
    ax2.set_xlabel("sequence length $T$ (log scale; $B=8$ fixed)")
    ax2.set_ylabel("number of entries (log scale)")
    ax2.set_title("(b)  Attention: the sequence axis is quadratic", loc="left")
    ax2.annotate(
        "T = 128: 524,288 entries\nT = 256: 2,097,152 ($\\times 4$)",
        xy=(256, SCORE_COEF * 256**2),
        xytext=(17, 4.0e5),
        fontsize=8.0,
        color=vs.NAVY,
        arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.8),
        ha="left",
        va="center",
    )
    ax2.legend(loc="lower right", fontsize=7.0, handlelength=1.8)

    for ax in (ax1, ax2):
        vs.polish_axes(ax, grid_axis="both")
        ax.tick_params(labelsize=8.5)
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_minor_locator(mticker.NullLocator())

    return save_figure(fig, "lesson01-scaling.pdf")


def main() -> None:
    vs.use_style()
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 7.6,
            "grid.linewidth": 0.55,
        }
    )
    out1 = parameter_budget()
    out2 = free_axes_scaling()
    print(f"wrote {out1.relative_to(HERE.parent)}")
    print(f"wrote {out2.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
