"""Deterministic vector figures for Lesson 25 (v2): The Training Loop.

Run from ``lessons/v2``:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson25.py

The script writes three vector PDFs beside itself:

* ``lesson25-scaling.pdf``        parameter count and per-token FLOPs versus width and
                                  sequence length;
* ``lesson25-memory.pdf``         stacked memory ledger: optimizer state, activations,
                                  logits, checkpointing and dtype;
* ``lesson25-second-example.pdf`` throughput versus micro-batch and peak memory versus
                                  sequence length.

Every number quoted in the lesson is computed here, printed to stdout and asserted,
so rerunning the script is an independent check of the arithmetic.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    GREEN,
    LIGHT_AMBER,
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

# ---------------------------------------------------------------------------
# Reference configuration and exact ledger
# ---------------------------------------------------------------------------
D = 768
LAYERS = 12
HEADS = 12
D_HEAD = D // HEADS
VOCAB = 50_000
BATCH = 8
SEQ = 512
MLP_MULT = 4

GB = 1e9
MB = 1e6

# Parameters (bias-free linear maps; tied output head unless stated otherwise).
PER_LAYER_ATTN = 4 * D * D
PER_LAYER_MLP = 2 * D * (MLP_MULT * D)
PER_LAYER = PER_LAYER_ATTN + PER_LAYER_MLP
BLOCK_TOTAL = LAYERS * PER_LAYER
TABLE = VOCAB * D
N_TIED = BLOCK_TOTAL + TABLE
N_UNTIED = BLOCK_TOTAL + 2 * TABLE

# Optional biases and LayerNorm affine parameters (reported as a refinement).
BIAS_PER_BLOCK = (D + D + D + D + MLP_MULT * D + D)
LN_PER_BLOCK = 2 * (2 * D)
BIAS_BLOCKS = LAYERS * BIAS_PER_BLOCK
LN_BLOCKS = LAYERS * LN_PER_BLOCK
LN_FINAL = 2 * D
HEAD_BIAS = VOCAB
N_TIED_FULL = N_TIED + BIAS_BLOCKS + LN_BLOCKS + LN_FINAL + HEAD_BIAS
N_UNTIED_FULL = N_UNTIED + BIAS_BLOCKS + LN_BLOCKS + LN_FINAL + HEAD_BIAS

# Tokens and FLOPs. One multiply-accumulate (MAC) = 2 FLOPs.
TOKENS = BATCH * SEQ
FLOPS_PER_TOKEN_TIED = 6 * N_TIED
FLOPS_PER_TOKEN_UNTIED = 6 * N_UNTIED
FLOPS_PER_TOKEN_LEGACY = 6 * 104_000_000
FLOPS_STEP_TIED = FLOPS_PER_TOKEN_TIED * TOKENS
FLOPS_STEP_UNTIED = FLOPS_PER_TOKEN_UNTIED * TOKENS
FLOPS_STEP_LEGACY = FLOPS_PER_TOKEN_LEGACY * TOKENS
ATTN_PER_TOKEN = 12 * LAYERS * D * SEQ
ATTN_PER_SEQUENCE = 12 * LAYERS * D * SEQ**2
ATTN_PER_STEP = ATTN_PER_TOKEN * TOKENS
FLOPS_STEP_TIED_TOTAL = FLOPS_STEP_TIED + ATTN_PER_STEP
FLOPS_STEP_UNTIED_TOTAL = FLOPS_STEP_UNTIED + ATTN_PER_STEP
ATTN_FRAC_TIED = ATTN_PER_TOKEN / FLOPS_PER_TOKEN_TIED
ATTN_FRAC_UNTIED = ATTN_PER_TOKEN / FLOPS_PER_TOKEN_UNTIED
CROSSOVER_T = N_TIED / (2 * LAYERS * D)
RATE = 1e14  # sustained FLOPs/s used for pure-compute lower bounds

# Training budget at 20 tokens per parameter.
TOKENS_20N_TIED = 20 * N_TIED
STEPS_20N_TIED = TOKENS_20N_TIED / TOKENS
TRAIN_FLOPS_TIED = FLOPS_PER_TOKEN_TIED * TOKENS_20N_TIED
TRAIN_HOURS_TIED = TRAIN_FLOPS_TIED / RATE / 3600

# Memory: 16N bytes of parameter/gradient/optimizer state in both mixed bf16
# and pure fp32 training conventions.
STATE_BYTES_MIXED = 16 * N_TIED  # bf16 W (2) + fp32 master (4) + bf16 grad (2) + fp32 m,v (8)
STATE_BYTES_FP32 = 16 * N_TIED  # fp32 W (4) + fp32 grad (4) + fp32 m,v (8)
ACT_ELEMS_PER_TOKEN_LAYER = 19 * D + HEADS * SEQ  # 27d at T=512, scores/probabilities once
ACT_ELEMS_FLASH = 19 * D
ACT_BYTES = LAYERS * TOKENS * ACT_ELEMS_PER_TOKEN_LAYER * 2
ACT_BYTES_FLASH = LAYERS * TOKENS * ACT_ELEMS_FLASH * 2
LOGITS_ELEMS = BATCH * SEQ * VOCAB
LOGITS_BYTES = LOGITS_ELEMS * 4
HIDDEN_BYTES = TOKENS * D * 2
PEAK_MIXED = STATE_BYTES_MIXED + ACT_BYTES + LOGITS_BYTES + HIDDEN_BYTES
PEAK_FP32 = STATE_BYTES_FP32 + 2 * ACT_BYTES + LOGITS_BYTES + 2 * HIDDEN_BYTES
BOUNDARY_BYTES = LAYERS * TOKENS * D * 2
ONE_LAYER_BYTES = TOKENS * ACT_ELEMS_PER_TOKEN_LAYER * 2
ONE_LAYER_FLASH_BYTES = TOKENS * ACT_ELEMS_FLASH * 2
PEAK_CKPT = STATE_BYTES_MIXED + BOUNDARY_BYTES + ONE_LAYER_BYTES + LOGITS_BYTES + HIDDEN_BYTES
PEAK_CKPT_FUSED = STATE_BYTES_MIXED + BOUNDARY_BYTES + ONE_LAYER_BYTES + HIDDEN_BYTES
PEAK_CKPT_FLASH_FUSED = STATE_BYTES_MIXED + BOUNDARY_BYTES + ONE_LAYER_FLASH_BYTES + HIDDEN_BYTES


def peak_no_ckpt(batch: float, seq: float, *, fp32: bool = False, flash: bool = False) -> float:
    """Peak memory in GB for a given batch and sequence length (tied model)."""
    tokens = batch * seq
    elems = ACT_ELEMS_FLASH if flash else 19 * D + HEADS * seq
    act = LAYERS * tokens * elems * (4 if fp32 else 2)
    state = STATE_BYTES_FP32 if fp32 else STATE_BYTES_MIXED
    logits = tokens * VOCAB * 4
    hidden = tokens * D * (4 if fp32 else 2)
    return (state + act + logits + hidden) / GB


def peak_ckpt(seq: float, *, batch: float = BATCH, flash: bool = False, fused_ce: bool = False) -> float:
    """Peak memory in GB with every layer checkpointed."""
    tokens = batch * seq
    elems = ACT_ELEMS_FLASH if flash else 19 * D + HEADS * seq
    boundary = LAYERS * tokens * D * 2
    one_layer = tokens * elems * 2
    hidden = tokens * D * 2
    logits = 0.0 if fused_ce else tokens * VOCAB * 4
    return (STATE_BYTES_MIXED + boundary + one_layer + hidden + logits) / GB


def step_flops(batch: float, seq: float, *, untied: bool = False) -> float:
    """Linear plus attention FLOPs for one optimisation step."""
    n = N_UNTIED if untied else N_TIED
    return batch * (6 * n * seq + 12 * LAYERS * D * seq**2)


def assert_ledger() -> None:
    """Assert every number quoted in the lesson and print the ledger."""
    assert PER_LAYER_ATTN == 2_359_296
    assert PER_LAYER_MLP == 4_718_592
    assert PER_LAYER == 7_077_888
    assert BLOCK_TOTAL == 84_934_656
    assert TABLE == 38_400_000
    assert N_TIED == 123_334_656
    assert N_UNTIED == 161_734_656
    assert N_TIED_FULL == 123_506_000
    assert N_UNTIED_FULL == 161_906_000
    assert BIAS_BLOCKS == 82_944 and LN_BLOCKS == 36_864 and LN_FINAL == 1_536
    assert TOKENS == 4096
    assert FLOPS_PER_TOKEN_TIED == 740_007_936
    assert FLOPS_PER_TOKEN_UNTIED == 970_407_936
    assert math.isclose(FLOPS_STEP_TIED / 1e12, 3.031072505856, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_UNTIED / 1e12, 3.974790905856, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_LEGACY / 1e12, 2.555904, rel_tol=1e-12)
    assert math.isclose(ATTN_PER_TOKEN / 1e6, 56.623104, rel_tol=1e-12)
    assert math.isclose(ATTN_PER_SEQUENCE / 1e9, 28.991029248, rel_tol=1e-12)
    assert math.isclose(ATTN_PER_STEP / 1e12, 0.231928233984, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_TIED_TOTAL / 1e12, 3.26300073984, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_UNTIED_TOTAL / 1e12, 4.20671913984, rel_tol=1e-12)
    assert math.isclose(ATTN_FRAC_TIED, 0.0765168875161901, rel_tol=1e-9)
    assert math.isclose(ATTN_FRAC_UNTIED, 0.05834979486400243, rel_tol=1e-9)
    assert math.isclose(CROSSOVER_T, 6691.333333333333, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_TIED_TOTAL / RATE * 1e3, 32.6300073984, rel_tol=1e-12)
    assert math.isclose(FLOPS_STEP_UNTIED_TOTAL / RATE * 1e3, 42.0671913984, rel_tol=1e-12)
    assert TOKENS_20N_TIED == 2_466_693_120
    assert math.isclose(STEPS_20N_TIED, 602_220.0, rel_tol=1e-12)
    assert math.isclose(TRAIN_FLOPS_TIED, 1.8253724844766003e18, rel_tol=1e-12)
    assert math.isclose(TRAIN_HOURS_TIED, 5.070479123546112, rel_tol=1e-12)
    assert math.isclose(STATE_BYTES_MIXED / GB, 1.973354496, rel_tol=1e-12)
    assert math.isclose(STATE_BYTES_FP32 / GB, 1.973354496, rel_tol=1e-12)
    assert ACT_ELEMS_PER_TOKEN_LAYER == 27 * D == 20_736
    assert ACT_ELEMS_FLASH == 19 * D == 14_592
    assert math.isclose(ACT_BYTES / GB, 2.038431744, rel_tol=1e-12)
    assert math.isclose(ACT_BYTES_FLASH / GB, 1.434451968, rel_tol=1e-12)
    assert math.isclose(LOGITS_BYTES / GB, 0.8192, rel_tol=1e-12)
    assert math.isclose(HIDDEN_BYTES / GB, 0.006291456, rel_tol=1e-12)
    assert math.isclose(PEAK_MIXED / GB, 4.837277696, rel_tol=1e-12)
    assert math.isclose(PEAK_FP32 / GB, 6.882000896, rel_tol=1e-12)
    assert math.isclose(BOUNDARY_BYTES / MB, 75.497472, rel_tol=1e-12)
    assert math.isclose(ONE_LAYER_BYTES / MB, 169.869312, rel_tol=1e-12)
    assert math.isclose(PEAK_CKPT / GB, 3.044212736, rel_tol=1e-12)
    assert math.isclose(PEAK_CKPT_FUSED / GB, 2.225012736, rel_tol=1e-12)
    assert math.isclose(PEAK_CKPT_FLASH_FUSED / GB, 2.174681088, rel_tol=1e-12)
    assert math.isclose(peak_no_ckpt(64, 512) / 1, 24.884740096, rel_tol=1e-12)
    assert math.isclose(peak_no_ckpt(8, 1024), 8.909160448, rel_tol=1e-12)
    assert math.isclose(peak_no_ckpt(8, 1024, flash=True), 6.493241344, rel_tol=1e-12)
    assert math.isclose(peak_no_ckpt(8, 2048), 20.676804608, rel_tol=1e-12)
    assert math.isclose(peak_no_ckpt(8, 8192), 192.751271936, rel_tol=1e-12)
    assert math.isclose(peak_ckpt(8192), 31.186681856, rel_tol=1e-12)
    assert math.isclose(peak_ckpt(8192, flash=True, fused_ce=True), 5.194579968, rel_tol=1e-12)
    assert math.isclose(peak_ckpt(4096, flash=True, fused_ce=True), 3.583967232, rel_tol=1e-12)
    assert math.isclose(step_flops(8, 512) / 1e12, 3.26300073984, rel_tol=1e-12)
    assert math.isclose(step_flops(8, 1024) / 1e12, 6.989857947648, rel_tol=1e-12)
    assert math.isclose(step_flops(64, 512) / 1e12, 26.10400591872, rel_tol=1e-12)
    assert math.isclose(step_flops(8, 4096) / 1e12, 39.091987021824, rel_tol=1e-12)
    assert math.isclose(step_flops(8, 1024) * 4 / 3 / 1e12, 9.319810596864, rel_tol=1e-12)
    assert math.isclose(PEAK_MIXED / GB + 2 * N_TIED / GB, 5.083947008, rel_tol=1e-12)

    print("Lesson 25 reference ledger (decimal MB/GB, 1 GB = 1e9 bytes)")
    print(f"  per block: attention {PER_LAYER_ATTN:,} + MLP {PER_LAYER_MLP:,} = {PER_LAYER:,}")
    print(f"  blocks:    L * 12 d^2 = {BLOCK_TOTAL:,}  (={BLOCK_TOTAL / 1e6:.4f}M)")
    print(f"  embedding table Vd = {TABLE:,}  ({TABLE / 1e6:.1f}M)")
    print(f"  N_tied = {N_TIED:,}  ({N_TIED / 1e6:.4f}M);  N_untied = {N_UNTIED:,}  ({N_UNTIED / 1e6:.4f}M)")
    print(f"  with all biases and LayerNorm: tied {N_TIED_FULL:,}; untied {N_UNTIED_FULL:,}")
    print(f"  tokens per step B*T = {TOKENS:,}")
    print(f"  FLOPs/token (linear) tied {FLOPS_PER_TOKEN_TIED / 1e9:.4f}G; untied {FLOPS_PER_TOKEN_UNTIED / 1e9:.4f}G")
    print(f"  FLOPs/step linear tied {FLOPS_STEP_TIED / 1e12:.6f}T; untied {FLOPS_STEP_UNTIED / 1e12:.6f}T; legacy {FLOPS_STEP_LEGACY / 1e12:.6f}T")
    print(f"  attention: {ATTN_PER_TOKEN / 1e6:.6f}M FLOPs/token, {ATTN_PER_SEQUENCE / 1e9:.6f}G/sequence, {ATTN_PER_STEP / 1e12:.6f}T/step")
    print(f"  attention fraction of linear: tied {ATTN_FRAC_TIED:.4%}, untied {ATTN_FRAC_UNTIED:.4%}; crossover T* = {CROSSOVER_T:.2f}")
    print(f"  total FLOPs/step incl. attention: tied {FLOPS_STEP_TIED_TOTAL / 1e12:.6f}T; untied {FLOPS_STEP_UNTIED_TOTAL / 1e12:.6f}T")
    print(f"  ideal time at 1e14 FLOPs/s: tied {FLOPS_STEP_TIED_TOTAL / RATE * 1e3:.4f} ms; untied {FLOPS_STEP_UNTIED_TOTAL / RATE * 1e3:.4f} ms")
    print(f"  20 tokens/parameter: {TOKENS_20N_TIED:,} tokens; {STEPS_20N_TIED:,.1f} steps; "
          f"{TRAIN_FLOPS_TIED:.4e} FLOPs; {TRAIN_HOURS_TIED:.4f} h at 1e14 FLOPs/s")
    print(f"  optimizer/parameter state: {STATE_BYTES_MIXED / GB:.6f} GB (16N bytes, mixed and fp32)")
    print(f"  activations central: {ACT_BYTES / GB:.6f} GB; flash {ACT_BYTES_FLASH / GB:.6f} GB; logits {LOGITS_BYTES / GB:.6f} GB")
    print(f"  peak no checkpoint mixed: {PEAK_MIXED / GB:.6f} GB; pure fp32: {PEAK_FP32 / GB:.6f} GB")
    print(f"  checkpointed: {PEAK_CKPT / GB:.6f} GB; fused CE: {PEAK_CKPT_FUSED / GB:.6f} GB; +flash+fused: {PEAK_CKPT_FLASH_FUSED / GB:.6f} GB")
    print(f"  B=64 no checkpoint: {peak_no_ckpt(64, 512):.6f} GB; T=2048: {peak_no_ckpt(8, 2048):.3f} GB; "
          f"T=8192: {peak_no_ckpt(8, 8192):.3f} GB; T=8192 flash checkpoint: {peak_ckpt(8192, flash=True, fused_ce=True):.3f} GB")


# ---------------------------------------------------------------------------
# Figure 3: parameter and FLOP scaling
# ---------------------------------------------------------------------------
def make_scaling() -> None:
    widths = np.linspace(256, 2048, 241)
    blocks = LAYERS * 12 * widths**2 / 1e6
    table = VOCAB * widths / 1e6
    tied = blocks + table
    untied = blocks + 2 * table

    seqs = np.geomspace(128, 16384, 241)
    linear = np.full_like(seqs, 6 * N_TIED / 1e9)
    attn = 12 * LAYERS * D * seqs / 1e9
    total = linear + attn

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.05))
    ax = axes[0]
    ax.plot(widths, untied, color=TEAL, lw=1.9, ls=(0, (4, 1.4)), label="total, untied ($12Ld^2+2Vd$)")
    ax.plot(widths, tied, color=NAVY, lw=2.2, label="total, tied ($12Ld^2+Vd$)")
    ax.plot(widths, blocks, color=STEEL, lw=1.5, ls="--", label="blocks ($12Ld^2$)")
    ax.plot(widths, table, color=AMBER, lw=1.7, label="one table ($Vd$)")
    ax.axvline(D, color=GRAY, lw=0.9, ls=":")
    ax.scatter([D], [N_TIED / 1e6], s=22, color=NAVY, zorder=5)
    ax.annotate(
        f"$d={D}$: tied {N_TIED / 1e6:.1f}M\n(blocks 84.9M + table 38.4M)",
        xy=(D, N_TIED / 1e6),
        xytext=(900, 330),
        fontsize=7.4,
        color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6),
    )
    ax.set_xlabel("model width $d$ (layers $L=12$, vocabulary $V=50{,}000$)")
    ax.set_ylabel("parameters (millions)")
    ax.set_title("(a) Parameter accounting versus width", pad=6)
    ax.set_xlim(256, 2048)
    ax.set_ylim(0, 830)
    ax.legend(loc="upper left", fontsize=7.1, handlelength=1.9, borderaxespad=0.2)
    polish_axes(ax)

    ax = axes[1]
    ax.plot(seqs, linear, color=STEEL, lw=1.7, ls="--", label="linear layers: $6N$ per token (0.740G)")
    ax.plot(seqs, attn, color=CORAL, lw=1.7, label="attention: $12LdT$ per token")
    ax.plot(seqs, total, color=NAVY, lw=2.2, label="total per token")
    ax.axvline(CROSSOVER_T, color=GRAY, lw=0.9, ls=":")
    ax.axvline(SEQ, color=AMBER, lw=0.9, ls=":")
    ax.scatter([SEQ], [FLOPS_PER_TOKEN_TIED / 1e9 + ATTN_PER_TOKEN / 1e9], s=22, color=AMBER, zorder=5)
    ax.annotate(
        f"$T={SEQ}$: attention adds\n{ATTN_PER_TOKEN / 1e6:.1f}M = {ATTN_FRAC_TIED:.1%} of linear",
        xy=(SEQ, (FLOPS_PER_TOKEN_TIED + ATTN_PER_TOKEN) / 1e9),
        xytext=(190, 1.38),
        fontsize=7.4,
        color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6),
    )
    ax.annotate(
        f"crossover $T^*={CROSSOVER_T:,.0f}$\nattention = linear",
        xy=(CROSSOVER_T, 6 * N_TIED / 1e9),
        xytext=(190, 0.16),
        fontsize=7.4,
        color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 512, 2048, 8192, 16384])
    ax.set_xticklabels(["128", "512", "2k", "8k", "16k"])
    ax.set_xlabel("sequence length $T$ (tied model, $d=768$, $L=12$)")
    ax.set_ylabel("FLOPs per token (GFLOPs, $10^9$)")
    ax.set_title("(b) Per-token compute versus sequence length", pad=6)
    ax.set_ylim(0, 2.85)
    ax.legend(loc="upper left", fontsize=7.1, handlelength=1.9, borderaxespad=0.2)
    polish_axes(ax)

    save_figure(fig, "lesson25-scaling.pdf")


# ---------------------------------------------------------------------------
# Figure 4: stacked memory ledger
# ---------------------------------------------------------------------------
def make_memory() -> None:
    # Rows top to bottom; segments sum to the row total.
    configs = [
        ("Inference, bf16 weights", [
            ("weights", 2 * N_TIED / GB, NAVY),
        ]),
        ("Mixed bf16, no checkpoint ($B=8$, $T=512$)", [
            ("weights", 2 * N_TIED / GB, NAVY),
            ("fp32 master", 4 * N_TIED / GB, LIGHT_BLUE),
            ("gradients", 2 * N_TIED / GB, TEAL),
            ("Adam $m,v$ fp32", 8 * N_TIED / GB, AMBER),
            ("activations", ACT_BYTES / GB, CORAL),
            ("logits", LOGITS_BYTES / GB, PURPLE),
            ("other", HIDDEN_BYTES / GB, LINE_GRAY),
        ]),
        ("Mixed bf16 + layer checkpointing", [
            ("weights", 2 * N_TIED / GB, NAVY),
            ("fp32 master", 4 * N_TIED / GB, LIGHT_BLUE),
            ("gradients", 2 * N_TIED / GB, TEAL),
            ("Adam $m,v$ fp32", 8 * N_TIED / GB, AMBER),
            ("activations", (BOUNDARY_BYTES + ONE_LAYER_BYTES) / GB, CORAL),
            ("logits", LOGITS_BYTES / GB, PURPLE),
            ("other", HIDDEN_BYTES / GB, LINE_GRAY),
        ]),
        ("Checkpointing + flash attention, fused CE", [
            ("weights", 2 * N_TIED / GB, NAVY),
            ("fp32 master", 4 * N_TIED / GB, LIGHT_BLUE),
            ("gradients", 2 * N_TIED / GB, TEAL),
            ("Adam $m,v$ fp32", 8 * N_TIED / GB, AMBER),
            ("activations", (BOUNDARY_BYTES + ONE_LAYER_FLASH_BYTES) / GB, CORAL),
            ("logits", 0.0, PURPLE),
            ("other", HIDDEN_BYTES / GB, LINE_GRAY),
        ]),
        ("Pure fp32, no checkpoint", [
            ("weights", 4 * N_TIED / GB, NAVY),
            ("fp32 master", 0.0, LIGHT_BLUE),
            ("gradients", 4 * N_TIED / GB, TEAL),
            ("Adam $m,v$ fp32", 8 * N_TIED / GB, AMBER),
            ("activations", 2 * ACT_BYTES / GB, CORAL),
            ("logits", LOGITS_BYTES / GB, PURPLE),
            ("other", 2 * HIDDEN_BYTES / GB, LINE_GRAY),
        ]),
    ]
    expected = [
        2 * N_TIED / GB,
        PEAK_MIXED / GB,
        PEAK_CKPT / GB,
        PEAK_CKPT_FLASH_FUSED / GB,
        PEAK_FP32 / GB,
    ]
    for (_, segments), want in zip(configs, expected):
        total = sum(value for _, value, _ in segments)
        assert math.isclose(total, want, rel_tol=1e-12), (total, want)

    fig, ax = plt.subplots(figsize=(7.5, 3.35))
    y_pos = np.arange(len(configs))[::-1]
    for y, (name, segments) in zip(y_pos, configs):
        left = 0.0
        for key, value, colour in segments:
            if value <= 0:
                continue
            ax.barh(y, value, left=left, height=0.60, color=colour, edgecolor="white",
                    linewidth=0.55, zorder=3)
            left += value

    # Totals to the right of each bar.
    for y, (name, segments), want in zip(y_pos, configs, expected):
        ax.text(want + 0.10, y, f"{want:.2f} GB", va="center", fontsize=8.0,
                color=NAVY, fontweight="bold")
    # Shared state boundary in training rows: 16N bytes = 1.973 GB.
    ax.axvline(STATE_BYTES_MIXED / GB, color=GRAY, lw=0.9, ls=":", zorder=5)
    ax.text(0.06, 4.72,
            "dotted line: $16N = 1.97$ GB parameter + gradient + Adam state in every training row",
            fontsize=7.1, color=GRAY, va="top")
    ax.annotate(
        f"activations {ACT_BYTES / GB:.2f} GB + logits {LOGITS_BYTES / GB:.2f} GB",
        xy=(STATE_BYTES_MIXED / GB + (ACT_BYTES + LOGITS_BYTES) / (2 * GB), 3.31),
        xytext=(4.95, 4.30),
        fontsize=7.2, color=CORAL, va="center",
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
    )
    ax.annotate(
        "checkpointing cuts activations 27x\n(2.04 GB to 0.245 GB) for +33% FLOPs",
        xy=(2.55, 2.0),
        xytext=(4.75, 1.48),
        fontsize=7.2, color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([name for name, _ in configs], fontsize=8.1)
    ax.set_xlabel("peak memory (GB, $10^9$ bytes; tied model, $B=8$, $T=512$)")
    ax.set_xlim(0, 8.15)
    ax.set_ylim(-0.55, 5.05)
    ax.set_title("Where training memory goes: optimizer state is fixed; activations decide the peak", pad=7)
    polish_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)

    legend_items = [
        Patch(facecolor=NAVY, label="weights"),
        Patch(facecolor=LIGHT_BLUE, label="fp32 master"),
        Patch(facecolor=TEAL, label="gradients"),
        Patch(facecolor=AMBER, label="Adam $m,v$ (fp32)"),
        Patch(facecolor=CORAL, label="activations"),
        Patch(facecolor=PURPLE, label="logits (fp32)"),
        Patch(facecolor=LINE_GRAY, label="final LN / hidden"),
    ]
    ax.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.47, -0.24),
              ncol=4, fontsize=7.2, handlelength=1.2, columnspacing=1.0, handletextpad=0.45)
    save_figure(fig, "lesson25-memory.pdf")


# ---------------------------------------------------------------------------
# Figure 5: second example: batch throughput and sequence memory
# ---------------------------------------------------------------------------
def make_second_example() -> None:
    batches = np.array([1, 2, 4, 8, 16, 32, 64], dtype=float)
    t0 = 0.015  # illustrative fixed overhead per optimizer step (s)
    tokens = batches * SEQ
    flops = batches * (6 * N_TIED * SEQ + 12 * LAYERS * D * SEQ**2)
    t_step = t0 + flops / RATE
    tok_per_s = tokens / t_step / 1e3  # thousands of tokens/s
    ceiling = RATE / (FLOPS_PER_TOKEN_TIED + ATTN_PER_TOKEN) / 1e3
    mfu = flops / (RATE * t_step)
    assert math.isclose(tok_per_s[3], 85.99620751135121, rel_tol=1e-9)
    assert math.isclose(tok_per_s[-1], 118.70740825257529, rel_tol=1e-9)
    assert math.isclose(mfu[3], 0.6850724822582352, rel_tol=1e-9)
    assert math.isclose(mfu[-1], 0.9456600609195364, rel_tol=1e-9)
    assert math.isclose(t_step[3] * 1e3, 47.630007398400006, rel_tol=1e-9)

    seqs = np.array([128, 256, 512, 1024, 2048, 4096, 8192], dtype=float)
    naive = np.array([peak_no_ckpt(BATCH, s) for s in seqs])
    ckpt = np.array([peak_ckpt(s) for s in seqs])
    ckpt_flash = np.array([peak_ckpt(s, flash=True, fused_ce=True) for s in seqs])
    assert math.isclose(naive[2], 4.837277696, rel_tol=1e-12)
    assert math.isclose(ckpt[2], 3.044212736, rel_tol=1e-12)
    assert math.isclose(ckpt_flash[2], 2.174681088, rel_tol=1e-12)
    assert math.isclose(naive[-1], 192.751271936, rel_tol=1e-12)
    assert math.isclose(ckpt[-1], 31.186681856, rel_tol=1e-12)
    assert math.isclose(ckpt_flash[-1], 5.194579968, rel_tol=1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.05))

    ax = axes[0]
    ax.plot(batches, tok_per_s, color=NAVY, lw=2.0, marker="o", ms=4, zorder=4,
            label="achieved throughput $B T / (t_0+C/10^{14})$")
    ax.axhline(ceiling, color=CORAL, lw=1.2, ls="--", label=f"compute ceiling {ceiling:.1f}k tokens/s")
    ax.scatter([BATCH], [tok_per_s[3]], s=36, color=AMBER, zorder=6, edgecolor="white", linewidth=0.8)
    ax.annotate(
        f"$B={BATCH}$: {tok_per_s[3]:.1f}k tokens/s\nstep {t_step[3] * 1e3:.1f} ms, MFU {mfu[3]:.1%}",
        xy=(BATCH, tok_per_s[3]),
        xytext=(1.35, 104),
        fontsize=7.3, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6),
    )
    ax.annotate(
        f"$B=64$: {tok_per_s[-1]:.1f}k tokens/s\nMFU {mfu[-1]:.1%}",
        xy=(64, tok_per_s[-1]),
        xytext=(13.5, 66),
        fontsize=7.3, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(int(b)) for b in batches])
    ax.set_xlabel("micro-batch size $B$ at $T=512$ (tied model)")
    ax.set_ylabel("throughput (thousands of tokens/s)")
    ax.set_title("(a) Batch amortises fixed step overhead", pad=6)
    ax.set_ylim(0, 140)
    ax.legend(loc="lower right", fontsize=7.0, handlelength=1.8, borderaxespad=0.25)
    polish_axes(ax)

    ax = axes[1]
    ax.plot(seqs, naive, color=CORAL, lw=2.0, marker="o", ms=3.6,
            label="no checkpointing")
    ax.plot(seqs, ckpt, color=AMBER, lw=1.8, marker="s", ms=3.2, ls="--",
            label="layer checkpointing")
    ax.plot(seqs, ckpt_flash, color=TEAL, lw=2.0, marker="^", ms=3.6,
            label="checkpointing + flash + fused CE")
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(seqs)
    ax.set_xticklabels(["128", "256", "512", "1k", "2k", "4k", "8k"])
    ax.scatter([SEQ], [naive[2]], s=30, color=CORAL, zorder=6, edgecolor="white", linewidth=0.7)
    ax.annotate(
        f"$T={SEQ}$: {naive[2]:.2f} GB naive\n{ckpt_flash[2]:.2f} GB flash+checkpoint",
        xy=(SEQ, naive[2]),
        xytext=(132, 9.0),
        fontsize=7.2, color=NAVY,
        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.6),
    )
    ax.annotate(
        f"$T=8192$: {naive[-1]:.0f} GB naive\nvs {ckpt_flash[-1]:.2f} GB flash+checkpoint",
        xy=(8192, naive[-1]),
        xytext=(430, 175),
        fontsize=7.2, color=CORAL,
        arrowprops=dict(arrowstyle="-", color=CORAL, lw=0.6),
    )
    ax.set_xlabel("sequence length $T$ (micro-batch $B=8$, mixed bf16)")
    ax.set_ylabel("peak memory (GB, log scale)")
    ax.set_title("(b) Sequence length drives attention memory", pad=6)
    ax.set_ylim(1.25, 9000)
    ax.legend(loc="upper left", fontsize=6.7, handlelength=1.8, borderaxespad=0.3,
              labelspacing=0.35)
    polish_axes(ax)

    save_figure(fig, "lesson25-second-example.pdf")


def main() -> None:
    use_style()
    assert_ledger()
    make_scaling()
    make_memory()
    make_second_example()
    print("Wrote lesson25-scaling.pdf, lesson25-memory.pdf, lesson25-second-example.pdf")


if __name__ == "__main__":
    main()
