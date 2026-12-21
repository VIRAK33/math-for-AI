"""Generate the numerical figures for Lesson 03 (Linear Algebra Objects and Shape Rules).

Run from the v2 directory with a writable Matplotlib cache:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson03.py

The script writes three vector PDFs beside itself:

    lesson03-norms.pdf       unit balls, cosine similarity and the sqrt(d) scale
    lesson03-rank.pdf        near-singular collapse and the attention rank cap
    lesson03-parameters.pdf  the 12-layer budget and LoRA's parameter share

Every number plotted is computed here from the dimensions and matrices stated in
the lesson; key values are asserted and printed so that the figures and the text
cannot drift apart.  PDF timestamps are suppressed by ``visual_style.save_figure``,
which makes repeated runs byte-for-byte reproducible on the same installation.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-v2-mpl")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

import visual_style as vs

# ---------------------------------------------------------------------------
# Dimensions used in lesson-03-v2.tex (keep these in step with the text)
# ---------------------------------------------------------------------------
T_HEAD, D_HEAD = 4, 8                  # original attention-head example
D_MODEL, VOCAB, N_LAYERS, D_FF = 512, 50_257, 12, 2048
LORA_RANK = 8

# Explicit score matrix of the worked example.  Row 1 is the v1 softmax row
# (2, 0, -1, 1); the matrix is symmetric and has rank 4.
S_WORKED = np.array(
    [
        [2.0, 0.0, -1.0, 1.0],
        [0.0, 1.0, 0.0, -1.0],
        [-1.0, 0.0, 2.0, 0.0],
        [1.0, -1.0, 0.0, 1.0],
    ]
)

# Attention rank cap: T = 6 tokens but d_h = 2 features, so the 6 x 6 score
# matrix has rank at most 2.  Integer Q and K make the spectrum deterministic.
Q_CAP = np.array(
    [[1, 0], [0, 1], [1, 1], [1, -1], [2, 1], [1, 2]], dtype=float
)
K_CAP = np.array(
    [[1, 0], [1, 1], [0, 1], [2, -1], [-1, 1], [1, -2]], dtype=float
)


def parameter_ledger() -> dict[str, float]:
    """Exact parameter counts and shares for the 12-layer model and LoRA."""
    attn_layer = 4 * (D_MODEL * D_MODEL + D_MODEL)
    up_layer = D_MODEL * D_FF + D_FF
    down_layer = D_FF * D_MODEL + D_MODEL
    mlp_layer = up_layer + down_layer
    layer_total = attn_layer + mlp_layer
    blocks = N_LAYERS * layer_total
    embedding = VOCAB * D_MODEL
    tied_total = embedding + blocks
    untied_total = 2 * embedding + blocks
    full_matrix = D_MODEL * D_MODEL
    lora_params = 2 * D_MODEL * LORA_RANK
    ledger = {
        "attn_layer": attn_layer,
        "up_layer": up_layer,
        "down_layer": down_layer,
        "mlp_layer": mlp_layer,
        "layer_total": layer_total,
        "blocks": blocks,
        "embedding": embedding,
        "tied_total": tied_total,
        "untied_total": untied_total,
        "attn_blocks": N_LAYERS * attn_layer,
        "mlp_blocks": N_LAYERS * mlp_layer,
        "full_matrix": full_matrix,
        "lora_params": lora_params,
    }
    ledger["embed_share_tied"] = embedding / tied_total
    ledger["mlp_share_blocks"] = mlp_layer / layer_total
    ledger["lora_share"] = lora_params / full_matrix
    return ledger


def check_ledgers() -> None:
    """Assert the numbers quoted in the lesson and print them for the log."""
    p = np.exp(S_WORKED[0])
    weights = p / p.sum()
    target = np.array([0.64391426, 0.08714432, 0.03205860, 0.23688282])
    assert np.allclose(weights, target, atol=5e-9)
    assert np.isclose(weights.sum(), 1.0)
    print("softmax row (2,0,-1,1):", np.round(weights, 6), "sum", weights.sum().round(12))

    sv_worked = np.linalg.svd(S_WORKED, compute_uv=False)
    assert np.isclose(np.linalg.det(S_WORKED), -2.0)
    assert np.linalg.matrix_rank(S_WORKED) == 4
    assert np.min(sv_worked) > 0.3
    print("worked S: det", round(float(np.linalg.det(S_WORKED)), 6),
          "singular values", np.round(sv_worked, 4))

    full = np.linalg.matrix_rank(S_WORKED)
    cap = min(T_HEAD, D_HEAD)
    assert full == cap == 4
    print(f"rank bound min(T,d) = min({T_HEAD},{D_HEAD}) = {cap}; achieved: {full}")

    # LoRA and model budget.
    led = parameter_ledger()
    assert led["attn_layer"] == 1_050_624
    assert led["up_layer"] == 1_050_624 and led["down_layer"] == 1_049_088
    assert led["mlp_layer"] == 2_099_712
    assert led["layer_total"] == 3_150_336
    assert led["blocks"] == 37_804_032
    assert led["embedding"] == 25_731_584
    assert led["tied_total"] == 63_535_616
    assert led["untied_total"] == 89_267_200
    assert led["lora_params"] == 8_192 and led["full_matrix"] == 262_144
    assert np.isclose(led["lora_share"], 0.03125)
    print(f"per layer: attn {led['attn_layer']:,}, MLP {led['mlp_layer']:,}, "
          f"total {led['layer_total']:,}; 12 layers {led['blocks']:,}")
    print(f"embedding {led['embedding']:,}; tied total {led['tied_total']:,} "
          f"({100 * led['embed_share_tied']:.2f}% embedding); untied total "
          f"{led['untied_total']:,}")
    print(f"MLP share of block parameters {100 * led['mlp_share_blocks']:.2f}%")
    print(f"LoRA r={LORA_RANK}: {led['lora_params']:,} / {led['full_matrix']:,} "
          f"= {100 * led['lora_share']:.3f}%")

    # Near-singular shear A(eps) = [[1, 1], [1, 1 + eps]].
    a0 = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert np.linalg.matrix_rank(a0) == 1
    eps = 1e-8
    a_eps = np.array([[1.0, 1.0], [1.0, 1.0 + eps]])
    sv = np.linalg.svd(a_eps, compute_uv=False)
    assert np.isclose(sv[1], 0.5 * eps, rtol=1e-6)
    assert np.isclose(np.linalg.det(a_eps), eps, rtol=1e-6)
    a1 = np.array([[1.0, 1.0], [1.0, 2.0]])
    sv1 = np.linalg.svd(a1, compute_uv=False)
    assert np.isclose(sv1[0], (3 + 5**0.5) / 2)
    assert np.isclose(sv1[1], (3 - 5**0.5) / 2)
    print(f"A(0): rank 1; A(1e-8): sigma_min {sv[1]:.3e}, cond {sv[0] / sv[1]:.3e}")
    print(f"A(1): singular values {sv1[0]:.6f}, {sv1[1]:.6f}, product {np.prod(sv1):.6f}")

    # Attention rank cap for T=6, d_h=2.
    sv_cap = np.linalg.svd(Q_CAP @ K_CAP.T / np.sqrt(2.0), compute_uv=False)
    assert np.linalg.matrix_rank(Q_CAP) == 2 and np.linalg.matrix_rank(K_CAP) == 2
    assert sv_cap[2] < 1e-12 * sv_cap[0]
    assert np.linalg.matrix_rank(Q_CAP @ K_CAP.T) == 2
    print("6x6 scores, d_h=2: singular values",
          " ".join(f"{v:.4g}" for v in sv_cap))

    # Norms and cosine.
    assert np.isclose(np.linalg.norm([3.0, 4.0]), 5.0)
    assert np.allclose(np.array([3.0, 4.0]) / 5.0, [0.6, 0.8])
    cosine = 1.0 / np.sqrt(2.0)
    assert np.isclose(cosine, 0.7071067811865475)
    assert np.isclose(np.degrees(np.arccos(cosine)), 45.0)
    print(f"cosine((1,0),(1,1)) = 1/sqrt(2) = {cosine:.6f} at 45 degrees")
    print(f"sqrt(8) = {np.sqrt(8):.6f}; sqrt(64) = {np.sqrt(64):.1f}")


def norms_figure() -> Path:
    """Three panels: unit balls, cosine similarity, and the sqrt(d) score scale."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.9, 2.62))

    # (a) unit balls of the l1, l2 and l_infinity norms ---------------------
    theta = np.linspace(0.0, 2.0 * np.pi, 721)
    for p, color, label in (
        (1.0, vs.CORAL, r"$\ell_1$: $|x|+|y|\leq 1$"),
        (2.0, vs.STEEL, r"$\ell_2$: $\sqrt{x^2+y^2}\leq 1$"),
        (np.inf, vs.TEAL, r"$\ell_\infty$: $\max(|x|,|y|)\leq 1$"),
    ):
        if np.isinf(p):
            x = np.array([-1, 1, 1, -1, -1], dtype=float)
            y = np.array([-1, -1, 1, 1, -1], dtype=float)
        else:
            r = (np.abs(np.cos(theta)) ** p + np.abs(np.sin(theta)) ** p) ** (-1.0 / p)
            x, y = r * np.cos(theta), r * np.sin(theta)
        ax1.plot(x, y, color=color, linewidth=1.6, label=label, zorder=3)
    ax1.scatter([0.6], [0.8], s=16, color=vs.NAVY, zorder=5)
    ax1.annotate(
        r"$(0.6,0.8)$" + "\n" + r"$\|x\|_2=1$",
        xy=(0.6, 0.8),
        xytext=(16, -28),
        textcoords="offset points",
        fontsize=7.4,
        color=vs.NAVY,
        arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.7),
    )
    ax1.set_xlim(-1.42, 1.42)
    ax1.set_ylim(-1.42, 1.42)
    ax1.set_aspect("equal")
    ax1.set_xticks([-1, 0, 1])
    ax1.set_yticks([-1, 0, 1])
    ax1.axhline(0, color=vs.LINE_GRAY, linewidth=0.55, zorder=1)
    ax1.axvline(0, color=vs.LINE_GRAY, linewidth=0.55, zorder=1)
    ax1.set_title("(a)  Unit balls in $\\mathbb{R}^2$", loc="left")
    handles1, labels1 = ax1.get_legend_handles_labels()
    vs.polish_axes(ax1, grid_axis=None)

    # (b) cosine similarity versus angle ------------------------------------
    deg = np.linspace(0.0, 180.0, 361)
    cos = np.cos(np.radians(deg))
    ax2.plot(deg, cos, color=vs.STEEL, linewidth=1.7, zorder=3)
    ax2.axhline(0.0, color=vs.LINE_GRAY, linewidth=0.6, zorder=1)
    for angle, val, txt, dx, dy, ha in (
        (0.0, 1.0, "0°: +1", 10, 6, "left"),
        (45.0, 1.0 / np.sqrt(2.0), "45°: 0.707", 8, 9, "left"),
        (90.0, 0.0, "90°: 0", 8, 9, "left"),
        (180.0, -1.0, "180°: −1", -6, 10, "right"),
    ):
        ax2.scatter([angle], [val], s=15, color=vs.NAVY, zorder=5)
        ax2.annotate(
            txt,
            xy=(angle, val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            color=vs.NAVY,
            ha=ha,
            arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.6),
        )
    ax2.set_xlim(-5, 185)
    ax2.set_ylim(-1.28, 1.30)
    ax2.set_xticks([0, 45, 90, 135, 180])
    ax2.set_yticks([-1, 0, 1])
    ax2.set_xlabel("angle $\\theta$ (degrees)")
    ax2.set_ylabel(r"$\cos\theta$")
    ax2.set_title("(b)  Cosine similarity", loc="left")
    vs.polish_axes(ax2, grid_axis="y")

    # (c) dot-product scale --------------------------------------------------
    d = np.logspace(0, np.log10(512), 200)
    ax3.plot(d, np.sqrt(d), color=vs.STEEL, linewidth=1.7,
             label=r"raw: $\mathrm{std}(q\cdot k)=\sqrt{d_h}$")
    ax3.axhline(1.0, color=vs.TEAL, linewidth=1.6, linestyle="--",
                label=r"scaled by $\sqrt{d_h}$: std $=1$")
    for dh, color, off in ((8, vs.AMBER, (12, -6)), (64, vs.CORAL, (8, -16))):
        ax3.scatter([dh], [np.sqrt(dh)], s=20, color=color, zorder=5)
        ax3.annotate(f"$d_h={dh}$: $\\sqrt{{{dh}}}={np.sqrt(dh):.2f}$",
                     xy=(dh, np.sqrt(dh)), xytext=off, textcoords="offset points",
                     fontsize=7.0, color=vs.NAVY, ha="left" if off[0] > 0 else "right")
    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xlim(0.9, 700)
    ax3.set_ylim(0.8, 40)
    ax3.set_xticks([1, 8, 64, 512])
    ax3.set_xticklabels(["1", "8", "64", "512"])
    ax3.set_yticks([1, 4, 16])
    ax3.set_yticklabels(["1", "4", "16"])
    ax3.set_xlabel("head width $d_h$")
    ax3.set_ylabel("standard deviation")
    ax3.set_title("(c)  Score scaling", loc="left")
    ax3.legend(loc="upper left", fontsize=6.8, handlelength=1.5)
    vs.polish_axes(ax3, grid_axis="both")

    fig.legend(handles1, labels1, loc="outside lower center", ncol=3, fontsize=7.0,
               handlelength=1.2, columnspacing=1.2, frameon=False)
    fig.get_layout_engine().set(w_pad=0.10, h_pad=0.08, wspace=0.13)
    return vs.save_figure(fig, "lesson03-norms.pdf", HERE)


def rank_figure() -> Path:
    """Near-singular collapse of a 2x2 shear, and the attention rank cap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.64))

    # (a) singular values and determinant of A(eps) --------------------------
    eps = np.logspace(-8, 0, 400)
    det = eps
    trace = 4.0 + 2.0 * eps + eps**2
    disc = np.sqrt(np.maximum(trace**2 - 4.0 * eps**2, 0.0))
    sv1 = np.sqrt(0.5 * (trace + disc))
    sv2 = det / sv1  # exact product sigma_1 sigma_2 = |det|, avoids cancellation
    ax1.plot(eps, sv1, color=vs.STEEL, linewidth=1.8, label=r"$\sigma_1(\varepsilon)$")
    ax1.plot(eps, sv2, color=vs.AMBER, linewidth=1.8, label=r"$\sigma_2(\varepsilon)$")
    ax1.plot(eps, det, color=vs.CORAL, linewidth=1.5, linestyle="--",
             label=r"$|\det A|=\varepsilon$")
    ax1.axvline(1e-8, color=vs.GRAY, linewidth=0.8, linestyle=":")
    ax1.annotate(
        r"$\varepsilon=10^{-8}$:" + "\n" + r"$\sigma_2\approx5\times10^{-9}$" + "\n"
        + r"$\kappa\approx4\times10^{8}$",
        xy=(1e-8, 5e-9), xytext=(2e-7, 2.5e-2),
        fontsize=7.2, color=vs.NAVY, va="center",
        arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.7),
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-8, 1)
    ax1.set_ylim(1e-9, 5)
    ax1.set_xticks([1e-8, 1e-6, 1e-4, 1e-2, 1])
    ax1.set_xticklabels([r"$10^{-8}$", r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$", "1"])
    ax1.set_xlabel(r"shear parameter $\varepsilon$ in $A(\varepsilon)$")
    ax1.set_ylabel("magnitude (log scale)")
    ax1.set_title(r"(a)  Rank is a knife edge at $\varepsilon=0$", loc="left")
    ax1.legend(loc="lower right", fontsize=7.0, handlelength=1.6, ncol=1,
               framealpha=0.92, frameon=True, edgecolor="none")
    vs.polish_axes(ax1, grid_axis="both")

    # (b) spectrum of T x T scores with T=6, d_h=2 ---------------------------
    scores = Q_CAP @ K_CAP.T / np.sqrt(2.0)
    sv = np.linalg.svd(scores, compute_uv=False)
    floor = 1e-18
    idx = np.arange(1, len(sv) + 1)
    colors = [vs.STEEL, vs.STEEL] + [vs.CORAL] * 4
    ax2.bar(idx, np.maximum(sv, floor), width=0.62, color=colors, edgecolor="white")
    ax2.set_yscale("log")
    ax2.set_ylim(floor * 0.5, sv[0] * 80)
    ax2.set_xticks(idx)
    ax2.set_xlabel("singular-value index")
    ax2.set_ylabel("singular value (log scale)")
    ax2.set_title(r"(b)  $6\times6$ scores from $d_h=2$: rank $\leq2$", loc="left")
    ax2.text(1.5, 32.0, "two nonzero\nsingular values", ha="center", va="center",
             fontsize=7.2, color=vs.STEEL)
    ax2.annotate("four round-off zeros\n(floating-point machine $\\epsilon$)",
                 xy=(5.0, 1e-15), xytext=(4.25, 2e-9), textcoords="data",
                 ha="center", fontsize=7.2, color=vs.CORAL,
                 arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.7))
    vs.polish_axes(ax2, grid_axis="y")

    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.10, wspace=0.08)
    return vs.save_figure(fig, "lesson03-rank.pdf", HERE)


def parameter_figure() -> Path:
    """The 12-layer parameter budget and the LoRA parameter share."""
    led = parameter_ledger()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.70))

    # (a) tied versus untied 12-layer budget ---------------------------------
    # Segments: embedding/head; attention blocks; MLP blocks.
    emb = led["embedding"] / 1e6
    attn = led["attn_blocks"] / 1e6
    mlp = led["mlp_blocks"] / 1e6
    y = np.array([1.0, 0.0])
    ax1.barh(y, [2 * emb, emb], height=0.56, color=vs.TEAL, edgecolor="white",
             label="embedding / output head")
    ax1.barh(y, [attn, attn], left=[2 * emb, emb], height=0.56, color=vs.STEEL,
             edgecolor="white", label="12 attention blocks")
    ax1.barh(y, [mlp, mlp], left=[2 * emb + attn, emb + attn], height=0.56,
             color=vs.AMBER, edgecolor="white", label="12 MLP blocks")
    # untied bar: embedding segment and head segment
    ax1.text(emb / 2, 1.0, f"{emb:.2f}M", ha="center", va="center", fontsize=7.2, color="white")
    ax1.text(1.5 * emb, 1.0, f"{emb:.2f}M", ha="center", va="center", fontsize=7.2, color="white")
    ax1.text(2 * emb + attn / 2, 1.0, f"{attn:.2f}M", ha="center", va="center", fontsize=7.2,
             color="white")
    ax1.text(2 * emb + attn + mlp / 2, 1.0, f"{mlp:.2f}M", ha="center", va="center",
             fontsize=7.2, color="white")
    ax1.text(emb / 2, 0.0, f"{emb:.2f}M", ha="center", va="center", fontsize=7.2, color="white")
    ax1.text(emb + attn / 2, 0.0, f"{attn:.2f}M", ha="center", va="center", fontsize=7.2,
             color="white")
    ax1.text(emb + attn + mlp / 2, 0.0, f"{mlp:.2f}M", ha="center", va="center", fontsize=7.2,
             color="white")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"untied\n{led['untied_total'] / 1e6:.2f}M",
                         f"tied\n{led['tied_total'] / 1e6:.2f}M"])
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("parameters (millions)")
    ax1.set_title("(a)  12-layer model ($d=512$, $V=50{,}257$)", loc="left")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.47, -0.60), fontsize=6.9,
               ncol=2, handlelength=1.2, columnspacing=0.8, labelspacing=0.25)
    vs.polish_axes(ax1, grid_axis="x")
    ax1.tick_params(axis="y", length=0)

    # (b) LoRA share ---------------------------------------------------------
    r = np.linspace(0, 512, 513)
    share = 100.0 * 2.0 * r / D_MODEL
    ax2.plot(r, share, color=vs.STEEL, linewidth=1.8, zorder=3)
    ax2.axhline(100.0, color=vs.GRAY, linewidth=0.8, linestyle=":")
    ax2.axvline(D_MODEL / 2, color=vs.GRAY, linewidth=0.8, linestyle=":")
    ax2.axvspan(256, 512, color=vs.LIGHT_RED, alpha=0.45, zorder=0)
    ax2.text(408, 36, "more parameters\nthan the full matrix", ha="center", va="center",
             fontsize=7.0, color=vs.CORAL)
    ax2.scatter([LORA_RANK], [100 * led["lora_share"]], s=28, color=vs.AMBER, zorder=5)
    ax2.annotate(
        f"$r=8$: {int(led['lora_params']):,} params\n"
        f"= {100 * led['lora_share']:.3f}% of {int(led['full_matrix']):,}",
        xy=(LORA_RANK, 100 * led["lora_share"]), xytext=(30, 150),
        fontsize=7.2, color=vs.NAVY, va="center",
        arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, linewidth=0.7),
    )
    ax2.set_xlim(0, 512)
    ax2.set_ylim(0, 205)
    ax2.set_xticks([0, 128, 256, 384, 512])
    ax2.set_yticks([0, 50, 100, 150, 200])
    ax2.set_xlabel("rank $r$ of $\\Delta W=UV^\\top$")
    ax2.set_ylabel("% of a full $512\\times512$ matrix")
    ax2.set_title("(b)  LoRA cost grows linearly with rank", loc="left")
    ax2.text(8, 200, "compression region\n$2dr < d^2$", fontsize=7.2, color=vs.GREEN, va="top")
    vs.polish_axes(ax2, grid_axis="both")

    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.10, wspace=0.10)
    return vs.save_figure(fig, "lesson03-parameters.pdf", HERE)


def main() -> None:
    vs.use_style()
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.titlesize": 9.4,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.2,
            "axes.labelsize": 8.6,
            "legend.fontsize": 7.2,
            "grid.linewidth": 0.55,
        }
    )
    check_ledgers()
    for path in (norms_figure(), rank_figure(), parameter_figure()):
        print(f"wrote {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
