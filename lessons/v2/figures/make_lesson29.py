"""Numerical figures for Lesson 29 (v2): Training a Language Model.

Run from lessons/v2 with:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson29.py

Every number plotted or quoted from this script is computed from the lesson's
own worked example or from fixed-seed synthetic experiments and asserted below.
The three outputs are deterministic vector PDFs with suppressed timestamps:

    lesson29-ce-gradient.pdf          target NLL, log-softmax stability, logit gradients
    lesson29-toy-step.pdf             worked-example toy trajectory, denominators, clipping
    lesson29-training-diagnostics.pdf clean/leaky validation curves and seed contrast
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

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_AMBER,
    LIGHT_BLUE,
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

# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------
EYE3 = np.eye(3)


def softmax_rows(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax with the stable max shift."""
    z = np.asarray(z, dtype=float)
    shifted = z - z.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def stable_nll(z: np.ndarray, y: int) -> float:
    """-log softmax(z)_y via log-sum-exp without forming exp(z) directly."""
    z = np.asarray(z, dtype=float)
    m = float(z.max())
    lse = m + math.log(float(np.exp(z - m).sum()))
    return lse - float(z[y])


# ---------------------------------------------------------------------------
# 1. Worked example: a three-class bigram table and one AdamW step
# ---------------------------------------------------------------------------
def compute_worked_example() -> dict:
    """Compute every number in Section 3 and assert the quoted values."""
    ln = math.log
    W = np.array(
        [
            [0.5, -0.4, 1.2],
            [ln(0.7) + ln(10.0), 0.0, ln(0.2) + ln(10.0)],
            [0.0, ln(8.0), 0.0],
        ]
    )
    # W[1] = (ln 7, 0, ln 2); W[2] = (0, ln 8, 0); W[0] = (0.5, -0.4, 1.2).
    assert np.allclose(W[1], [ln(7.0), 0.0, ln(2.0)])
    assert np.allclose(W[2], [0.0, ln(8.0), 0.0])

    p2 = softmax_rows(W[2])
    p1 = softmax_rows(W[1])
    p0 = softmax_rows(W[0])
    assert np.allclose(p2, [0.1, 0.8, 0.1], atol=1e-12)
    assert np.allclose(p1, [0.7, 0.1, 0.2], atol=1e-12)
    assert np.allclose(p0, [0.2923701022, 0.1188688130, 0.5887610849], atol=1e-9)

    # Training row: x = (2, 1, pad), y = (1, 0, -100); N = 2.
    ell0 = -ln(0.8)
    ell1 = -ln(0.7)
    ell_sum = ell0 + ell1
    ell_mean = ell_sum / 2.0
    assert abs(ell0 - 0.2231435513142097) < 1e-12
    assert abs(ell1 - 0.3566749439387323) < 1e-12
    assert abs(ell_sum - 0.5798184952529419) < 1e-12
    assert abs(ell_mean - 0.28990924762647097) < 1e-12

    g2 = (p2 - EYE3[1]) / 2.0
    g1 = (p1 - EYE3[0]) / 2.0
    assert np.allclose(g2, [0.05, -0.10, 0.05], atol=1e-12)
    assert np.allclose(g1, [-0.15, 0.05, 0.10], atol=1e-12)
    assert abs(g2.sum()) < 1e-15 and abs(g1.sum()) < 1e-15
    gnorm = float(math.sqrt((g2**2).sum() + (g1**2).sum()))
    assert abs(gnorm - 0.22360679774997894) < 1e-12
    assert gnorm < 1.0

    # AdamW step 1, eta = 0.1, lambda = 0.01, epsilon = 0 (hand ledger).
    eta, lam = 0.1, 0.01
    Wp = W.copy()
    Wp[2] = W[2] - eta * (np.sign(g2) + lam * W[2])
    Wp[1] = W[1] - eta * (np.sign(g1) + lam * W[1])
    Wp[0] = W[0] - eta * lam * W[0]
    assert np.allclose(Wp[2], [-0.1, 2.1773621001, -0.1], atol=1e-9)
    assert np.allclose(Wp[1], [2.0439642389, -0.1, 0.5924540334], atol=1e-9)
    assert np.allclose(Wp[0], [0.4995, -0.3996, 1.1988], atol=1e-12)

    p2p = softmax_rows(Wp[2])
    p1p = softmax_rows(Wp[1])
    assert np.allclose(p2p, [0.0850996873, 0.8298006253, 0.0850996873], atol=1e-9)
    assert np.allclose(p1p, [0.7399702615, 0.0867166372, 0.1733131013], atol=1e-9)
    train_after = np.array([-ln(p2p[1]), -ln(p1p[0])])
    assert np.allclose(train_after, [0.1865698175, 0.3011452807], atol=1e-9)
    assert abs(train_after.mean() - 0.2438575491) < 1e-9

    # Held-out row: x_val = (2, 1, 0), y_val = (0, 2, 2), N_val = 3.
    yv = [0, 2, 2]
    Pv_before = [p2, p1, p0]
    Pv_after = [p2p, p1p, softmax_rows(Wp[0])]
    val_before = np.array([-ln(Pv_before[i][yv[i]]) for i in range(3)])
    val_after = np.array([-ln(Pv_after[i][yv[i]]) for i in range(3)])
    assert np.allclose(
        val_before, [2.3025850930, 1.6094379124, 0.5297348061], atol=1e-9
    )
    assert np.allclose(
        val_after, [2.4639319176, 1.7526554863, 0.5301298011], atol=1e-9
    )
    assert abs(val_before.mean() - 1.4805859372) < 1e-9
    assert abs(val_after.mean() - 1.5822390683) < 1e-9
    assert val_after.mean() > val_before.mean()

    # 21-point trajectory on the same training and held-out rows (eps = 1e-8).
    def loss_rows(Wt, rows, targets):
        vals = []
        for r, y in zip(rows, targets):
            vals.append(-ln(softmax_rows(Wt[r])[y]))
        return float(np.mean(vals))

    Wt = W.copy()
    m = np.zeros_like(Wt)
    v = np.zeros_like(Wt)
    traj = [(0, loss_rows(Wt, [2, 1], [1, 0]), loss_rows(Wt, [2, 1, 0], yv))]
    for t in range(1, 21):
        grad = np.zeros_like(Wt)
        grad[2] = (softmax_rows(Wt[2]) - EYE3[1]) / 2.0
        grad[1] = (softmax_rows(Wt[1]) - EYE3[0]) / 2.0
        gn = float(np.linalg.norm(grad))
        if gn > 1.0:
            grad *= 1.0 / gn
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        mh = m / (1.0 - 0.9**t)
        vh = v / (1.0 - 0.999**t)
        Wt = Wt - 0.1 * (mh / (np.sqrt(vh) + 1e-8) + 0.01 * Wt)
        traj.append(
            (t, loss_rows(Wt, [2, 1], [1, 0]), loss_rows(Wt, [2, 1, 0], yv))
        )
    traj = np.array(traj)
    assert abs(traj[1, 1] - 0.24385755) < 1e-6
    assert abs(traj[1, 2] - 1.58223907) < 1e-6
    assert abs(traj[20, 1] - 0.01662616) < 1e-6
    assert abs(traj[20, 2] - 3.30224205) < 1e-6

    # Denominator and reduction comparison.
    mean_all3 = ell_sum / 3.0
    norm_sum = 2.0 * gnorm
    norm_all3 = gnorm / 3.0 * 2.0
    assert abs(mean_all3 - 0.1932728318) < 1e-9
    assert abs(norm_sum - 0.4472135955) < 1e-9
    assert abs(norm_all3 - 0.1490711985) < 1e-9

    # Global clipping on an extreme single-position batch (p = (0.05, 0.05, 0.90), y = 1).
    g_ext = np.array([0.05, 0.05, 0.90]) - EYE3[1]
    n_ext = float(np.linalg.norm(g_ext))
    assert np.allclose(g_ext, [0.05, -0.95, 0.90], atol=1e-12)
    assert abs(n_ext - 1.3095800853708794) < 1e-12
    g_clip = g_ext * (1.0 / n_ext)
    assert abs(float(np.linalg.norm(g_clip)) - 1.0) < 1e-12
    assert np.allclose(g_clip, [0.03818018, -0.72542337, 0.68724319], atol=1e-8)

    return {
        "W": W,
        "Wp": Wp,
        "p2": p2,
        "p1": p1,
        "p0": p0,
        "ell": np.array([ell0, ell1]),
        "train_before": np.array([ell0, ell1]),
        "train_after": train_after,
        "val_before": val_before,
        "val_after": val_after,
        "traj": traj,
        "g_mean": gnorm,
        "g_sum": norm_sum,
        "g_wrong": norm_all3,
        "g_ext": g_ext,
        "g_clip": g_clip,
        "n_ext": n_ext,
    }


# ---------------------------------------------------------------------------
# 2. Synthetic seeded language-modelling experiment (order-2 Markov corpus)
# ---------------------------------------------------------------------------
VOCAB = 16
BLOCK = 8
NOISE = 0.15
N_TRAIN_STREAM = 3000
CUT = 2000
N_VAL_TOKENS = 500
N_TEST_STREAM = 1000


def bayes_entropy() -> float:
    """Entropy of the noisy transition distribution: 0.15 uniform + 0.85 point."""
    p = np.full(VOCAB, NOISE / VOCAB)
    p[0] += 1.0 - NOISE
    return float(-(p * np.log(p)).sum())


BAYES_NLL = bayes_entropy()
# H = 0.78691598... nats; assert the quoted value.
assert abs(BAYES_NLL - 0.7869159806) < 1e-9


def make_stream(n_tokens: int, seed: int) -> np.ndarray:
    """Order-2 Markov stream over V = 16 with 15% uniform noise."""
    rng = np.random.default_rng(seed)
    ids = np.empty(n_tokens, dtype=int)
    ids[0] = rng.integers(0, VOCAB)
    ids[1] = rng.integers(0, VOCAB)
    for i in range(2, n_tokens):
        nxt = (3 * ids[i - 1] + 5 * ids[i - 2] + 1) % VOCAB
        if rng.random() < NOISE:
            nxt = rng.integers(0, VOCAB)
        ids[i] = nxt
    return ids


def window_pairs(ids: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Context-pair indices and next-token targets for windows of length BLOCK."""
    starts = np.asarray(starts)
    offsets = np.arange(BLOCK)[None, :]
    prev = ids[starts[:, None] + offsets]
    prev2 = ids[starts[:, None] + offsets - 1]
    return (prev2 * VOCAB + prev).ravel(), ids[starts[:, None] + offsets + 1].ravel()


def table_nll(W: np.ndarray, ctx: np.ndarray, tgt: np.ndarray) -> float:
    p = softmax_rows(W[ctx])
    return float(-np.log(p[np.arange(len(tgt)), tgt] + 1e-300).mean())


def run_experiment(
    seed: int,
    train_starts: np.ndarray,
    val_starts: np.ndarray,
    *,
    steps: int = 800,
    batch_size: int = 32,
    lr: float = 0.05,
    weight_decay: float = 0.01,
    record_every: int = 20,
) -> np.ndarray:
    """Train the 4096-parameter context-pair table with AdamW; record NLLs.

    Returns rows (step, train_nll, val_nll, test_nll) including step 0.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.2, size=(VOCAB * VOCAB, VOCAB))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    train_ctx, train_tgt = window_pairs(ids, train_starts)
    val_ctx, val_tgt = window_pairs(ids, val_starts)
    test_ctx, test_tgt = window_pairs(test_ids, test_starts)
    history = [
        (
            0,
            table_nll(W, train_ctx, train_tgt),
            table_nll(W, val_ctx, val_tgt),
            table_nll(W, test_ctx, test_tgt),
        )
    ]
    n_windows = len(train_starts)
    for step in range(1, steps + 1):
        chosen = rng.integers(0, n_windows, size=batch_size)
        ctx, tgt = window_pairs(ids, train_starts[chosen])
        p = softmax_rows(W[ctx])
        n_targets = len(tgt)
        grad = np.zeros_like(W)
        delta = p.copy()
        delta[np.arange(n_targets), tgt] -= 1.0
        delta /= n_targets
        np.add.at(grad, ctx, delta)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        m_hat = m / (1.0 - 0.9**step)
        v_hat = v / (1.0 - 0.999**step)
        W = W - lr * (m_hat / (np.sqrt(v_hat) + 1e-8) + weight_decay * W)
        if step % record_every == 0:
            history.append(
                (
                    step,
                    table_nll(W, train_ctx, train_tgt),
                    table_nll(W, val_ctx, val_tgt),
                    table_nll(W, test_ctx, test_tgt),
                )
            )
    return np.array(history)


# Fixed corpus and splits, shared across model seeds.
ids = make_stream(N_TRAIN_STREAM, 12345)
test_ids = make_stream(N_TEST_STREAM, 999)
clean_train_starts = np.arange(2, CUT - BLOCK)
clean_val_starts = np.arange(CUT - 1, CUT + N_VAL_TOKENS - BLOCK, BLOCK)
test_starts = np.arange(1, N_TEST_STREAM - BLOCK, BLOCK)

all_starts = np.arange(2, N_TRAIN_STREAM - BLOCK)
_perm = np.random.default_rng(7).permutation(all_starts)
_n_leak = int(0.8 * len(_perm))
leak_train_starts = _perm[:_n_leak]
leak_val_starts = _perm[_n_leak:]

assert len(clean_train_starts) == 1990
assert len(clean_val_starts) == 62
assert len(test_starts) == 124
assert len(leak_train_starts) == 2392
assert len(leak_val_starts) == 598


def compute_diagnostics() -> dict:
    """Run the seed and leakage contrasts and assert the quoted values."""
    h_clean = {s: run_experiment(s, clean_train_starts, clean_val_starts) for s in (0, 1, 2)}
    h_clean_rerun = run_experiment(0, clean_train_starts, clean_val_starts)
    max_rerun_diff = float(np.abs(h_clean[0] - h_clean_rerun).max())
    assert max_rerun_diff == 0.0

    h_leak = run_experiment(0, leak_train_starts, leak_val_starts)

    # Quoted checkpoints and endpoints.
    for hist in h_clean.values():
        i = int(hist[:, 2].argmin())
        assert abs(hist[-1, 1] - 0.3848) < 0.001
    best_clean = {}
    for seed, hist in h_clean.items():
        i = int(hist[:, 2].argmin())
        best_clean[seed] = (int(hist[i, 0]), *hist[i, 1:])
    assert best_clean[0][0] == 120
    assert abs(best_clean[0][1] - 0.47194366) < 1e-6
    assert abs(best_clean[0][2] - 0.93420654) < 1e-6
    assert abs(best_clean[0][3] - 0.86939123) < 1e-6
    assert np.allclose(best_clean[1], [100, 0.50042121, 0.93205533, 0.87352763], atol=1e-6)
    assert np.allclose(best_clean[2], [100, 0.50174872, 0.91925488, 0.86510607], atol=1e-6)

    final_clean = {seed: hist[-1] for seed, hist in h_clean.items()}
    assert np.allclose(final_clean[0], [800, 0.38481263, 1.14915686, 1.07055282], atol=1e-6)
    assert np.allclose(final_clean[1], [800, 0.38528981, 1.14087165, 1.07072624], atol=1e-6)
    assert np.allclose(final_clean[2], [800, 0.38519758, 1.14587635, 1.07109389], atol=1e-6)

    i_leak = int(h_leak[:, 2].argmin())
    assert int(h_leak[i_leak, 0]) == 700
    assert np.allclose(h_leak[i_leak], [700, 0.45325599, 0.47190902, 1.02359496], atol=1e-6)
    assert np.allclose(h_leak[-1], [800, 0.45167724, 0.47621717, 1.02833641], atol=1e-6)

    return {
        "clean": h_clean,
        "clean_rerun": h_clean_rerun,
        "leak": h_leak,
        "max_rerun_diff": max_rerun_diff,
        "best_clean": best_clean,
        "final_clean": final_clean,
    }


# ---------------------------------------------------------------------------
# Figure 3: cross-entropy, log-softmax stability and logit gradients
# ---------------------------------------------------------------------------
def make_ce_gradient(worked: dict) -> None:
    fig, (ax, ax_stab, ax_grad) = plt.subplots(
        1,
        3,
        figsize=(7.9, 2.72),
        gridspec_kw={"width_ratios": [1.0, 1.36, 1.12]},
        constrained_layout=True,
    )

    # (a) -ln p against p.
    pgrid = np.linspace(0.012, 1.0, 500)
    ax.plot(pgrid, -np.log(pgrid), color=STEEL, linewidth=1.7)
    marks = [(0.8, "(0.61, 0.58)"), (0.7, "(0.47, 1.16)"), (0.25, "(0.36, 2.05)")]
    for pv, xytext in marks:
        yv = -math.log(pv)
        ax.scatter([pv], [yv], s=22, color=AMBER, zorder=3, edgecolor="white", linewidth=0.6)
        ax.annotate(
            f"$p={pv:g}$\n${yv:.4f}$",
            xy=(pv, yv),
            xytext=eval(xytext),
            fontsize=7.1,
            color=NAVY,
            arrowprops=dict(arrowstyle="-", color=LINE_GRAY, lw=0.6),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9),
        )
    ax.text(0.05, 4.35, r"$p_y\to 0:\ -\ln p_y\to\infty$", fontsize=7.0, color=CORAL)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 4.9)
    ax.set_xlabel("target probability $p_y$", fontsize=8.6, labelpad=2)
    ax.set_ylabel(r"per-position NLL $-\ln p_y$", fontsize=8.6, labelpad=2)
    ax.set_title("(a) Cross-entropy on one target", fontsize=9.4)
    polish_axes(ax, grid_axis="both")
    ax.set_axisbelow(True)

    # (b) Add a constant c to all logits: stable is flat, naive overflows.
    c = np.linspace(-900.0, 900.0, 1801)
    z = np.array([0.0, math.log(8.0), 0.0])[None, :] + c[:, None]
    mz = z.max(axis=1)
    lse = mz + np.log(np.exp(z - mz[:, None]).sum(axis=1))
    stable = lse - z[:, 1]
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        e = np.exp(z)
        naive = -np.log(e[:, 1] / e.sum(axis=1))
    finite = np.isfinite(naive)
    ax_stab.axvspan(-900, -744.44, color=LIGHT_RED, alpha=0.55, lw=0)
    ax_stab.axvspan(709.78, 900, color=LIGHT_RED, alpha=0.55, lw=0)
    ax_stab.plot(c, stable, color=STEEL, linewidth=1.8, label="stable log-softmax")
    ax_stab.plot(
        c[finite],
        naive[finite],
        color=CORAL,
        linewidth=1.25,
        linestyle="--",
        label=r"naive $\exp(z)/\sum\exp(z)$",
    )
    ax_stab.text(827, 0.268, "float64\noverflow", ha="center", fontsize=6.5, color=CORAL)
    ax_stab.text(-827, 0.268, "underflow", ha="center", fontsize=6.5, color=CORAL)
    ax_stab.text(
        0.0,
        0.182,
        "logits $z=(c,\\ c+\\ln 8,\\ c)$; true $p_y=0.8$ for every $c$",
        ha="center",
        fontsize=6.8,
        color=GRAY,
    )
    ax_stab.text(
        0.0,
        0.158,
        "naive float64 fails at $|c|>745$; float32 overflows near $c=88.7$",
        ha="center",
        fontsize=6.4,
        color=GRAY,
    )
    ax_stab.set_xlim(-900, 900)
    ax_stab.set_ylim(0.148, 0.36)
    ax_stab.set_xlabel("constant added to every logit, $c$", fontsize=8.6, labelpad=2)
    ax_stab.set_ylabel("computed NLL for target class 1", fontsize=8.6, labelpad=2)
    ax_stab.set_title("(b) Shift invariance and overflow", fontsize=9.4)
    ax_stab.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.6,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    polish_axes(ax_stab, grid_axis="y")
    ax_stab.set_axisbelow(True)

    # (c) Worked-example per-position gradients before the 1/N mean.
    classes = np.arange(3)
    width = 0.36
    g0 = worked["p2"] - EYE3[1]
    g1 = worked["p1"] - EYE3[0]
    bars0 = ax_grad.bar(
        classes - width / 2,
        g0,
        width,
        color=STEEL,
        edgecolor="white",
        linewidth=0.6,
        label="$t=0$: $p_0-e_1$",
    )
    bars1 = ax_grad.bar(
        classes + width / 2,
        g1,
        width,
        color=AMBER,
        edgecolor="white",
        linewidth=0.6,
        label="$t=1$: $p_1-e_0$",
    )
    ax_grad.axhline(0.0, color=GRAY, linewidth=0.75)
    for bars, colour in ((bars0, STEEL), (bars1, AMBER)):
        for bar in bars:
            value = bar.get_height()
            ax_grad.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.028 if value >= 0 else -0.030),
                f"{value:+.1f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6.9,
                color=colour,
                fontweight="bold",
            )
    ax_grad.set_xticks(classes, ["class 0", "class 1", "class 2"], fontsize=8.0)
    ax_grad.set_ylim(-0.40, 0.34)
    ax_grad.set_ylabel(r"logit gradient $\partial\ell_t/\partial z_t$", fontsize=8.6, labelpad=2)
    ax_grad.set_title("(c) Logit gradients sum to zero", fontsize=9.4)
    ax_grad.legend(loc="upper left", fontsize=6.6, handlelength=1.1, borderaxespad=0.2)
    polish_axes(ax_grad, grid_axis="y")
    ax_grad.set_axisbelow(True)

    save_figure(fig, "lesson29-ce-gradient.pdf")


# ---------------------------------------------------------------------------
# Figure 4: worked-example trajectory, denominators and clipping
# ---------------------------------------------------------------------------
def make_toy_step(worked: dict) -> None:
    fig, (ax_traj, ax_den, ax_clip) = plt.subplots(
        1,
        3,
        figsize=(7.9, 2.72),
        gridspec_kw={"width_ratios": [1.2, 1.0, 1.06]},
        constrained_layout=True,
    )

    traj = worked["traj"]
    steps = traj[:, 0]
    ax_traj.plot(
        steps,
        traj[:, 1],
        color=STEEL,
        linewidth=1.65,
        marker="o",
        markersize=2.7,
        label="training batch",
    )
    ax_traj.plot(
        steps,
        traj[:, 2],
        color=AMBER,
        linewidth=1.65,
        marker="s",
        markersize=2.7,
        label="held-out batch",
    )
    ax_traj.scatter([1], [traj[1, 2]], s=26, color=CORAL, zorder=4, edgecolor="white", linewidth=0.6)
    ax_traj.annotate(
        "after step 1:\ntrain 0.2439\nheld-out 1.5822",
        xy=(1, traj[1, 2]),
        xytext=(3.2, 1.82),
        fontsize=6.7,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=LINE_GRAY, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9),
    )
    ax_traj.annotate(
        "step 20:\ntrain 0.0166\nheld-out 3.3022",
        xy=(20, traj[20, 2]),
        xytext=(10.4, 2.86),
        fontsize=6.7,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=LINE_GRAY, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.9),
    )
    ax_traj.text(3.3, 0.46, "step 0: 0.2899 / 1.4806", fontsize=6.6, color=GRAY)
    ax_traj.set_xlim(-0.4, 20.6)
    ax_traj.set_ylim(0.0, 3.56)
    ax_traj.set_xticks([0, 5, 10, 15, 20])
    ax_traj.set_xlabel("AdamW step on one fixed batch", fontsize=8.6, labelpad=2)
    ax_traj.set_ylabel("NLL (nats)", fontsize=8.6, labelpad=2)
    ax_traj.set_title("(a) Memorising one batch", fontsize=9.4)
    ax_traj.legend(
        loc="upper left",
        fontsize=6.7,
        frameon=False,
        handlelength=1.4,
        borderaxespad=0.2,
    )
    polish_axes(ax_traj, grid_axis="y")
    ax_traj.set_axisbelow(True)

    # (b) Three ways to reduce the two valid losses.
    labels = ["sum over\nvalid", "mean over\n$N=2$ (correct)", "sum $/\\,B T$\n$(=3)$"]
    values = [float(worked["ell"].sum()), float(worked["ell"].mean()), float(worked["ell"].sum() / 3.0)]
    norms = [worked["g_sum"], worked["g_mean"], worked["g_wrong"]]
    colours = [BLUE, STEEL, CORAL]
    bars = ax_den.bar(np.arange(3), values, width=0.58, color=colours, edgecolor="white", linewidth=0.8)
    for bar, value, norm in zip(bars, values, norms):
        ax_den.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.018,
            f"{value:.4f}\n$\\|g\\|_2={norm:.4f}$",
            ha="center",
            va="bottom",
            fontsize=6.7,
            color=NAVY,
        )
    ax_den.set_xticks(np.arange(3), labels, fontsize=7.3)
    ax_den.set_ylim(0.0, 0.86)
    ax_den.set_ylabel("reported loss (nats)", fontsize=8.6, labelpad=2)
    ax_den.set_title("(b) Reduction changes loss and gradient", fontsize=9.4)
    ax_den.text(
        1.0,
        0.845,
        "valid positions: 2 of 3",
        ha="center",
        va="top",
        fontsize=6.7,
        color=GRAY,
    )
    polish_axes(ax_den, grid_axis="y")
    ax_den.set_axisbelow(True)

    # (c) Global norm clipping on an unusual single-position batch.
    g_ext = worked["g_ext"]
    g_clip = worked["g_clip"]
    classes = np.arange(3)
    width = 0.36
    b1 = ax_clip.bar(
        classes - width / 2,
        g_ext,
        width,
        color=CORAL,
        edgecolor="white",
        linewidth=0.6,
        label=f"before clip: $\\|g\\|_2={worked['n_ext']:.4f}$",
    )
    b2 = ax_clip.bar(
        classes + width / 2,
        g_clip,
        width,
        color=TEAL,
        edgecolor="white",
        linewidth=0.6,
        label="after clip: $\\|g\\|_2=1.0000$",
    )
    ax_clip.axhline(0.0, color=GRAY, linewidth=0.75)
    for bars, colour in ((b1, CORAL), (b2, TEAL)):
        for bar in bars:
            value = bar.get_height()
            ax_clip.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.035 if value >= 0 else -0.035),
                f"{value:+.3f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6.4,
                color=colour,
                fontweight="bold",
            )
    ax_clip.set_xticks(classes, ["class 0", "class 1", "class 2"], fontsize=7.8)
    ax_clip.set_ylim(-1.22, 1.24)
    ax_clip.set_ylabel("logit gradient", fontsize=8.6, labelpad=2)
    ax_clip.set_title("(c) Clip global norm at $c=1$", fontsize=9.4)
    ax_clip.legend(
        loc="upper left",
        fontsize=6.0,
        frameon=False,
        handlelength=1.0,
        borderpad=0.2,
        labelspacing=0.2,
        borderaxespad=0.2,
    )
    polish_axes(ax_clip, grid_axis="y")
    ax_clip.set_axisbelow(True)

    save_figure(fig, "lesson29-toy-step.pdf")


# ---------------------------------------------------------------------------
# Figure 5: clean/leaky splits and seed reproducibility
# ---------------------------------------------------------------------------
def make_training_diagnostics(diag: dict) -> None:
    fig, (ax_clean, ax_seed, ax_leak) = plt.subplots(
        1,
        3,
        figsize=(7.95, 2.80),
        gridspec_kw={"width_ratios": [1.14, 1.0, 1.14]},
        constrained_layout=True,
    )
    clean = diag["clean"]
    leak = diag["leak"]

    # (a) Clean split for seed 0: train, validation, diagnostic test curve.
    h0 = clean[0]
    ax_clean.plot(h0[:, 0], h0[:, 1], color=STEEL, linewidth=1.55, label="train")
    ax_clean.plot(h0[:, 0], h0[:, 2], color=AMBER, linewidth=1.7, label="validation")
    ax_clean.plot(
        h0[:, 0],
        h0[:, 3],
        color=TEAL,
        linewidth=1.35,
        linestyle="--",
        label="fresh test (diagnostic)",
    )
    ax_clean.axhline(BAYES_NLL, color=GRAY, linewidth=0.9, linestyle=":")
    ax_clean.text(360, BAYES_NLL - 0.075, "Bayes floor 0.787", fontsize=6.4, color=GRAY)
    ax_clean.scatter([120], [0.9342], s=28, color=CORAL, zorder=5, edgecolor="white", linewidth=0.6)
    ax_clean.annotate(
        "selected step 120\nval 0.934, test 0.869",
        xy=(120, 0.9342),
        xytext=(176, 1.44),
        fontsize=6.5,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=LINE_GRAY, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
    )
    ax_clean.annotate(
        "step 800:\ntrain 0.385\nval 1.149, test 1.071",
        xy=(800, 1.1492),
        xytext=(455, 1.86),
        fontsize=6.5,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=LINE_GRAY, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
    )
    ax_clean.set_xlim(-10, 820)
    ax_clean.set_ylim(0.25, 3.08)
    ax_clean.set_xlabel("AdamW step", fontsize=8.4, labelpad=2)
    ax_clean.set_ylabel("NLL (nats)", fontsize=8.4, labelpad=2)
    ax_clean.set_title("(a) Clean split, seed 0", fontsize=9.2)
    ax_clean.legend(
        loc="upper right",
        fontsize=6.3,
        frameon=False,
        handlelength=1.25,
        borderaxespad=0.15,
        labelspacing=0.18,
    )
    polish_axes(ax_clean, grid_axis="y")
    ax_clean.set_axisbelow(True)

    # (b) Three seeds, validation curves, plus identical seed-0 rerun.
    seed_colours = {0: STEEL, 1: AMBER, 2: TEAL}
    for seed in (0, 1, 2):
        hist = clean[seed]
        ax_seed.plot(
            hist[:, 0],
            hist[:, 2],
            color=seed_colours[seed],
            linewidth=1.5,
            label=f"seed {seed}",
        )
        i = int(hist[:, 2].argmin())
        ax_seed.scatter(
            [hist[i, 0]],
            [hist[i, 2]],
            s=22,
            color=seed_colours[seed],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
    rerun = diag["clean_rerun"]
    ax_seed.plot(
        rerun[:, 0],
        rerun[:, 2],
        color="black",
        linewidth=0.8,
        linestyle=":",
        label="seed 0 rerun",
    )
    ax_seed.text(
        0.98,
        0.04,
        "seed 0 rerun:\nmax $|\\Delta|=0.0$",
        transform=ax_seed.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.18", fc=SOFT_BLUE, ec="none", alpha=0.95),
    )
    ax_seed.set_xlim(-10, 820)
    ax_seed.set_ylim(0.80, 1.70)
    ax_seed.set_xlabel("AdamW step", fontsize=8.4, labelpad=2)
    ax_seed.set_ylabel("validation NLL (nats)", fontsize=8.4, labelpad=2)
    ax_seed.set_title("(b) Seeds and rerun", fontsize=9.2)
    ax_seed.legend(
        loc="upper left",
        fontsize=6.4,
        frameon=False,
        handlelength=1.25,
        borderaxespad=0.2,
        labelspacing=0.18,
    )
    polish_axes(ax_seed, grid_axis="y")
    ax_seed.set_axisbelow(True)

    # (c) Random window split leaks: reported validation tracks train, not fresh test.
    ax_leak.plot(h0[:, 0], h0[:, 2], color=AMBER, linewidth=1.55, label="clean: validation")
    ax_leak.plot(
        leak[:, 0],
        leak[:, 2],
        color=CORAL,
        linewidth=1.65,
        label="leaky: reported validation",
    )
    ax_leak.plot(
        h0[:, 0],
        h0[:, 3],
        color=AMBER,
        linewidth=1.1,
        linestyle="--",
        label="clean: fresh test",
    )
    ax_leak.plot(
        leak[:, 0],
        leak[:, 3],
        color=CORAL,
        linewidth=1.1,
        linestyle="--",
        label="leaky: fresh test",
    )
    ax_leak.annotate(
        "leaky reported val 0.476\nbut fresh test 1.028",
        xy=(800, 0.4762),
        xytext=(300, 0.33),
        fontsize=6.5,
        color=CORAL,
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92),
    )
    ax_leak.annotate(
        "clean val 1.149",
        xy=(800, 1.1492),
        xytext=(490, 1.34),
        fontsize=6.5,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=LINE_GRAY, lw=0.6),
        bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.9),
    )
    ax_leak.set_xlim(-10, 820)
    ax_leak.set_ylim(0.28, 2.25)
    ax_leak.set_xlabel("AdamW step", fontsize=8.4, labelpad=2)
    ax_leak.set_ylabel("NLL (nats)", fontsize=8.4, labelpad=2)
    ax_leak.set_title("(c) Leaky window split", fontsize=9.2)
    ax_leak.legend(
        loc="upper right",
        fontsize=5.9,
        frameon=False,
        handlelength=1.25,
        borderaxespad=0.15,
        labelspacing=0.15,
    )
    polish_axes(ax_leak, grid_axis="y")
    ax_leak.set_axisbelow(True)

    save_figure(fig, "lesson29-training-diagnostics.pdf")


def main() -> None:
    use_style()
    worked = compute_worked_example()
    diag = compute_diagnostics()

    # Stability assertions quoted in the lesson.
    for c in (0.0, 10.0, 100.0, 700.0, 800.0, -800.0):
        zc = np.array([0.0, math.log(8.0), 0.0]) + c
        assert abs(stable_nll(zc, 1) - 0.22314355131420976) < 1e-9
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for c, finite_expected in ((0.0, True), (700.0, True), (800.0, False), (-800.0, False)):
            e = np.exp(np.array([0.0, math.log(8.0), 0.0]) + c)
            value = -math.log(e[1] / e.sum())
            assert math.isfinite(value) is finite_expected
    assert abs(math.log(np.finfo(np.float64).max) - 709.782712893) < 1e-9
    assert abs(math.log(np.finfo(np.float32).max) - 88.722839052) < 1e-9

    make_ce_gradient(worked)
    make_toy_step(worked)
    make_training_diagnostics(diag)

    print("Lesson 29 figures written: lesson29-ce-gradient.pdf, lesson29-toy-step.pdf,")
    print("  lesson29-training-diagnostics.pdf")
    print(
        "Worked example: -ln 0.8 = 0.22314355, -ln 0.7 = 0.35667494, "
        "mean = 0.28990925; ||g|| = 0.22360680; "
        "train 0.289909 -> 0.243858; val 1.480586 -> 1.582239"
    )
    print(
        "Toy trajectory step 20: train 0.016626, held-out 3.302242; "
        "clipping example ||g|| 1.309580 -> 1.000000"
    )
    print(
        "Synthetic corpus: V=16, Bayes NLL=0.786916; "
        "clean seed 0 best val 0.934207 at step 120, final val 1.149157, "
        "fresh test 1.070553; seed 0 rerun max |diff| = 0.0"
    )
    print(
        "Leaky random window split: reported val 0.476217, fresh test 1.028336 "
        "(vs clean val 1.149157, fresh test 1.070553)"
    )


if __name__ == "__main__":
    main()
