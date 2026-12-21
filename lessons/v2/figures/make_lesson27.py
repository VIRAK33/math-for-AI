"""Numerical figures for Lesson 27 (v2): From Text to Tensors.

Run from lessons/v2 with:
    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson27.py

The script is deterministic: it uses no random draws, only the fixed worked
streams stated in the lesson.  Every plotted number is asserted below, and
the three outputs are vector PDFs with suppressed timestamps:

    lesson27-window-alignment.pdf   all valid T=3 windows of 4,1,7,2,9,0
    lesson27-utf8-coverage.pdf      UTF-8 byte ids and 256-id vocabulary
    lesson27-split-leakage.pdf      split before vs after cutting windows
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mathai-v2-mpl")
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from visual_style import (
    AMBER,
    BLUE,
    CORAL,
    GRAY,
    LIGHT_AMBER,
    LIGHT_BLUE,
    LIGHT_PURPLE,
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

# Fixed objects used in the lesson text and figures -------------------------
WORK_IDS = [4, 1, 7, 2, 9, 0]
WORK_T = 3
SAMPLE_TEXT = "cat caf\u00e9 \U0001f600"
EXPECTED_SAMPLE_IDS = [
    99, 97, 116, 32, 99, 97, 102, 195, 169, 32, 240, 159, 152, 128
]
UNIFORM_NATS = math.log(256)


def verify_arithmetic() -> None:
    """Assert the fixed numerical facts quoted throughout the lesson."""
    # Encoding and round-trip checks from S27.
    assert list("cat".encode("utf-8")) == [99, 97, 116]
    assert list("caf\u00e9".encode("utf-8")) == [99, 97, 102, 195, 169]
    assert len("caf\u00e9".encode("utf-8")) == 5
    assert bytes([99, 97, 116]).decode("utf-8") == "cat"

    # Decomposed cafe + combining acute, a visually identical but 6-byte string.
    decomposed = "cafe\u0301"
    assert len(decomposed) == 5
    assert list(decomposed.encode("utf-8")) == [99, 97, 102, 101, 204, 129]

    # Other multibyte edges: two CJK code points (6 bytes), one emoji (4 bytes).
    assert list("\u6771\u4eac".encode("utf-8")) == [230, 157, 177, 228, 186, 172]
    assert list("\U0001f600".encode("utf-8")) == [240, 159, 152, 128]
    assert "".encode("utf-8") == b""

    # Invalid/truncated UTF-8 is rejected by strict decode; replacement is explicit.
    try:
        bytes([195]).decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        raise AssertionError("truncated UTF-8 must fail strict decode")
    assert bytes([195]).decode("utf-8", errors="replace") == "\ufffd"

    # The 256-value vocabulary contains 179 possible valid leading bytes and
    # 64 continuation bytes; 13 byte values never occur in well-formed UTF-8.
    valid_leading = (
        set(range(0x00, 0x80))
        | set(range(0xC2, 0xE0))
        | set(range(0xE0, 0xF0))
        | set(range(0xF0, 0xF5))
    )
    continuation = set(range(0x80, 0xC0))
    assert len(valid_leading) == 179
    assert len(continuation) == 64
    never_valid = set(range(256)) - valid_leading - continuation
    assert never_valid == {0xC0, 0xC1, *range(0xF5, 0x100)}
    assert len(never_valid) == 13

    # Worked batch: stream 4,1,7,2,9,0 with T=3, starts 0 and 2.
    x = np.array([WORK_IDS[0:3], WORK_IDS[2:5]], dtype=int)
    y = np.array([WORK_IDS[1:4], WORK_IDS[3:6]], dtype=int)
    assert x.tolist() == [[4, 1, 7], [7, 2, 9]]
    assert y.tolist() == [[1, 7, 2], [2, 9, 0]]
    assert x.shape == y.shape == (2, 3)
    assert np.array_equal(y[:, :-1], x[:, 1:])
    assert not np.array_equal(x, y)

    # S27 split: 6 tokens at val_fraction=1/3 -> 4 train and 2 validation.
    n_val = max(1, min(len(WORK_IDS) - 1, int(round(len(WORK_IDS) / 3))))
    assert n_val == 2
    assert WORK_IDS[:-n_val] == [4, 1, 7, 2]
    assert WORK_IDS[-n_val:] == [9, 0]
    # The training prefix has exactly T+1=4 tokens (one window, s=0); the
    # validation suffix has only 2 tokens, so no T=3 window can be cut there.
    assert len(WORK_IDS[:-n_val]) == WORK_T + 1
    assert len(WORK_IDS[-n_val:]) < WORK_T + 1

    # Budget: B=8, T=32, 20,000,000 tokens.
    assert 8 * 32 == 256
    assert 20_000_000 // 256 == 78_125
    assert 20_000_000 == 78_125 * 256

    # Uniform byte baseline: ln(256) = 8 ln(2) nats = 8 bits per byte.
    assert abs(UNIFORM_NATS - 8 * math.log(2)) < 1e-15
    assert abs(UNIFORM_NATS - 5.545177444479562) < 1e-12


def make_window_alignment() -> None:
    """Figure: all valid windows and boundary coverage for the worked stream."""
    ids = WORK_IDS
    n = len(ids)
    t_len = WORK_T
    starts = list(range(n - t_len))
    windows = [(s, ids[s : s + t_len], ids[s + 1 : s + t_len + 1]) for s in starts]
    assert starts == [0, 1, 2]
    assert windows == [
        (0, [4, 1, 7], [1, 7, 2]),
        (1, [1, 7, 2], [7, 2, 9]),
        (2, [7, 2, 9], [2, 9, 0]),
    ]
    for _, x_row, y_row in windows:
        assert y_row[:-1] == x_row[1:]

    input_counts = [
        sum(s <= p < s + t_len for s in starts) for p in range(n)
    ]
    target_counts = [
        sum(s + 1 <= p < s + t_len + 1 for s in starts) for p in range(n)
    ]
    assert input_counts == [1, 2, 3, 2, 1, 0]
    assert target_counts == [0, 1, 2, 3, 2, 1]

    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.55, 2.70),
        gridspec_kw={"width_ratios": [1.47, 1.0]},
        constrained_layout=True,
    )

    # (a) window layout: one x row and one y row per valid start s.
    row_labels: list[str] = []
    for i, s in enumerate(starts):
        row_labels.extend([f"$s={s}$: input $x$", f"$s={s}$: target $y$"])
        # x row
        xr = 2 * i
        for j in range(t_len):
            col = s + j
            ax.add_patch(
                Rectangle(
                    (col - 0.44, xr - 0.37),
                    0.88,
                    0.74,
                    facecolor=LIGHT_BLUE,
                    edgecolor=STEEL,
                    linewidth=0.66,
                )
            )
            ax.text(col, xr, str(ids[col]), ha="center", va="center", fontsize=10.5, color=NAVY)
        # y row
        yr = 2 * i + 1
        for j in range(t_len):
            col = s + j + 1
            ax.add_patch(
                Rectangle(
                    (col - 0.44, yr - 0.37),
                    0.88,
                    0.74,
                    facecolor=LIGHT_AMBER,
                    edgecolor=AMBER,
                    linewidth=0.66,
                )
            )
            ax.text(col, yr, str(ids[col]), ha="center", va="center", fontsize=10.5, color=NAVY)
            if j == t_len - 1:
                ax.add_patch(
                    Rectangle(
                        (col - 0.44, yr - 0.37),
                        0.88,
                        0.74,
                        facecolor="none",
                        edgecolor=AMBER,
                        linewidth=0.95,
                    )
                )

    for p in range(n):
        ax.text(
            p,
            -0.52,
            str(ids[p]),
            ha="center",
            va="center",
            fontsize=8.8,
            color=GRAY,
            fontweight="bold",
        )
    ax.text(-0.72, -0.52, "stream", ha="right", va="center", fontsize=7.8, color=GRAY)
    ax.set_xlim(-0.65, n - 0.55)
    ax.set_ylim(len(row_labels) - 0.35, -1.02)
    ax.set_xticks(range(n), [str(p) for p in range(n)], fontsize=8.2)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=7.8)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("stream position $k$", fontsize=8.8, labelpad=2)
    ax.set_title("(a) All valid $T=3$ windows of the 6-token stream", fontsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    # (b) coverage counts across all valid windows.
    xpos = np.arange(n)
    width = 0.36
    bars_in = ax2.bar(
        xpos - width / 2,
        input_counts,
        width,
        color=[STEEL] * n,
        edgecolor="white",
        linewidth=0.6,
        label="as input $x$",
    )
    bars_tg = ax2.bar(
        xpos + width / 2,
        target_counts,
        width,
        color=[AMBER] * n,
        edgecolor="white",
        linewidth=0.6,
        label="as target $y$",
    )
    for bar, value in zip(bars_in, input_counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.08,
            str(value),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=NAVY,
        )
    for bar, value in zip(bars_tg, target_counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.08,
            str(value),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=NAVY,
        )
    ax2.set_xticks(xpos, [str(p) for p in range(n)], fontsize=8.2)
    ax2.set_ylim(0, 3.85)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.tick_params(axis="y", labelsize=8.2)
    ax2.set_xlabel("stream position $k$", fontsize=8.8, labelpad=2)
    ax2.set_ylabel("windows covering $k$", fontsize=8.8)
    ax2.set_title("(b) Boundary positions play one role only", fontsize=9.5)
    ax2.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.4,
        frameon=False,
        handlelength=1.1,
        columnspacing=1.0,
        borderaxespad=0.2,
    )
    polish_axes(ax2, grid_axis="y")
    ax2.set_axisbelow(True)

    save_figure(fig, "lesson27-window-alignment.pdf")


def make_utf8_coverage() -> None:
    """Figure: UTF-8 byte ids of a multibyte string and 256-id coverage."""
    text = SAMPLE_TEXT
    ids = list(text.encode("utf-8"))
    assert ids == EXPECTED_SAMPLE_IDS
    assert len(text) == 10
    assert len(ids) == 14
    assert len(set(ids)) == 11

    # UTF-8 byte length of the code point producing each token position.
    lengths_at_pos: list[int] = []
    for ch in text:
        chunk = list(ch.encode("utf-8"))
        lengths_at_pos.extend([len(chunk)] * len(chunk))
    assert lengths_at_pos == [1, 1, 1, 1, 1, 1, 1, 2, 2, 1, 4, 4, 4, 4]
    assert lengths_at_pos.count(1) == 8
    assert lengths_at_pos.count(2) == 2
    assert lengths_at_pos.count(4) == 4
    assert len(lengths_at_pos) == len(ids) == 14

    colour_for = {1: STEEL, 2: AMBER, 4: PURPLE}
    fill_for = {1: LIGHT_BLUE, 2: LIGHT_AMBER, 4: LIGHT_PURPLE}
    code_for = {1: 1, 2: 2, 4: 3}

    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.55, 3.05),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        constrained_layout=True,
    )

    # (a) byte id at each token position.
    pos = np.arange(len(ids))
    ax.axhspan(0, 127.5, color="#F3F7FD", zorder=0)
    ax.axhspan(127.5, 191.5, color="#FCF7EC", zorder=0)
    ax.axhspan(191.5, 255.5, color="#F7F3FB", zorder=0)
    for x, value, length in zip(pos, ids, lengths_at_pos):
        ax.vlines(x, 0, value, color=colour_for[length], linewidth=1.15, alpha=0.72, zorder=1)
        ax.scatter([x], [value], s=27, color=colour_for[length], edgecolor="white", linewidth=0.5, zorder=2)
        ax.text(x, value + 9.5, str(value), ha="center", va="bottom", fontsize=6.7, color=NAVY, zorder=3)
    ax.set_xlim(-0.65, len(ids) - 0.35)
    ax.set_ylim(0, 292)
    ax.set_xticks(pos, [str(i) for i in range(len(ids))], fontsize=7.4)
    ax.set_yticks([0, 64, 128, 192, 255])
    ax.tick_params(axis="y", labelsize=7.6)
    ax.set_xlabel("byte-token position $t$", fontsize=8.6, labelpad=2)
    ax.set_ylabel("byte id (0--255)", fontsize=8.6)
    ax.set_title("(a) 10 code points encode to 14 byte ids", fontsize=9.4)
    # Braces/annotations for the three multibyte groups.
    ax.annotate(
        "ASCII: 8 bytes",
        xy=(3.5, 132),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=STEEL,
        fontweight="bold",
    )
    ax.annotate(
        "U+00E9: 2 bytes (195, 169)",
        xy=(7.5, 221),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=AMBER,
        fontweight="bold",
    )
    ax.annotate(
        "U+1F600: 4 bytes",
        xy=(11.5, 272),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=PURPLE,
        fontweight="bold",
    )
    ax.legend(
        handles=[
            Patch(facecolor=LIGHT_BLUE, edgecolor=STEEL, label="1-byte codepoint"),
            Patch(facecolor=LIGHT_AMBER, edgecolor=AMBER, label="2-byte codepoint"),
            Patch(facecolor=LIGHT_PURPLE, edgecolor=PURPLE, label="4-byte codepoint"),
        ],
        loc="upper left",
        fontsize=6.5,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        handlelength=1.0,
        borderpad=0.25,
        labelspacing=0.22,
    )
    polish_axes(ax, grid_axis=None)

    # (b) 16 x 16 map of the complete 256-id byte vocabulary.
    grid = np.zeros((16, 16), dtype=int)
    class_of_id: dict[int, int] = {}
    for value, length in zip(ids, lengths_at_pos):
        class_of_id[value] = code_for[length]
        grid[value // 16, value % 16] = class_of_id[value]
    assert int((grid > 0).sum()) == 11
    assert int((grid == 0).sum()) == 245

    cmap = ListedColormap(["#EEF1F5", "#BFD6F2", "#F2D49B", "#D6C8EC"])
    ax2.imshow(grid, cmap=cmap, vmin=0, vmax=3, origin="upper", interpolation="nearest")
    ax2.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, 16, 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.0)
    ax2.grid(which="major", visible=False)
    ax2.tick_params(which="minor", bottom=False, left=False)
    for val, cls in sorted(class_of_id.items()):
        row, col = val // 16, val % 16
        ax2.text(col, row, str(val), ha="center", va="center", fontsize=5.4, color=NAVY, fontweight="bold")
    ax2.set_xlim(-0.5, 15.5)
    ax2.set_ylim(15.5, -0.5)
    ax2.set_xticks([0, 4, 8, 12], ["0", "4", "8", "12"], fontsize=7.2)
    ax2.set_yticks([0, 4, 8, 12], ["0", "4", "8", "12"], fontsize=7.2)
    ax2.set_xlabel("low nibble (column)", fontsize=8.2, labelpad=2)
    ax2.set_ylabel("high nibble (row)", fontsize=8.2, labelpad=2)
    ax2.set_title("(b) 256-id vocabulary: 11 used, 245 unused", fontsize=9.4)
    for spine in ax2.spines.values():
        spine.set_visible(False)

    save_figure(fig, "lesson27-utf8-coverage.pdf")


def make_split_leakage() -> None:
    """Figure: splitting before windowing has zero overlap; splitting after leaks."""
    n = 40
    t_len = 4
    cut = 30  # train tokens 0..29; validation tokens 30..39
    starts_all = list(range(n - t_len))
    assert starts_all == list(range(36))

    # Correct order: split the token stream, then cut windows inside each side.
    correct_train_starts = [s for s in starts_all if s + t_len <= cut - 1]
    correct_val_starts = [s for s in starts_all if s >= cut]
    assert correct_train_starts == list(range(0, 26))
    assert correct_val_starts == list(range(30, 36))

    # Wrong order: cut windows from the full stream, then split windows at start 30.
    wrong_train_starts = [s for s in starts_all if s < cut]
    wrong_val_starts = [s for s in starts_all if s >= cut]
    assert wrong_train_starts == list(range(0, 30))
    assert wrong_val_starts == list(range(30, 36))

    def coverage(starts: list[int]) -> set[int]:
        return {p for s in starts for p in range(s, s + t_len + 1)}

    correct_train = coverage(correct_train_starts)
    correct_val = coverage(correct_val_starts)
    wrong_train = coverage(wrong_train_starts)
    wrong_val = coverage(wrong_val_starts)

    assert correct_train == set(range(0, 30))
    assert correct_val == set(range(30, 40))
    assert wrong_train == set(range(0, 34))
    assert wrong_val == set(range(30, 40))
    assert correct_train & correct_val == set()
    assert wrong_train & wrong_val == {30, 31, 32, 33}
    assert len(correct_train & correct_val) == 0
    assert len(wrong_train & wrong_val) == 4
    assert len(wrong_val) == 10
    assert len(wrong_train & wrong_val) / len(wrong_val) == 0.4
    crossing_train = [s for s in wrong_train_starts if coverage([s]) & wrong_val]
    assert crossing_train == [26, 27, 28, 29]
    assert [s for s in correct_train_starts if coverage([s]) & correct_val] == []

    fig, (ax, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.55, 2.75),
        gridspec_kw={"width_ratios": [1.72, 1.0]},
        constrained_layout=True,
    )

    # (a) token coverage rows: positions shared by both sides are marked in red.
    rows = [
        ("split tokens first\n(train 0--29, val 30--39)", 1.0, correct_train, correct_val),
        ("cut windows first\n(train 0--33, val 30--39)", 0.0, wrong_train, wrong_val),
    ]
    for _, (_, y, train_set, val_set) in enumerate(rows):
        for p in range(n):
            in_train = p in train_set
            in_val = p in val_set
            if in_train and in_val:
                face, edge = LIGHT_RED, CORAL
            elif in_train:
                face, edge = LIGHT_BLUE, STEEL
            elif in_val:
                face, edge = LIGHT_AMBER, AMBER
            else:
                face, edge = "white", LINE_GRAY
            ax.add_patch(
                Rectangle(
                    (p - 0.45, y - 0.27),
                    0.90,
                    0.54,
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=0.35,
                )
            )
    ax.axvline(cut - 0.5, color=NAVY, linewidth=0.9, linestyle="--", zorder=3)
    ax.text(
        31.5,
        0.45,
        "shared validation tokens 30--33",
        ha="center",
        va="center",
        fontsize=7.0,
        color=CORAL,
        fontweight="bold",
    )
    # Compact in-axes legend along the top of panel (a).
    legend_items = [
        (0.6, LIGHT_BLUE, STEEL, "train only"),
        (9.8, LIGHT_AMBER, AMBER, "validation only"),
        (20.2, LIGHT_RED, CORAL, "both (leak)"),
    ]
    for lx, face, edge, label in legend_items:
        ax.add_patch(
            Rectangle((lx, 1.61), 1.1, 0.17, facecolor=face, edgecolor=edge, linewidth=0.4)
        )
        ax.text(lx + 1.55, 1.695, label, ha="left", va="center", fontsize=6.8, color=NAVY)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-0.62, 1.98)
    ax.set_yticks([1.0, 0.0], [label for label, _, _, _ in rows], fontsize=7.6)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks([0, 10, 20, 30, 39], ["0", "10", "20", "30", "39"], fontsize=7.8)
    ax.set_xlabel("token position $k$", fontsize=8.5, labelpad=2)
    ax.set_title("(a) Tokens covered by training and validation windows", fontsize=9.2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    # (b) share of validation token positions that also appear in training.
    shares = [len(correct_train & correct_val) / len(correct_val)]
    shares.append(len(wrong_train & wrong_val) / len(wrong_val))
    assert shares == [0.0, 0.4]
    bars = ax2.bar(
        [0, 1],
        shares,
        width=0.52,
        color=[STEEL, CORAL],
        edgecolor="white",
        linewidth=0.8,
    )
    ax2.set_xticks([0, 1], ["split tokens\nfirst", "cut windows\nfirst"], fontsize=7.8)
    ax2.set_ylim(0, 0.56)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax2.tick_params(axis="y", labelsize=7.8)
    ax2.set_ylabel("validation positions seen in training", fontsize=8.3)
    ax2.set_title("(b) Leakage across the cut", fontsize=9.2)
    ax2.text(0, 0.025, "0 / 10\n(0%)", ha="center", va="bottom", fontsize=8.0, color=NAVY, fontweight="bold")
    ax2.text(1, 0.425, "4 / 10\n(40%)", ha="center", va="bottom", fontsize=8.0, color=CORAL, fontweight="bold")
    polish_axes(ax2, grid_axis="y")
    ax2.set_axisbelow(True)

    save_figure(fig, "lesson27-split-leakage.pdf")


def main() -> None:
    use_style()
    verify_arithmetic()
    make_window_alignment()
    make_utf8_coverage()
    make_split_leakage()
    print(
        "Lesson 27 figures written: "
        "lesson27-window-alignment.pdf, lesson27-utf8-coverage.pdf, "
        "lesson27-split-leakage.pdf"
    )
    print(
        "Verified values: cat->[99,97,116]; sample bytes=14 from 10 code points; "
        "ln(256)=5.5451774445; 20,000,000/256=78,125; "
        "split leakage 4/10=40% (windows first) vs 0% (split first)"
    )


if __name__ == "__main__":
    main()
