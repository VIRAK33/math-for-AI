"""Generate the numerical figures for Lesson 02 (Matrices as Linear Transformations).

Run from the v2 directory:

    MPLCONFIGDIR="${TMPDIR:-/tmp}/mathai-v2-mpl" python3 figures/make_lesson02.py

The script writes three vector PDFs beside itself:

    lesson02-grid.pdf         M = [[2, 1], [1, 2]] acting on the integer lattice,
                              the unit square and the point (1, 0.5)
    lesson02-singular.pdf     rank-one collapse J and 3D cube volumes for D, P, F
    lesson02-determinant.pdf  A(t) = [[2, t], [1, 2]]: signed area, collapse at
                              t = 4 and orientation reversal for t > 4

Every number quoted in the lesson is computed here, printed, and asserted, so
the figures and the prose cannot drift apart.  PDF timestamps are suppressed,
which makes every output byte-for-byte reproducible.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

import visual_style as vs

# ---------------------------------------------------------------------------
# Matrices and reference data (keep in step with lesson-02-v2.tex)
# ---------------------------------------------------------------------------
M = np.array([[2.0, 1.0], [1.0, 2.0]])
UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
POINT_X = np.array([1.0, 0.5])

J_RANK1 = np.ones((2, 2))
D3 = np.diag([2.0, 3.0, 0.5])
P3 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
F3 = np.diag([2.0, 3.0, 0.0])


def signed_area(vertices: np.ndarray) -> float:
    """Shoelace signed area of a polygon given as ordered rows (x, y)."""
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def arrow(ax, start, end, color, lw=1.6, ms=11.0, zorder=5) -> None:
    ax.annotate(
        "",
        xy=tuple(end),
        xytext=tuple(start),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            mutation_scale=ms,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=zorder,
    )


def draw_axes(ax, xlim, ylim, labels=True, lw=0.8) -> None:
    """Draw the coordinate axes as thin arrows on a geometry panel."""
    x0, x1 = xlim
    y0, y1 = ylim
    y_axis = 0.0 if y0 < 0 < y1 else y0 + 0.04 * (y1 - y0)
    x_axis = 0.0 if x0 < 0 < x1 else x0 + 0.04 * (x1 - x0)
    ax.annotate(
        "",
        xy=(x1, y_axis),
        xytext=(x0, y_axis),
        arrowprops=dict(arrowstyle="-|>", color=vs.LINE_GRAY, lw=lw, mutation_scale=9,
                        shrinkA=0, shrinkB=0),
        zorder=1,
    )
    ax.annotate(
        "",
        xy=(x_axis, y1),
        xytext=(x_axis, y0),
        arrowprops=dict(arrowstyle="-|>", color=vs.LINE_GRAY, lw=lw, mutation_scale=9,
                        shrinkA=0, shrinkB=0),
        zorder=1,
    )
    if labels:
        ax.text(x1 - 0.06 * (x1 - x0), y_axis + 0.05 * (y1 - y0), r"$x_1$",
                color=vs.GRAY, fontsize=8.5, ha="right", va="bottom")
        ax.text(x_axis + 0.05 * (x1 - x0), y1 - 0.05 * (y1 - y0), r"$x_2$",
                color=vs.GRAY, fontsize=8.5, ha="left", va="top")


def geometry_frame(ax, xlim, ylim, title: str, labels=True) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, loc="left", fontsize=10.5)
    draw_axes(ax, xlim, ylim, labels=labels)


# ---------------------------------------------------------------------------
# Figure 1: M acting on the lattice
# ---------------------------------------------------------------------------
def grid_action() -> Path:
    det_m = float(np.linalg.det(M))
    cols = [M[:, 0], M[:, 1]]
    mx = M @ POINT_X
    corners_img = (M @ UNIT_SQUARE.T).T
    area_img = signed_area(corners_img)

    assert np.allclose(cols[0], (2.0, 1.0)) and np.allclose(cols[1], (1.0, 2.0))
    assert np.allclose(mx, (2.5, 2.0))
    assert np.isclose(det_m, 3.0) and np.isclose(area_img, 3.0)
    assert np.allclose(corners_img, [[0, 0], [2, 1], [3, 3], [1, 2]])
    # The midpoint of the right edge maps to the midpoint of its image.
    mid_domain = 0.5 * (UNIT_SQUARE[1] + UNIT_SQUARE[2])
    mid_image = 0.5 * (corners_img[1] + corners_img[2])
    assert np.allclose(M @ mid_domain, mid_image) and np.allclose(mid_image, mx)

    print(f"M columns: Me1 = {tuple(cols[0])}, Me2 = {tuple(cols[1])}")
    print(f"det M = {det_m:.1f}; shoelace area of image of unit square = {area_img:.1f}")
    print(f"unit-square corners -> {corners_img.tolist()}")
    print(f"M(1, 0.5) = {tuple(mx)}; right-edge midpoint {tuple(mid_domain)} -> {tuple(mid_image)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95))
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.05, wspace=0.08)

    xlim = (-1.45, 3.85)
    ylim = (-1.05, 3.75)

    # (a) domain ------------------------------------------------------------
    geometry_frame(ax1, xlim, ylim, r"(a) Before: the standard integer grid")
    for k in range(-2, 5):
        ax1.plot([k, k], list(ylim), color="#D9DEE5", lw=0.65, zorder=0)
        ax1.plot(list(xlim), [k, k], color="#D9DEE5", lw=0.65, zorder=0)
    ax1.add_patch(
        Polygon(UNIT_SQUARE, closed=True, facecolor=vs.LIGHT_BLUE,
                edgecolor=vs.STEEL, linewidth=1.05, alpha=0.9, zorder=2)
    )
    arrow(ax1, (0, 0), (1, 0), vs.NAVY, lw=1.7)
    arrow(ax1, (0, 0), (0, 1), vs.NAVY, lw=1.7)
    ax1.text(0.94, -0.20, r"$e_1$", color=vs.NAVY, fontsize=9.5, ha="center", va="top")
    ax1.text(-0.16, 0.93, r"$e_2$", color=vs.NAVY, fontsize=9.5, ha="right", va="center")
    ax1.plot([1], [0.5], "o", ms=5.4, color=vs.AMBER, markeredgecolor="white",
             markeredgewidth=0.9, zorder=8)
    ax1.annotate(
        r"$x=(1,\,0.5)$",
        xy=(1.0, 0.5),
        xytext=(1.18, 0.15),
        fontsize=8.5,
        color="#8A5A12",
        arrowprops=dict(arrowstyle="-", color=vs.AMBER, lw=0.75),
        zorder=9,
    )
    ax1.text(0.08, 2.92, "unit square", color=vs.STEEL, fontsize=8.2, ha="left", va="top")
    ax1.annotate("", xy=(0.5, 2.86), xytext=(0.45, 1.1),
                 arrowprops=dict(arrowstyle="-", color=vs.STEEL, lw=0.7, alpha=0.8))

    # (b) target ------------------------------------------------------------
    geometry_frame(ax2, xlim, ylim, r"(b) After $M$: straight, evenly spaced lines")
    for k in range(-8, 9):
        # image of the vertical line x1 = k: through M(k, 0), direction Me1
        base = M @ np.array([k, 0.0])
        direction = cols[0]
        p, q = base - 12.0 * direction, base + 12.0 * direction
        ax2.plot([p[0], q[0]], [p[1], q[1]], color="#D9DEE5", lw=0.65, zorder=0)
        # image of the horizontal line x2 = k: through M(0, k), direction Me2
        base = M @ np.array([0.0, k])
        direction = cols[1]
        p, q = base - 12.0 * direction, base + 12.0 * direction
        ax2.plot([p[0], q[0]], [p[1], q[1]], color="#D9DEE5", lw=0.65, zorder=0)
    # the two coordinate axes of the target plane (images of the domain axes)
    for base_dir, color in ((cols[0], vs.LINE_GRAY), (cols[1], vs.LINE_GRAY)):
        p, q = -12.0 * base_dir, 12.0 * base_dir
        ax2.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.85, zorder=1)
    ax2.add_patch(
        Polygon(corners_img, closed=True, facecolor=vs.LIGHT_BLUE,
                edgecolor=vs.STEEL, linewidth=1.05, alpha=0.9, zorder=2)
    )
    arrow(ax2, (0, 0), cols[0], vs.CORAL, lw=1.8, zorder=6)
    arrow(ax2, (0, 0), cols[1], vs.TEAL, lw=1.8, zorder=6)
    ax2.text(1.98, 0.62, r"$Me_1=(2,1)$", color=vs.CORAL, fontsize=8.3,
             ha="left", va="center", zorder=9)
    ax2.text(0.58, 2.27, r"$Me_2=(1,2)$", color="#1F7A70", fontsize=8.3,
             ha="right", va="center", zorder=9)
    ax2.plot([mx[0]], [mx[1]], "o", ms=5.8, color=vs.AMBER, markeredgecolor="white",
             markeredgewidth=0.9, zorder=8)
    ax2.annotate(
        r"$Mx=(2.5,\,2)$",
        xy=(2.5, 2.0),
        xytext=(2.62, 1.05),
        fontsize=8.5,
        color="#8A5A12",
        arrowprops=dict(arrowstyle="-", color=vs.AMBER, lw=0.75),
        zorder=9,
    )
    ax2.text(1.52, 1.48, r"area $=3$", color=vs.NAVY, fontsize=8.8, ha="center",
             va="center", zorder=9,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                       edgecolor="none", alpha=0.82))

    return vs.save_figure(fig, "lesson02-grid.pdf")


# ---------------------------------------------------------------------------
# Figure 2: rank-one collapse and 3D volume scaling
# ---------------------------------------------------------------------------
def singular_and_volume() -> Path:
    det_j = float(np.linalg.det(J_RANK1))
    rank_j = int(np.linalg.matrix_rank(J_RANK1))
    j_e1, j_e2 = J_RANK1 @ np.array([1.0, 0.0]), J_RANK1 @ np.array([0.0, 1.0])
    j_kernel = J_RANK1 @ np.array([1.0, -1.0])
    j_diag = J_RANK1 @ np.array([1.0, 1.0])
    assert abs(det_j) < 1e-12 and rank_j == 1
    assert np.allclose(j_e1, (1, 1)) and np.allclose(j_e2, (1, 1))
    assert np.allclose(j_kernel, 0) and np.allclose(j_diag, (2, 2))

    maps = [("D", D3), ("P", P3), ("F", F3)]
    dets = {name: float(np.linalg.det(mat)) for name, mat in maps}
    ranks = {name: int(np.linalg.matrix_rank(mat)) for name, mat in maps}
    vols = {name: abs(dets[name]) for name, _ in maps}
    assert np.allclose([dets["D"], dets["P"], dets["F"]], [3.0, 1.0, 0.0])
    assert [ranks["D"], ranks["P"], ranks["F"]] == [3, 3, 2]
    assert np.allclose([vols["D"], vols["P"], vols["F"]], [3.0, 1.0, 0.0])
    assert np.allclose(D3 @ np.array([1.0, 1.0, 1.0]), (2, 3, 0.5))
    assert np.allclose(P3 @ np.array([1.0, 1.0, 1.0]), (2, 1, 1))
    assert np.allclose(P3 @ np.array([0.0, 1.0, 0.0]), (1, 1, 0))
    assert np.allclose(P3 @ np.array([0.0, 0.0, 1.0]), (0, 0, 1))
    assert np.allclose(F3 @ np.array([1.0, 1.0, 1.0]), (2, 3, 0))
    assert np.allclose(F3 @ np.array([0.0, 0.0, 1.0]), 0)
    assert np.allclose(D3 @ np.diag([0.5, 1.0 / 3.0, 2.0]), np.eye(3))
    p_face_area = float(np.linalg.norm(np.cross(P3 @ np.array([0.0, 1.0, 0.0]),
                                               P3 @ np.array([0.0, 0.0, 1.0]))))
    assert np.isclose(p_face_area, np.sqrt(2.0))

    print(f"J: det = {det_j:.1f}, rank = {rank_j}; J e1 = J e2 = {tuple(j_e1)}, "
          f"J(1,-1) = {tuple(j_kernel)}")
    print("D, P, F: det = "
          + ", ".join(f"{dets[k]:.1f}" for k in ("D", "P", "F"))
          + "; rank = " + ", ".join(str(ranks[k]) for k in ("D", "P", "F"))
          + "; unit-cube volumes = " + ", ".join(f"{vols[k]:.1f}" for k in ("D", "P", "F")))
    print(f"P maps the e2-e3 unit square to a rectangle of area {p_face_area:.6f} = sqrt(2)")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.9, 3.25), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.05, wspace=0.14)

    # (a) J collapses the plane onto the diagonal ---------------------------
    xlim = (-2.35, 3.05)
    ylim = (-2.65, 3.15)
    geometry_frame(ax1, xlim, ylim, r"(a) All-ones $J$: rank $1$")
    # domain unit square, kept only as a ghost of what is being mapped
    ax1.add_patch(
        Polygon(UNIT_SQUARE, closed=True, facecolor="none", edgecolor=vs.LINE_GRAY,
                linewidth=0.95, linestyle=(0, (3.0, 2.2)), zorder=2)
    )
    ax1.plot([-2.35, 3.05], [2.35, -3.05], color=vs.GRAY, lw=1.0,
             linestyle=(0, (4.0, 2.6)), zorder=1)
    ax1.plot([-2.8, 3.3], [-2.8, 3.3], color=vs.CORAL, lw=0.9, alpha=0.55, zorder=1)
    ax1.plot([0, 2.0], [0, 2.0], color=vs.CORAL, lw=3.0, solid_capstyle="round", zorder=3)
    # two distinct inputs landing on the same output
    for src in ((1.0, 0.0), (0.0, 1.0)):
        ax1.plot([src[0]], [src[1]], "o", ms=4.6, color=vs.NAVY, zorder=7)
        arrow(ax1, src, (1.0, 1.0), vs.AMBER, lw=1.25, ms=9.5, zorder=4)
    ax1.plot([1.0], [1.0], "o", ms=6.2, color=vs.CORAL, markeredgecolor="white",
             markeredgewidth=0.9, zorder=8)
    ax1.text(1.08, -0.14, r"$(1,0)$", color=vs.NAVY, fontsize=8.2, ha="left", va="top")
    ax1.text(-0.10, 1.0, r"$(0,1)$", color=vs.NAVY, fontsize=8.2, ha="right", va="center",
             zorder=9, bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                                 edgecolor="none", alpha=0.82))
    ax1.text(1.10, 0.82, r"$(1,1)$", color="#8A5A12", fontsize=8.2, ha="left", va="center",
             zorder=9, bbox=dict(boxstyle="round,pad=0.10", facecolor="white",
                                 edgecolor="none", alpha=0.82))

    # (b) volume of the image of the unit cube ------------------------------
    names = ["D", "P", "F"]
    pretty = {
        "D": r"$D=\mathrm{diag}(2,3,0.5)$",
        "P": r"$P$ (shear)",
        "F": r"$F=\mathrm{diag}(2,3,0)$",
    }
    colors = {"D": vs.STEEL, "P": vs.TEAL, "F": vs.CORAL}
    y = np.arange(len(names))[::-1]
    bar_vals = [vols[k] for k in names]
    bars = ax2.barh(y, bar_vals, height=0.52, color=[colors[k] for k in names],
                    edgecolor="white", zorder=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels([pretty[k] for k in names], fontsize=9.2)
    ax2.set_xlim(0, 3.9)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xlabel(r"volume of image of unit cube $=|\mathrm{det}\,A|$", fontsize=9.0)
    ax2.set_title("(b) Three dimensions: stretching, shearing, flattening", loc="left",
                  fontsize=10.5)
    ax2.grid(False)
    ax2.grid(True, axis="x", zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["left"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(axis="y", length=0, pad=5)
    for yi, k, bar in zip(y, names, bars):
        label = (f"volume {vols[k]:.0f};  det {dets[k]:+.0f};  rank {ranks[k]}"
                 if k != "F" else
                 "volume 0;  det 0;  rank 2;  kernel = $z$-axis")
        if k == "F":
            ax2.text(0.10, yi, label, va="center", ha="left", fontsize=8.4,
                     color="#8E3D39")
        else:
            ax2.text(vols[k] + 0.10, yi, label, va="center", ha="left", fontsize=8.4,
                     color=vs.NAVY)
    return vs.save_figure(fig, "lesson02-singular.pdf")


# ---------------------------------------------------------------------------
# Figure 3: the determinant family A(t)
# ---------------------------------------------------------------------------
def area_family() -> Path:
    def a_of(t: float) -> np.ndarray:
        return np.array([[2.0, t], [1.0, 2.0]])

    ts = np.array([1.0, 3.0, 4.0, 5.0, 6.0])
    dets, areas, ranks = [], [], []
    for t in ts:
        mat = a_of(t)
        det = float(np.linalg.det(mat))
        img = (mat @ UNIT_SQUARE.T).T
        dets.append(det)
        areas.append(signed_area(img))
        ranks.append(int(np.linalg.matrix_rank(mat)))
    assert np.allclose(dets, 4.0 - ts, atol=1e-12)
    assert np.allclose(areas, 4.0 - ts, atol=1e-12)
    assert ranks == [2, 2, 1, 2, 2]
    assert abs(dets[2]) < 1e-12
    # equal magnitudes of area, opposite orientation at t=3 and t=5
    assert np.isclose(abs(dets[1]), 1.0) and np.isclose(abs(dets[3]), 1.0)
    assert dets[1] > 0 > dets[3]

    # near-singular limiting case: t = 3.99
    t_near = 3.99
    a_near = a_of(t_near)
    det_near = float(np.linalg.det(a_near))
    inv_near = np.linalg.inv(a_near)
    cond_near = float(np.linalg.cond(a_near))
    cond_m = float(np.linalg.cond(M))
    delta_y = np.array([0.0, 0.01])
    delta_x = inv_near @ delta_y
    assert np.isclose(det_near, 0.01, atol=1e-12)
    assert np.allclose(inv_near, [[200.0, -399.0], [-100.0, 200.0]], atol=1e-9)
    assert np.isclose(cond_near, 2492.0096, atol=1e-2)
    assert np.isclose(cond_m, 3.0, atol=1e-9)
    assert np.allclose(delta_x, [-3.99, 2.0], atol=1e-12)
    assert np.isclose(np.linalg.norm(delta_x), 4.463, atol=1e-3)

    print("A(t): t = " + ", ".join(f"{t:.0f}" for t in ts)
          + "; signed areas = " + ", ".join(f"{a:+.0f}" for a in areas)
          + "; ranks = " + ", ".join(str(r) for r in ranks))
    print(f"cond(M) = {cond_m:.1f}; cond(A(3.99)) = {cond_near:.4f}")
    print(f"A(3.99)^(-1) = [[{inv_near[0,0]:.1f}, {inv_near[0,1]:.1f}], "
          f"[{inv_near[1,0]:.1f}, {inv_near[1,1]:.1f}]]")
    print(f"output error (0, 0.01) -> input error ({delta_x[0]:.2f}, {delta_x[1]:.2f}), "
          f"norm {np.linalg.norm(delta_x):.3f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.95),
                                   gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.05, wspace=0.16)

    # (a) signed area against t --------------------------------------------
    t = np.linspace(-1.0, 7.0, 401)
    d = 4.0 - t
    ax1.axhline(0.0, color=vs.NAVY, lw=0.85, zorder=2)
    ax1.fill_between(t, 0, d, where=d >= 0, color=vs.LIGHT_BLUE, alpha=0.75, zorder=1)
    ax1.fill_between(t, 0, d, where=d <= 0, color=vs.LIGHT_RED, alpha=0.8, zorder=1)
    ax1.plot(t, d, color=vs.STEEL, lw=1.8, zorder=3)
    ax1.plot([1.0, 4.0, 5.0], [3.0, 0.0, -1.0], "o", ms=5.2, color=vs.NAVY,
             markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax1.annotate(r"$t=1$: det $+3$", xy=(1.0, 3.0), xytext=(0.05, 4.55),
                 fontsize=8.2, color=vs.NAVY,
                 arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, lw=0.7))
    ax1.annotate(r"$t=4$: det $0$", xy=(4.0, 0.0), xytext=(4.12, 0.75),
                 fontsize=8.2, color=vs.NAVY,
                 arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, lw=0.7))
    ax1.annotate(r"$t=5$: det $-1$", xy=(5.0, -1.0), xytext=(4.02, -2.68),
                 fontsize=8.2, color="#8E3D39",
                 arrowprops=dict(arrowstyle="-", color=vs.LINE_GRAY, lw=0.7))
    ax1.text(-0.9, -3.22,
             "blue: det > 0 (preserved)\nred: det < 0 (reversed)",
             color=vs.GRAY, fontsize=7.6, ha="left", va="bottom", linespacing=1.25,
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none",
                       alpha=0.82))
    ax1.set_xlim(-1.0, 7.0)
    ax1.set_ylim(-3.35, 5.55)
    ax1.set_xticks([0, 2, 4, 6])
    ax1.set_yticks([-2, 0, 2, 4])
    ax1.set_xlabel(r"parameter $t$", fontsize=9.2)
    ax1.set_ylabel(r"signed area $\mathrm{det}\,A(t)=4-t$", fontsize=9.2)
    ax1.set_title(r"(a) Signed area $\mathrm{det}\,A(t)=4-t$ crosses zero at $t=4$",
                  loc="left", fontsize=10.5)
    ax1.grid(False)
    ax1.grid(True, axis="y", zorder=0)
    ax1.set_axisbelow(True)
    vs.polish_axes(ax1, grid_axis="y")

    # (b) images of the unit square ----------------------------------------
    xlim = (-0.45, 7.6)
    ylim = (-0.55, 4.65)
    geometry_frame(ax2, xlim, ylim, r"(b) Image of the unit square under $A(t)$",
                   labels=False)
    # t = 1 (M)
    img1 = (a_of(1.0) @ UNIT_SQUARE.T).T
    ax2.add_patch(Polygon(img1, closed=True, facecolor=vs.LIGHT_BLUE,
                          edgecolor=vs.STEEL, lw=1.15, alpha=0.85, zorder=2))
    arrow(ax2, (2.42, 1.87), (2.90, 2.86), vs.STEEL, lw=1.2, ms=9.0, zorder=5)
    # t = 5 (orientation reversed)
    img5 = (a_of(5.0) @ UNIT_SQUARE.T).T
    ax2.add_patch(Polygon(img5, closed=True, facecolor=vs.LIGHT_RED,
                          edgecolor=vs.CORAL, lw=1.15, alpha=0.62, zorder=2))
    arrow(ax2, (4.32, 1.86), (5.45, 2.31), vs.CORAL, lw=1.2, ms=9.0, zorder=5)
    # t = 4 (collapsed segment)
    seg = np.array([[0.0, 0.0], [6.0, 3.0]])
    ax2.plot(seg[:, 0], seg[:, 1], color="#9A3D3A", lw=2.6, solid_capstyle="round", zorder=4)
    ax2.text(6.18, 3.02, r"$t=4$: segment", color="#9A3D3A", fontsize=8.2,
             ha="left", va="center")
    legend_handles = [
        Line2D([0], [0], color=vs.STEEL, lw=1.6, label=r"$t=1$: det $+3$ (anticlockwise)"),
        Line2D([0], [0], color="#9A3D3A", lw=2.0, label=r"$t=4$: det $0$ (collapsed)"),
        Line2D([0], [0], color=vs.CORAL, lw=1.6, label=r"$t=5$: det $-1$ (clockwise)"),
    ]
    ax2.legend(handles=legend_handles, loc="upper left", fontsize=7.5,
               handlelength=1.8, borderaxespad=0.05, labelspacing=0.22)

    return vs.save_figure(fig, "lesson02-determinant.pdf")


def main() -> None:
    vs.use_style()
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.6,
            "grid.linewidth": 0.55,
        }
    )
    outputs = [grid_action(), singular_and_volume(), area_family()]
    for out in outputs:
        print(f"wrote {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
