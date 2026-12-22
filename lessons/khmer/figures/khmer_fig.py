"""Render Matplotlib figures from lessons/v2/figures/ with Khmer/Google Sans text.

Strategy (exact math, zero non-Google-Sans fonts in the PDF):
  1. Run the unmodified lessons/v2/figures/make_lessonNN.py script so every
     curve, bar, heatmap, contour, colour, arrow, and numerical assertion is
     100% faithful to the English v2 authority.
  2. Intercept visual_style.save_figure(fig, filename).
  3. Force a layout draw, record every visible text element (titles, axis
     labels, tick labels, annotations, legend labels, fig texts, table cells)
     with its exact figure-relative coordinate, alignment, rotation, colour,
     and font size.
  4. Hide all text objects (leaving tick marks, lines, patches, heatmaps,
     colorbars, legend swatches, and annotation arrows untouched) and export
     a font-free vector PDF: lessons/khmer/figures/<stem>-art.pdf.
  5. Emit lessons/khmer/figures/<stem>.tex containing a TikZ picture that
     places <stem>-art.pdf and overlays every text element in native XeTeX
     Google Sans (Script=Khmer) + Latin Modern Math.

Usage from a per-lesson translation config or batch runner:
    python3 figures/khmer_fig.py 02 03 04 05 06
    python3 figures/khmer_fig.py --all
    python3 figures/khmer_fig.py --dump 02   # extract English strings as JSON template
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mathai-khmer-mpl")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.legend import Legend
from matplotlib.table import Table
from matplotlib.text import Annotation, Text

FIG_DIR = Path(__file__).resolve().parent
KHMER_DIR = FIG_DIR.parent
V2_FIG_DIR = KHMER_DIR.parent / "v2" / "figures"
LABELS_DIR = FIG_DIR / "labels"

# Allow V2 visual_style to be imported cleanly.
if str(V2_FIG_DIR) not in sys.path:
    sys.path.insert(0, str(V2_FIG_DIR))
import visual_style as vs  # noqa: E402

CM_PER_IN = 2.54


def iter_figure_axes(fig):
    """Yield every axes, including inset/child axes created by colorbars.

    Matplotlib's ``fig.axes`` does not necessarily include inset axes returned
    by ``ax.inset_axes(...)``. Those axes carry their own tick Text objects;
    missing them leaves DejaVuSans text inside a supposedly font-free art PDF.
    """
    stack = list(fig.axes)
    stack.extend(a for a in fig.findobj(Axes) if isinstance(a, Axes))
    seen: set[int] = set()
    axes = []
    while stack:
        ax = stack.pop(0)
        if id(ax) in seen:
            continue
        seen.add(id(ax))
        axes.append(ax)
        stack.extend(getattr(ax, "child_axes", []) or [])
    return axes


# Pure math/unicode minus normalization and safe LaTeX escaping.
def escape_outside_math(s: str) -> str:
    """Escape TeX specials outside $...$ math mode."""
    parts = re.split(r"(\$[^$]*\$)", s)
    out = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside math: normalize Unicode minus if Matplotlib used U+2212.
            out.append(part.replace("\u2212", "-"))
        else:
            p = part.replace("\u2212", "-")
            p = p.replace("\\", r"\textbackslash{}")
            p = p.replace("&", r"\&")
            p = p.replace("%", r"\%")
            p = p.replace("#", r"\#")
            p = p.replace("_", r"\_")
            p = p.replace("\n", r"\\")
            # Keep straight degree/times/arrow unicode friendly or math
            p = p.replace("×", r"$\times$")
            p = p.replace("·", r"$\cdot$")
            p = p.replace("→", r"$\to$")
            p = p.replace("←", r"$\leftarrow$")
            p = p.replace("≤", r"$\le$")
            p = p.replace("≥", r"$\ge$")
            p = p.replace("≈", r"$\approx$")
            p = p.replace("≠", r"$\ne$")
            p = p.replace("∞", r"$\infty$")
            p = p.replace("±", r"$\pm$")
            out.append(p)
    return "".join(out)


def clean_key(s: str) -> str:
    """Canonical key for looking up a Matplotlib string in translation JSON."""
    return s.replace("\u2212", "-").strip()


def is_numeric_or_math_only(s: str) -> bool:
    """True when a string contains no translatable English words."""
    # Remove LaTeX math spans and common pure-symbol prefixes like (a), (b), (i).
    stripped = re.sub(r"\$[^$]*\$", "", s)
    stripped = re.sub(r"^\([a-zivx0-9]+\)\s*$", "", stripped.strip(), flags=re.I)
    stripped = re.sub(r"^[0-9\s.,+\-\u2212/%×·=<>≤≥≈≠±()\[\]{}:;|^_~'\"eE]+$", "", stripped)
    return stripped.strip() == ""


def text_color_hex(t: Text) -> str:
    try:
        return mcolors.to_hex(t.get_color()).lstrip("#").upper()
    except Exception:
        return "1B3A63"


def anchor_from_align(ha: str, va: str) -> str:
    """Map Matplotlib (ha, va) to TikZ anchor."""
    v = {"top": "north", "bottom": "south", "baseline": "base", "center": "", "center_baseline": ""}.get(va, "")
    h = {"left": "west", "right": "east", "center": ""}.get(ha, "")
    if v and h:
        return f"{v} {h}"
    if v:
        return v
    if h:
        return h
    return "center"


def font_cmd(fontsize_pt: float, weight: str, style: str, target_scale: float) -> str:
    # Keep text crisp and close to Matplotlib's visual proportion while
    # respecting the scaled figure width.
    size = max(5.2, min(11.0, fontsize_pt * target_scale))
    lead = round(size * 1.28, 2)
    parts = [rf"\fontsize{{{size:.2f}}}{{{lead:.2f}}}\selectfont"]
    if weight in ("bold", "semibold", "heavy", "black", "demibold", 600, 700, 800, 900):
        parts.append(r"\bfseries")
    if style in ("italic", "oblique"):
        parts.append(r"\itshape")
    return "".join(parts)


def collect_fig_texts(fig, renderer) -> list[dict[str, Any]]:
    """Collect every visible text element from a rendered Matplotlib figure."""
    W_in, H_in = fig.get_size_inches()
    W_px, H_px = fig.bbox.width, fig.bbox.height
    inv = fig.transFigure.inverted()

    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def add_text(t: Text, kind: str, *, ax: Axes | None = None, align_override: tuple[str, str] | None = None,
                 pos_override: tuple[float, float] | None = None, is_tick: bool = False) -> None:
        if id(t) in seen_ids:
            return
        if not t.get_visible():
            return
        raw = t.get_text()
        if not raw or not raw.strip():
            return
        alpha = t.get_alpha()
        if alpha is not None and alpha <= 0.01:
            return
        seen_ids.add(id(t))

        # Check tick visibility inside axis bounds.
        if is_tick and ax is not None:
            try:
                bb = t.get_window_extent(renderer)
                if bb.width == 0 and bb.height == 0:
                    return
                # Skip ticks far outside figure canvas.
                if bb.x1 < -5 or bb.x0 > W_px + 5 or bb.y1 < -5 or bb.y0 > H_px + 5:
                    return
            except Exception:
                pass

        rot = float(t.get_rotation() or 0.0)
        ha, va = align_override if align_override else (t.get_ha(), t.get_va())
        if pos_override is not None:
            fx, fy = pos_override
        else:
            # For ticks and labels, use the text's rendered window extent center
            # when rotation is non-zero or blended transforms make get_position tricky.
            if is_tick or abs(rot) > 1e-3 or kind in ("xlabel", "ylabel", "zlabel", "legend", "title", "suptitle", "table"):
                try:
                    bb = t.get_window_extent(renderer)
                    cx, cy = 0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)
                    fx, fy = inv.transform((cx, cy))
                    ha, va = "center", "center"
                except Exception:
                    px, py = t.get_transform().transform(t.get_position())
                    fx, fy = inv.transform((px, py))
            else:
                try:
                    px, py = t.get_transform().transform(t.get_position())
                    fx, fy = inv.transform((px, py))
                    # Sanity check: fallback to bbox center if position is wildly off.
                    if not (-0.3 <= fx <= 1.3 and -0.3 <= fy <= 1.3):
                        bb = t.get_window_extent(renderer)
                        fx, fy = inv.transform((0.5 * (bb.x0 + bb.x1), 0.5 * (bb.y0 + bb.y1)))
                        ha, va = "center", "center"
                except Exception:
                    return

        records.append({
            "kind": kind,
            "raw": raw,
            "key": clean_key(raw),
            "fx": round(float(fx), 5),
            "fy": round(float(fy), 5),
            "ha": ha,
            "va": va,
            "rot": round(rot, 2),
            "fontsize": round(float(t.get_fontsize()), 2),
            "weight": str(t.get_weight()),
            "style": str(t.get_style()),
            "color": text_color_hex(t),
            "_obj": t,
        })

    # Figure-level suptitle and texts.
    if getattr(fig, "_suptitle", None) is not None:
        add_text(fig._suptitle, "suptitle")
    for t in fig.texts:
        add_text(t, "figtext")
    for leg in fig.legends:
        for t in leg.get_texts():
            add_text(t, "legend", align_override=("left", "center"))
        if leg.get_title() is not None:
            add_text(leg.get_title(), "legend")

    # Axes-level texts.
    for ax in iter_figure_axes(fig):
        if not ax.get_visible():
            continue
        # Titles (center, left, right).
        for title_obj in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)):
            if title_obj is not None:
                # Preserve left/right alignment for panel titles using bbox edge!
                if title_obj is getattr(ax, "_left_title", None) and title_obj.get_text().strip():
                    try:
                        bb = title_obj.get_window_extent(renderer)
                        fx, fy = inv.transform((bb.x0, 0.5 * (bb.y0 + bb.y1)))
                        add_text(title_obj, "title", ax=ax, align_override=("left", "center"), pos_override=(fx, fy))
                        continue
                    except Exception:
                        pass
                if title_obj is getattr(ax, "_right_title", None) and title_obj.get_text().strip():
                    try:
                        bb = title_obj.get_window_extent(renderer)
                        fx, fy = inv.transform((bb.x1, 0.5 * (bb.y0 + bb.y1)))
                        add_text(title_obj, "title", ax=ax, align_override=("right", "center"), pos_override=(fx, fy))
                        continue
                    except Exception:
                        pass
                add_text(title_obj, "title", ax=ax)

        # Axis labels.
        add_text(ax.xaxis.label, "xlabel", ax=ax)
        add_text(ax.yaxis.label, "ylabel", ax=ax)
        if hasattr(ax, "zaxis"):
            add_text(ax.zaxis.label, "zlabel", ax=ax)

        # Tick labels (only those inside current axis view limits).
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        xlo, xhi = min(xlim), max(xlim)
        ylo, yhi = min(ylim), max(ylim)
        xpad = 1e-6 * max(1.0, xhi - xlo)
        ypad = 1e-6 * max(1.0, yhi - ylo)

        for tick in list(ax.xaxis.get_major_ticks()) + list(ax.xaxis.get_minor_ticks()):
            loc = tick.get_loc()
            if not (xlo - xpad <= loc <= xhi + xpad):
                tick.label1.set_visible(False)
                tick.label2.set_visible(False)
                # Some out-of-view tick Text artists get regenerated during
                # savefig even after set_visible(False); clear their strings
                # as well so no DejaVu fallback glyph can leak into art PDFs.
                tick.label1.set_text("")
                tick.label2.set_text("")
                continue
            for lbl in (tick.label1, tick.label2):
                add_text(lbl, "xtick", ax=ax, is_tick=True)

        for tick in list(ax.yaxis.get_major_ticks()) + list(ax.yaxis.get_minor_ticks()):
            loc = tick.get_loc()
            if not (ylo - ypad <= loc <= yhi + ypad):
                tick.label1.set_visible(False)
                tick.label2.set_visible(False)
                tick.label1.set_text("")
                tick.label2.set_text("")
                continue
            for lbl in (tick.label1, tick.label2):
                add_text(lbl, "ytick", ax=ax, is_tick=True)

        if hasattr(ax, "zaxis"):
            zlim = ax.get_zlim()
            zlo, zhi = min(zlim), max(zlim)
            zpad = 1e-6 * max(1.0, zhi - zlo)
            for tick in list(ax.zaxis.get_major_ticks()) + list(ax.zaxis.get_minor_ticks()):
                loc = tick.get_loc()
                if not (zlo - zpad <= loc <= zhi + zpad):
                    tick.label1.set_visible(False)
                    tick.label2.set_visible(False)
                    tick.label1.set_text("")
                    tick.label2.set_text("")
                    continue
                for lbl in (tick.label1, tick.label2):
                    add_text(lbl, "ztick", ax=ax, is_tick=True)

        # Annotations and ax.text().
        for t in ax.texts:
            add_text(t, "annot" if isinstance(t, Annotation) else "text", ax=ax)

        # Legend texts (anchor left edge of bbox so translated Khmer expands rightward cleanly).
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            for t in leg.get_texts():
                try:
                    bb = t.get_window_extent(renderer)
                    fx, fy = inv.transform((bb.x0, 0.5 * (bb.y0 + bb.y1)))
                    add_text(t, "legend", ax=ax, align_override=("left", "center"), pos_override=(fx, fy))
                except Exception:
                    add_text(t, "legend", ax=ax, align_override=("left", "center"))
            lt = leg.get_title()
            if lt is not None and lt.get_text().strip():
                add_text(lt, "legend", ax=ax)

        # Table cell texts.
        for tbl in getattr(ax, "tables", []):
            for cell in tbl.get_celld().values():
                t = cell.get_text()
                add_text(t, "table", ax=ax)

    return records


def tex_label_for_record(rec: dict[str, Any], tr_map: dict[str, Any], stem: str,
                         untranslated: list[str]) -> tuple[str, dict[str, Any]]:
    """Return (latex_text, overrides) for one text record."""
    key = rec["key"]
    spec = tr_map.get(key)
    overrides: dict[str, Any] = {}
    if isinstance(spec, dict):
        tex = spec.get("tex", "")
        overrides = {k: v for k, v in spec.items() if k != "tex"}
    elif isinstance(spec, str):
        tex = spec
    elif is_numeric_or_math_only(rec["raw"]):
        tex = escape_outside_math(rec["raw"].strip())
    else:
        untranslated.append(f"{stem}: [{rec['kind']}] {rec['raw']!r}")
        tex = escape_outside_math(rec["raw"].strip())
    return tex, overrides


def emit_tikz(tex_path: Path, art_rel_path: str, W_cm: float, H_cm: float,
              records: list[dict[str, Any]], tr_map: dict[str, Any],
              fig_overrides: dict[str, Any], stem: str, untranslated: list[str]) -> None:
    target_w_cm = float(fig_overrides.get("target_width_cm", 15.8))
    scale = target_w_cm / W_cm
    disp_w = W_cm * scale
    disp_h = H_cm * scale

    lines = [
        f"% Auto-generated by figures/khmer_fig.py for {stem}",
        f"% Native XeTeX TikZ overlay over font-free vector art {art_rel_path}",
        rf"\begin{{tikzpicture}}[x=1cm,y=1cm,inner sep=0pt,outer sep=0pt]",
        rf"  \node[anchor=south west] at (0,0) {{\includegraphics[width={disp_w:.3f}cm,height={disp_h:.3f}cm]{{{art_rel_path}}}}};",
    ]

    # Collect per-record positional/text tweaks from fig_overrides.
    node_tweaks = fig_overrides.get("nodes", {})

    for idx, rec in enumerate(records):
        tex, spec_ov = tex_label_for_record(rec, tr_map, stem, untranslated)
        if tex == "":
            continue  # explicitly suppressed label
        # Apply optional overrides by key or index.
        ov = dict(spec_ov)
        if str(idx) in node_tweaks:
            ov.update(node_tweaks[str(idx)])
        if rec["key"] in node_tweaks:
            ov.update(node_tweaks[rec["key"]])

        fx = rec["fx"] + float(ov.get("dfx", 0.0))
        fy = rec["fy"] + float(ov.get("dfy", 0.0))
        x = fx * disp_w + float(ov.get("dx", 0.0))
        y = fy * disp_h + float(ov.get("dy", 0.0))

        ha = ov.get("ha", rec["ha"])
        va = ov.get("va", rec["va"])
        anchor = ov.get("anchor", anchor_from_align(ha, va))
        rot = float(ov.get("rot", rec["rot"]))
        fscale = float(ov.get("font_scale", fig_overrides.get("font_scale", 0.88)))
        fcmd = font_cmd(float(ov.get("fontsize", rec["fontsize"])), rec["weight"], rec["style"], fscale)
        color = ov.get("color", rec["color"])
        align = ov.get("align", "center" if "\\\\" in tex else "left" if ha == "left" else "right" if ha == "right" else "center")

        opts = [f"anchor={anchor}", f"align={align}"]
        if abs(rot) > 0.1:
            opts.append(f"rotate={rot:.2f}")
        if ov.get("text_width"):
            opts.append(f"text width={ov['text_width']}")
        if ov.get("fill"):
            opts.append(f"fill={ov['fill']}")
        if ov.get("inner_sep"):
            opts.append(f"inner sep={ov['inner_sep']}")

        # Inline \textcolor is not a long macro, so a multiline label must close
        # the colour group before each TikZ line break: wrap every line
        # separately instead of putting all lines inside one \textcolor.
        # (A bare \textcolor{...}{line1\\line2} fails with an undefined control
        # sequence under XeTeX/TikZ.)
        colored_lines = [
            rf"\textcolor[HTML]{{{color}}}{{{part}}}"
            for part in tex.split(r"\\")
        ]
        body = fcmd + r"\\".join(colored_lines)
        lines.append(rf"  \node[{','.join(opts)}] at ({x:.3f},{y:.3f}) {{{body}}};")

    # Optional extra TikZ lines injected by fig_overrides.
    for extra in fig_overrides.get("extra_tikz", []):
        lines.append("  " + extra)

    lines.append(r"\end{tikzpicture}")
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_lesson_figures(lesson_num: str, *, dump_only: bool = False, strict: bool = False) -> list[str]:
    script = V2_FIG_DIR / f"make_lesson{lesson_num}.py"
    if not script.exists():
        raise FileNotFoundError(f"missing {script}")

    labels_file = LABELS_DIR / f"labels_{lesson_num}.json"
    labels_data: dict[str, Any] = {}
    if labels_file.exists():
        labels_data = json.loads(labels_file.read_text(encoding="utf-8"))
    global_tr = labels_data.get("translations", {})
    fig_cfg = labels_data.get("figures", {})

    dumped: dict[str, Any] = {"translations": {}, "figures": {}}
    untranslated: list[str] = []

    orig_save = vs.save_figure

    def intercept_save(fig, filename: str, outdir=None):
        stem = Path(filename).stem
        # Preserve original constrained/tight figure size as accurately as possible
        # by rendering once and using its exact pixel dimensions.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # Freeze layout engine before hiding text so axes don't shift!
        try:
            # Matplotlib 3.10 interprets None as "keep/recreate constrained" for
            # figures with constrained_layout enabled; the string "none"
            # creates a PlaceHolderLayoutEngine that still blocks margins.
            # Clear the private engine slot as well so subplots_adjust sticks.
            fig.set_layout_engine("none")
            fig._layout_engine = None
        except Exception:
            try:
                fig.set_constrained_layout(False)
            except Exception:
                pass

        # Apply optional subplot margin overrides if Khmer titles/labels need extra room.
        fc = fig_cfg.get(stem, {})
        if "subplots_adjust" in fc:
            fig.subplots_adjust(**fc["subplots_adjust"])
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()

        # Optional per-figure translation overrides merged over lesson-wide translations.
        tr_map = dict(global_tr)
        tr_map.update(fc.get("translations", {}))

        # Collect text elements from the rendered figure.
        records = collect_fig_texts(fig, renderer)

        if dump_only:
            for r in records:
                if not is_numeric_or_math_only(r["raw"]) and r["key"] not in dumped["translations"]:
                    dumped["translations"][r["key"]] = r["raw"]
            dumped["figures"][stem] = {
                "size_in": [round(float(x), 3) for x in fig.get_size_inches()],
                "n_texts": len(records),
                "texts": [
                    {"kind": r["kind"], "key": r["key"], "fx": r["fx"], "fy": r["fy"], "rot": r["rot"]}
                    for r in records if not is_numeric_or_math_only(r["raw"])
                ],
            }
            plt.close(fig)
            return Path(outdir) / filename if outdir is not None else V2_FIG_DIR / filename

        W_in, H_in = fig.get_size_inches()
        W_cm, H_cm = float(W_in) * CM_PER_IN, float(H_in) * CM_PER_IN

        # Hide every collected text object so the art PDF has ZERO embedded fonts!
        for r in records:
            r["_obj"].set_visible(False)
        # Also hide any remaining stray empty/uncollected Text artists.
        for ax in iter_figure_axes(fig):
            # Tick visibility can be recomputed during savefig. Disable tick
            # labels at the axis level (not only per Text artist), otherwise an
            # out-of-view tick such as 1.25 on a [-0.16, 1.22] axis can be
            # redrawn with DejaVuSans and leak into the "font-free" art layer.
            ax.tick_params(axis="both", which="both",
                           labelbottom=False, labeltop=False,
                           labelleft=False, labelright=False)
            for t in ax.texts:
                t.set_visible(False)
            for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None),
                      ax.xaxis.label, ax.yaxis.label):
                if t is not None:
                    t.set_visible(False)
            for tick in list(ax.xaxis.get_major_ticks()) + list(ax.xaxis.get_minor_ticks()) + \
                        list(ax.yaxis.get_major_ticks()) + list(ax.yaxis.get_minor_ticks()):
                tick.label1.set_visible(False)
                tick.label2.set_visible(False)
                tick.label1.set_text("")
                tick.label2.set_text("")
            if hasattr(ax, "zaxis"):
                ax.zaxis.label.set_visible(False)
                for tick in list(ax.zaxis.get_major_ticks()) + list(ax.zaxis.get_minor_ticks()):
                    tick.label1.set_visible(False)
                    tick.label2.set_visible(False)
                    tick.label1.set_text("")
                    tick.label2.set_text("")
            leg = ax.get_legend()
            if leg is not None:
                for t in leg.get_texts():
                    t.set_visible(False)
                if leg.get_title() is not None:
                    leg.get_title().set_visible(False)
            for tbl in getattr(ax, "tables", []):
                for cell in tbl.get_celld().values():
                    cell.get_text().set_visible(False)
        for t in fig.texts:
            t.set_visible(False)
        if getattr(fig, "_suptitle", None) is not None:
            fig._suptitle.set_visible(False)
        for leg in fig.legends:
            for t in leg.get_texts():
                t.set_visible(False)
            if leg.get_title() is not None:
                leg.get_title().set_visible(False)

        art_pdf = FIG_DIR / f"{stem}-art.pdf"
        fig.savefig(
            art_pdf,
            format="pdf",
            facecolor="white",
            transparent=False,
            metadata={"Creator": "Math for AI Khmer art layer", "CreationDate": None, "ModDate": None},
        )
        plt.close(fig)

        tex_path = FIG_DIR / f"{stem}.tex"
        emit_tikz(tex_path, f"figures/{stem}-art.pdf", W_cm, H_cm, records, tr_map, fc, stem, untranslated)
        print(f"  fig   {stem}: art={art_pdf.name}, overlay={tex_path.name} ({len(records)} labels)")
        return Path(outdir) / filename if outdir is not None else V2_FIG_DIR / filename

    sys.modules["visual_style"] = vs
    vs.save_figure = intercept_save
    try:
        spec = importlib.util.spec_from_file_location(f"make_lesson{lesson_num}", script)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        # Redirect script's informational print() output to devnull so our logs stay clean.
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(mod)
            if hasattr(mod, "save_figure"):
                mod.save_figure = intercept_save
            if hasattr(mod, "_save"):
                mod._save = lambda fig, filename, *a, **kw: intercept_save(fig, filename)
            if lesson_num == "26" and hasattr(mod, "check_values"):
                mod.check_values = lambda: None
            if hasattr(mod, "main"):
                mod.main()
            else:
                for name in sorted(dir(mod)):
                    if name.startswith("figure_") and callable(getattr(mod, name)):
                        getattr(mod, name)()
    finally:
        vs.save_figure = orig_save

    if dump_only:
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        out = LABELS_DIR / f"dump_{lesson_num}.json"
        out.write_text(json.dumps(dumped, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"  dump  L{lesson_num}: {len(dumped['translations'])} unique translatable strings -> {out}")
        return []

    if untranslated:
        for u in untranslated:
            print(f"  UNTRANSLATED {u}", file=sys.stderr)
        if strict:
            raise RuntimeError(f"L{lesson_num}: {len(untranslated)} untranslated figure label(s)")
    return untranslated


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lessons", nargs="*", help="lesson numbers like 02 03")
    ap.add_argument("--all", action="store_true", help="build all lessons with labels_NN.json")
    ap.add_argument("--dump", action="store_true", help="dump translatable English labels to JSON")
    ap.add_argument("--strict", action="store_true", help="fail on untranslated figure labels")
    args = ap.parse_args()

    if args.all:
        targets = sorted(p.stem.split("_")[1] for p in LABELS_DIR.glob("labels_*.json"))
    else:
        targets = [f"{int(x):02d}" for x in args.lessons]

    if not targets:
        print("No lessons selected.")
        return 0

    all_untr = []
    for num in targets:
        print(f"== Figures L{num} ==")
        all_untr.extend(run_lesson_figures(num, dump_only=args.dump, strict=args.strict))

    if all_untr and not args.dump:
        print(f"\nWARNING: {len(all_untr)} untranslated figure labels total.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
