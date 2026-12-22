#!/usr/bin/env python3
"""Generate the combined single-file Khmer v2 book (Math-for-AI-v2-Khmer.tex).

Assembles:
  - Bilingual cover (page 1)
  - Auto-generated clickable Contents with global page numbers (pages 2--3 or 1 page for subsets)
  - Orientation 00 (orientation-00-khmer.tex)
  - All discovered Khmer lessons in numerical order (lesson-NN-khmer.tex)
  - Expanded bilingual glossary (glossary-khmer-en.tex)

Features:
  - Uses lesson-v2-khmer.sty with [book] (Google Sans Script=Khmer + Latin Modern Math)
  - Global page numbering: X / LastPage
  - Hierarchical PDF bookmarks: Contents, Orientation 00, Parts I--VII, Lessons, sections, Glossary
  - Namespaced labels/refs and hyperref anchors per component (zero collisions)
  - Scoped local preambles inside \\begingroup ... \\endgroup
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

KHMER_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = KHMER_DIR / "Math-for-AI-v2-Khmer.tex"

PARTS = [
    ("I", "Linear Algebra", "ពិជគណិតលីនេអ៊ែរ", 1, 6),
    ("II", "Calculus", "គណិតវិភាគ", 7, 11),
    ("III", "Probability", "ប្រូបាប៊ីលីតេ", 12, 18),
    ("IV", "Optimisation", "អុបទីម៉ាស្យុង", 19, 22),
    ("V", "Supporting Topics", "ប្រធានបទគាំទ្រ", 23, 24),
    ("VI", "Integration and Practice", "ការរួមបញ្ចូល និងការអនុវត្ត", 25, 26),
    ("VII", "Applied Machine Learning", "Machine Learning អនុវត្ត", 27, 31),
]

CONCEPT_RE = re.compile(r"\\concept\{(\d{2})\}\{([^{}]*)\}\{([^{}]*)\}")
LABEL_REF_RE = re.compile(
    r"\\(label|ref|eqref|pageref|autoref|cref|Cref|nameref)\{([^{}]+)\}"
)
DECLARE_OP_RE = re.compile(
    r"\\DeclareMathOperator(\*?)\{(\\[A-Za-z@]+)\}\{(.*)\}"
)
TIKZLIB_RE = re.compile(r"\\usetikzlibrary\{([^}]+)\}")
PKG_RE = re.compile(r"\\usepackage(?:\[([^\]]*)\])?\{([^}]+)\}")


def split_comment(line: str) -> tuple[str, str]:
    for i, ch in enumerate(line):
        if ch != "%":
            continue
        slashes = 0
        j = i - 1
        while j >= 0 and line[j] == "\\":
            slashes += 1
            j -= 1
        if slashes % 2 == 0:
            return line[:i], line[i:]
    return line, ""


def apply_uncommented(text: str, fn) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        code, comment = split_comment(line)
        out.append(fn(code))
        out.append(comment)
    return "".join(out)


def parse_component(path: Path, prefix: str, *, require_concept: bool = False):
    raw = path.read_text(encoding="utf-8")
    if raw.count("\\begin{document}") != 1 or raw.count("\\end{document}") != 1:
        raise RuntimeError(f"{path.name}: expected exactly one document environment")
    preamble, rest = raw.split("\\begin{document}", 1)
    body, _tail = rest.rsplit("\\end{document}", 1)

    extra_tikz: list[str] = []
    extra_pkgs: list[tuple[str, str]] = []
    local_preamble: list[str] = []

    for line in preamble.splitlines():
        st = line.strip()
        if not st or st.startswith("%"):
            continue
        if st.startswith("\\documentclass"):
            continue
        m_pkg = PKG_RE.fullmatch(st)
        if m_pkg:
            opts, names = m_pkg.group(1) or "", m_pkg.group(2)
            for name in [n.strip() for n in names.split(",")]:
                if name in {"lesson-v2-khmer", "tabularx", "longtable", "amsmath",
                            "mathtools", "graphicx", "float", "xcolor", "tikz",
                            "booktabs", "array", "enumitem", "multicol", "tcolorbox",
                            "titlesec", "fancyhdr", "caption", "hyperref", "geometry"}:
                    continue
                extra_pkgs.append((opts, name))
            continue
        m_tk = TIKZLIB_RE.fullmatch(st)
        if m_tk:
            for lib in [x.strip() for x in m_tk.group(1).split(",") if x.strip()]:
                extra_tikz.append(lib)
            continue
        if re.fullmatch(r"\\renewcommand\{\\thelesson\}\{[^}]*\}", st):
            continue
        if re.fullmatch(r"\\renewcommand\{\\khmerfooter\}\{.*\}", st):
            continue
        if st.startswith("\\newcolumntype{L}") or st.startswith("\\newcolumntype{C}"):
            continue
        m_op = DECLARE_OP_RE.fullmatch(st)
        if m_op:
            star, name, txt = m_op.groups()
            local_preamble.append(f"\\newcommand{{{name}}}{{\\operatorname{star}{{{txt}}}}}")
            continue
        local_preamble.append(st)

    # Drop \pilotkicker from individual components in the unified book.
    body_uncommented = apply_uncommented(body, lambda c: c)
    labels = re.findall(r"\\label\{([^{}]+)\}", body_uncommented)
    if len(labels) != len(set(labels)):
        dupes = sorted({l for l in labels if labels.count(l) > 1})
        raise RuntimeError(f"{path.name}: duplicate labels: {dupes}")
    label_set = set(labels)

    def rewrite(code: str) -> str:
        def repl(m: re.Match[str]) -> str:
            cmd, tgt = m.group(1), m.group(2).strip()
            if cmd == "label":
                return f"\\label{{{prefix}{tgt}}}"
            if tgt not in label_set:
                raise RuntimeError(f"{path.name}: unresolved \\{cmd}{{{tgt}}}")
            return f"\\{cmd}{{{prefix}{tgt}}}"
        code = LABEL_REF_RE.sub(repl, code)
        code = re.sub(r"\\pilotkicker\b", "", code)
        return code

    ns_body = apply_uncommented(body, rewrite).strip()

    title = subtitle = ""
    if require_concept:
        mc = CONCEPT_RE.search(ns_body)
        if not mc:
            raise RuntimeError(f"{path.name}: missing \\concept{{NN}}{{title}}{{subtitle}}")
        title, subtitle = mc.group(2).strip(), mc.group(3).strip()

    return {
        "path": path,
        "title": title,
        "subtitle": subtitle,
        "local_preamble": local_preamble,
        "body": ns_body,
        "extra_tikz": extra_tikz,
        "extra_pkgs": extra_pkgs,
        "n_labels": len(labels),
    }


def reset_counters_tex(hprefix: str) -> list[str]:
    lines = []
    for c in ("section", "subsection", "subsubsection", "paragraph", "subparagraph",
              "equation", "figure", "table", "footnote", "mpfootnote", "Hfootnote", "Item"):
        lines.append(rf"\setcounter{{{c}}}{{0}}")
    lines.append(rf"\renewcommand{{\theHsection}}{{{hprefix}.\arabic{{section}}}}")
    lines.append(rf"\renewcommand{{\theHsubsection}}{{{hprefix}.\arabic{{section}}.\arabic{{subsection}}}}")
    lines.append(rf"\renewcommand{{\theHsubsubsection}}{{{hprefix}.\arabic{{section}}.\arabic{{subsection}}.\arabic{{subsubsection}}}}")
    lines.append(rf"\renewcommand{{\theHfigure}}{{{hprefix}.fig.\arabic{{figure}}}}")
    lines.append(rf"\renewcommand{{\theHtable}}{{{hprefix}.tab.\arabic{{table}}}}")
    lines.append(rf"\renewcommand{{\theHequation}}{{{hprefix}.eq.\arabic{{equation}}}}")
    lines.append(rf"\renewcommand{{\theHHfootnote}}{{{hprefix}.fn.\arabic{{Hfootnote}}}}")
    lines.append(rf"\renewcommand{{\theHmpfootnote}}{{{hprefix}.mfn.\arabic{{mpfootnote}}}}")
    lines.append(rf"\renewcommand{{\theHItem}}{{{hprefix}.item.\arabic{{Item}}}}")
    return lines


def build_cover(lesson_count: int, total_terms: int) -> str:
    return rf"""% ===========================================================================
% PAGE 1 -- BILINGUAL COVER
% ===========================================================================
\thispagestyle{{empty}}
\begin{{tikzpicture}}[remember picture, overlay]
  \fill[navy] (current page.north west) rectangle ([yshift=-14.2cm]current page.north east);
  \fill[steel!65, opacity=0.28]
    ([xshift=18.2cm,yshift=-2.1cm]current page.north west) circle (4.4cm);
  \fill[cellblue!40, opacity=0.20]
    ([xshift=13.0cm,yshift=-0.4cm]current page.north west) circle (1.9cm);
  \fill[cellteal] ([yshift=-14.2cm]current page.north west)
    rectangle ([yshift=-14.36cm]current page.north east);

  % Tensor-slice motif on the right
  \begin{{scope}}[shift={{([xshift=-5.6cm,yshift=-5.0cm]current page.north east)}},rotate=-8]
    \foreach \k in {{3,2,1,0}} {{
      \fill[white, opacity=0.032] (0.28*\k,0.28*\k) rectangle ++(4.4,4.4);
      \draw[white, opacity=0.24, rounded corners=8pt, line width=0.6pt]
        (0.28*\k,0.28*\k) rectangle ++(4.4,4.4);
    }}
    \foreach \k in {{0,...,3}} {{
      \draw[white, opacity=0.09, line width=0.35pt]
        (0.28*\k+0.88,0.28*\k) -- (0.28*\k+0.88,0.28*\k+4.4);
      \draw[white, opacity=0.09, line width=0.35pt]
        (0.28*\k,0.28*\k+0.88) -- (0.28*\k+4.4,0.28*\k+0.88);
    }}
  \end{{scope}}

  \node[anchor=north west, text width=12.4cm, align=left, inner sep=0, text=white]
    at ([xshift=2.5cm,yshift=-2.1cm]current page.north west) {{%
      {{\fontsize{{9.5}}{{12}}\selectfont\bfseries\color{{cellteal}} MATH FOR AI \textperiodcentered\ LESSON SHEETS v2 \textperiodcentered\ KHMER EDITION}}\\[0.75em]
      {{\fontsize{{40}}{{55}}\selectfont\bfseries មូលដ្ឋាន\\គណិតវិទ្យា\\សម្រាប់ AI}}\\[0.85em]
      {{\color{{cellteal}}\rule{{3.4cm}}{{1.3pt}}}}\\[0.75em]
      {{\fontsize{{20}}{{26}}\selectfont Math for AI --- The Visual Path}}\\[0.45em]
      {{\fontsize{{12.5}}{{17}}\selectfont\color{{cellteal}} កំណែពេញលេញជាភាសាខ្មែរ \textperiodcentered\ {lesson_count} មេរៀន}}\\[0.8em]
      {{\fontsize{{9.5}}{{12}}\selectfont\bfseries DRAFT FOR REVIEW}}\quad
      {{\fontsize{{9.5}}{{12}}\selectfont\color{{cellteal}} \textperiodcentered\ សេចក្តីព្រាងសម្រាប់ពិនិត្យ}}
  }};

  % Summary card
  \fill[softblue, rounded corners=6pt]
    ([xshift=2.5cm,yshift=-15.55cm]current page.north west)
    rectangle ([xshift=18.5cm,yshift=-19.85cm]current page.north west);
  \draw[linegray!45, line width=0.5pt, rounded corners=6pt]
    ([xshift=2.5cm,yshift=-15.55cm]current page.north west)
    rectangle ([xshift=18.5cm,yshift=-19.85cm]current page.north west);
  \node[anchor=north west, text=navy, inner sep=0]
    at ([xshift=3.15cm,yshift=-16.30cm]current page.north west)
    {{\fontsize{{38}}{{42}}\selectfont\bfseries {lesson_count} មេរៀន}};
  \node[anchor=north west, text=steel, inner sep=0]
    at ([xshift=3.20cm,yshift=-18.08cm]current page.north west)
    {{\fontsize{{10}}{{13}}\selectfont Orientation 00 \textperiodcentered\ {lesson_count} មេរៀនពេញ \textperiodcentered\ បញ្ជីពាក្យ {total_terms} ពាក្យ}};
  \draw[linegray!60, line width=0.5pt]
    ([xshift=10.65cm,yshift=-16.15cm]current page.north west) --
    ([xshift=10.65cm,yshift=-19.25cm]current page.north west);
  \node[anchor=north west, text=notegray, align=left, text width=6.6cm, inner sep=0]
    at ([xshift=11.30cm,yshift=-16.28cm]current page.north west)
    {{\fontsize{{9.8}}{{14.5}}\selectfont
      សៀវភៅតែមួយក្បាលដែលរួមបញ្ចូល Orientation 00 មេរៀនទី 01--{lesson_count:02d} ពេញលេញ
      រូបភាព vector ជាភាសាខ្មែរ លំហាត់ និងដំណោះស្រាយទាំង 7 ព្រមទាំងបញ្ជីពាក្យបច្ចេកទេសខ្មែរ--អង់គ្លេស។}};

  % Seven parts at a glance
  \node[anchor=north west, text=steel, inner sep=0]
    at ([xshift=2.5cm,yshift=-20.95cm]current page.north west)
    {{\fontsize{{10}}{{12}}\selectfont\bfseries ផ្នែកទាំងប្រាំពីរ \textperiodcentered\ SEVEN PARTS}};
  \node[anchor=north west, text width=7.55cm, align=left, inner sep=0]
    at ([xshift=2.60cm,yshift=-21.95cm]current page.north west)
    {{\fontsize{{10.6}}{{15}}\selectfont
      \textcolor{{steel}}{{\bfseries I}}\hspace{{0.6em}}\textcolor{{navy}}{{ពិជគណិតលីនេអ៊ែរ (01--06)}}\\[0.28em]
      \textcolor{{steel}}{{\bfseries II}}\hspace{{0.6em}}\textcolor{{navy}}{{គណិតវិភាគ (07--11)}}\\[0.28em]
      \textcolor{{steel}}{{\bfseries III}}\hspace{{0.6em}}\textcolor{{navy}}{{ប្រូបាប៊ីលីតេ (12--18)}}\\[0.28em]
      \textcolor{{steel}}{{\bfseries IV}}\hspace{{0.6em}}\textcolor{{navy}}{{អុបទីម៉ាស្យុង (19--22)}}}};
  \node[anchor=north west, text width=7.55cm, align=left, inner sep=0]
    at ([xshift=10.60cm,yshift=-21.95cm]current page.north west)
    {{\fontsize{{10.6}}{{15}}\selectfont
      \textcolor{{steel}}{{\bfseries V}}\hspace{{0.6em}}\textcolor{{navy}}{{ប្រធានបទគាំទ្រ (23--24)}}\\[0.28em]
      \textcolor{{steel}}{{\bfseries VI}}\hspace{{0.6em}}\textcolor{{navy}}{{ការរួមបញ្ចូល និងការអនុវត្ត (25--26)}}\\[0.28em]
      \textcolor{{steel}}{{\bfseries VII}}\hspace{{0.6em}}\textcolor{{navy}}{{Machine Learning អនុវត្ត (27--31)}}}};

  % Draft notice & footer
  \draw[linegray!60, line width=0.5pt]
    ([xshift=2.5cm,yshift=-25.50cm]current page.north west) --
    ([xshift=18.5cm,yshift=-25.50cm]current page.north west);
  \node[anchor=north west, text width=16.0cm, align=left, inner sep=0]
    at ([xshift=2.5cm,yshift=-25.78cm]current page.north west) {{%
      {{\color{{notegray}}\small Math for AI v2 \textperiodcentered\ Khmer Edition (Draft — pending independent native Khmer review)}}\hfill
      {{\color{{steel}}\small\bfseries 2026}}\\[0.30em]
      {{\color{{linegray}}\small Google Sans (OFL, Script=Khmer) \textperiodcentered\ XeTeX/Tectonic \textperiodcentered\ Math in Latin Modern Math}}
  }};
\end{{tikzpicture}}
\null
\clearpage
"""


def build_toc(lessons: list[dict], has_ori: bool, has_gl: bool) -> str:
    by_num = {l["n"]: l for l in lessons}
    split_after_iii = any(l["n"] >= 19 for l in lessons)
    lines = [
        r"% ===========================================================================",
        r"% CLICKABLE CONTENTS -- computed automatically with \pageref",
        r"% ===========================================================================",
        r"\renewcommand{\khmerfooter}{Math for AI v2 \textperiodcentered\ មាតិកា (Contents)}",
        r"\thispagestyle{fancy}",
        r"\pdfbookmark[0]{Contents — មាតិកា}{contents}",
        r"\noindent{\color{steel}\small\bfseries MATH FOR AI v2 \enspace\textperiodcentered\enspace KHMER EDITION}\par",
        r"\vspace{0.3em}",
        r"{\color{navy}\fontsize{28}{34}\selectfont\bfseries មាតិកា \enspace{\Large\color{steel}Contents}}\par",
        r"\vspace{0.25em}",
        r"{\color{linegray}\hrule height 0.6pt}\par",
        r"\vspace{0.35em}",
        r"\noindent{\color{notegray}\small ចុចលើចំណងជើងមេរៀន ឬលេខទំព័រដើម្បីលោតទៅទីតាំងផ្ទាល់។ PDF bookmarks ឆ្លុះបញ្ចាំងរចនាសម្ព័ន្ធដូចគ្នា។}\par",
        r"\vspace{0.25em}",
    ]
    if has_ori:
        lines.append(r"\tocspecial{00}{Orientation 00៖ មគ្គុទ្ទេសក៍សម្រាប់ការសិក្សា}{ori:start}")
    for roman, en_title, km_title, first, last in PARTS:
        included = [n for n in range(first, last + 1) if n in by_num]
        if not included:
            continue
        lines.append(rf"\tocpart{{Part {roman}}}{{{en_title} \textperiodcentered\ {km_title}}}{{lesson:{included[0]:02d}}}")
        for n in included:
            l = by_num[n]
            safe_title = l["title"].replace("{", "").replace("}", "")
            lines.append(rf"\toclesson{{{n:02d}}}{{{l['title']}}}")
        if roman == "III" and split_after_iii:
            lines.extend([
                r"\clearpage",
                r"\noindent{\color{navy}\LARGE\bfseries មាតិកា}\enspace{\color{notegray}\small (បន្ត / continued)}\par",
                r"\vspace{0.22em}",
                r"{\color{linegray}\hrule height 0.5pt}\par",
                r"\vspace{0.30em}",
            ])
    if has_gl:
        lines.append(r"\vspace{0.35em}")
        lines.append(r"\tocspecial{G}{បញ្ជីពាក្យបច្ចេកទេសខ្មែរ--អង់គ្លេស (Glossary)}{gl:start}")

    first_lesson = min(by_num) if by_num else 1
    lines.extend([
        r"\vfill",
        r"\begin{keybox}[colback=softblue!75, top=7pt, bottom=7pt]",
        rf"\textbf{{\color{{navy}}សេចក្តីណែនាំអំពីការប្រើប្រាស់។}} ឯកសារនេះប្រើលេខទំព័ររួមតែមួយ ({{\pageref{{LastPage}}}} ទំព័រសរុប)៖ "
        rf"ក្របនៅទំព័រ 1, មាតិកានៅទំព័រ 2, ហើយមេរៀនទី {first_lesson:02d} ចាប់ផ្តើមនៅទំព័រ \pageref{{lesson:{first_lesson:02d}}}។ "
        r"ចំណាំ៖ អត្ថបទភាសាខ្មែរនេះជាសេចក្តីព្រាងសម្រាប់ពិនិត្យ និងត្រូវការការពិនិត្យផ្ទៀងផ្ទាត់ឯករាជ្យដោយអ្នកជំនាញគណិតវិទ្យាជាភាសាខ្មែរ។",
        r"\end{keybox}",
    ])
    return "\n".join(lines)


def count_glossary_terms(gl_path: Path) -> int:
    if not gl_path.exists():
        return 0
    txt = gl_path.read_text(encoding="utf-8")
    # Count rows inside longtable bodies that look like "term & ... \\"
    count = 0
    in_tbl = False
    after_endlastfoot = False
    for line in txt.splitlines():
        st = line.strip()
        if "\\begin{longtable}" in st:
            in_tbl = True
            after_endlastfoot = False
        elif "\\end{longtable}" in st:
            in_tbl = False
            after_endlastfoot = False
        elif in_tbl and "\\endlastfoot" in st:
            after_endlastfoot = True
        elif in_tbl and after_endlastfoot and "&" in st and "\\\\" in st and not st.startswith("%"):
            count += 1
    return count


def build_book(lesson_nums: list[int], out_path: Path) -> None:
    ori_path = KHMER_DIR / "orientation-00-khmer.tex"
    gl_path = KHMER_DIR / "glossary-khmer-en.tex"

    ori = parse_component(ori_path, "ori:", require_concept=False) if ori_path.exists() else None
    gl = parse_component(gl_path, "gl:", require_concept=False) if gl_path.exists() else None

    lessons = []
    for n in lesson_nums:
        p = KHMER_DIR / f"lesson-{n:02d}-khmer.tex"
        comp = parse_component(p, f"L{n:02d}:", require_concept=True)
        comp["n"] = n
        lessons.append(comp)

    # Hoist extra TikZ libraries and non-core packages once into master preamble.
    all_comps = ([ori] if ori else []) + lessons + ([gl] if gl else [])
    tikz_libs: list[str] = []
    extra_pkgs: list[tuple[str, str]] = []
    for comp in all_comps:
        for lib in comp["extra_tikz"]:
            if lib not in tikz_libs and lib not in {"arrows.meta", "positioning", "calc", "fit", "backgrounds"}:
                tikz_libs.append(lib)
        for pkg in comp["extra_pkgs"]:
            if pkg not in extra_pkgs:
                extra_pkgs.append(pkg)

    pkg_lines = [rf"\usepackage[{o}]{{{n}}}" if o else rf"\usepackage{{{n}}}" for o, n in extra_pkgs]
    tikz_line = rf"\usetikzlibrary{{{','.join(tikz_libs)}}}" if tikz_libs else ""
    total_terms = count_glossary_terms(gl_path)

    parts_out = [
        "% Auto-generated by make_khmer_book.py -- do not edit by hand.",
        r"\documentclass[11pt]{article}",
        r"\usepackage[book]{lesson-v2-khmer}",
        *pkg_lines,
        tikz_line,
        r"\hypersetup{",
        r"  pdftitle={Math for AI v2 — Khmer Edition},",
        r"  pdfsubject={Orientation 00, Lessons 01-31, and Khmer-English Glossary (Draft for Review)},",
        r"  pdfkeywords={Math for AI, Khmer, tensors, linear algebra, calculus, probability, optimisation, transformers},",
        r"  pdflang={km}",
        r"}",
        r"\makeatletter",
        r"\AtBeginDocument{\def\toclevel@section{2}\def\toclevel@subsection{3}}",
        r"\makeatother",
        r"\fancyfoot[R]{\footnotesize\color{notegray}\thepage\ / \pageref{LastPage}}",
        r"\newcommand{\toclesson}[2]{%",
        r"  \par\noindent",
        r"  \hyperref[lesson:#1]{\makebox[2.2em][l]{\color{steel}\bfseries #1}\textbf{\color{navy}#2}}%",
        r"  \hspace{0.35em}{\color{linegray}\leaders\hbox to 0.5em{\hss.\hss}\hfill}\hspace{0.35em}%",
        r"  {\color{steel}\bfseries\pageref{lesson:#1}}%",
        r"  \par\vspace{0.12em}%",
        r"}",
        r"\newcommand{\tocspecial}[3]{%",
        r"  \par\noindent",
        r"  \hyperref[#3]{\makebox[2.2em][l]{\color{steel}\bfseries #1}\textbf{\color{navy}#2}}%",
        r"  \hspace{0.35em}{\color{linegray}\leaders\hbox to 0.5em{\hss.\hss}\hfill}\hspace{0.35em}%",
        r"  {\color{steel}\bfseries\pageref{#3}}%",
        r"  \par\vspace{0.18em}%",
        r"}",
        r"\newcommand{\tocpart}[3]{%",
        r"  \par\vspace{0.42em}\noindent",
        r"  {\color{navy}\rule[-0.16em]{0.23em}{0.96em}}\hspace{0.55em}%",
        r"  \hyperref[#3]{\textbf{\color{navy}#1}\enspace{\color{steel}#2}}\par",
        r"  \vspace{0.12em}%",
        r"}",
        r"\begin{document}",
        build_cover(len(lessons), total_terms),
        build_toc(lessons, ori is not None, gl is not None),
    ]

    if ori:
        parts_out.extend([
            r"\clearpage",
            r"\begingroup",
            r"\renewcommand{\thelesson}{00}",
            r"\renewcommand{\khmerfooter}{Math for AI v2 \textperiodcentered\ Orientation 00}",
            *reset_counters_tex("ORI"),
            *ori["local_preamble"],
            r"\normalsize",
            r"\pdfbookmark[0]{Orientation 00 — មគ្គុទ្ទេសក៍សម្រាប់ការសិក្សា}{ori.00}",
            r"\phantomsection",
            r"\label{ori:start}",
            ori["body"],
            r"\clearpage",
            r"\endgroup",
        ])

    for comp in lessons:
        n = comp["n"]
        nn = f"{n:02d}"
        part_start = None
        for roman, en_title, km_title, first, _last in PARTS:
            if n == first:
                part_start = (roman, en_title, km_title)
                break
        parts_out.append(r"\clearpage")
        if part_start:
            roman, en_title, km_title = part_start
            parts_out.append(rf"\pdfbookmark[0]{{Part {roman}: {en_title} — {km_title}}}{{part.{roman}}}")
        parts_out.extend([
            r"\begingroup",
            rf"\renewcommand{{\thelesson}}{{{nn}}}",
            rf"\renewcommand{{\khmerfooter}}{{Math for AI v2 \textperiodcentered\ មេរៀន {nn}}}",
            *reset_counters_tex(f"L{nn}"),
            *comp["local_preamble"],
            r"\normalsize",
            rf"\pdfbookmark[1]{{Lesson {nn}: {comp['title']}}}{{lesson.{nn}}}",
            r"\phantomsection",
            rf"\label{{lesson:{nn}}}",
            comp["body"],
            r"\clearpage",
            r"\endgroup",
        ])

    if gl:
        parts_out.extend([
            r"\clearpage",
            r"\begingroup",
            r"\renewcommand{\khmerfooter}{Math for AI v2 \textperiodcentered\ បញ្ជីពាក្យបច្ចេកទេស (Glossary)}",
            *reset_counters_tex("GL"),
            *gl["local_preamble"],
            r"\normalsize",
            r"\pdfbookmark[0]{Glossary — បញ្ជីពាក្យបច្ចេកទេស}{gl.00}",
            r"\phantomsection",
            r"\label{gl:start}",
            gl["body"],
            r"\clearpage",
            r"\endgroup",
        ])

    parts_out.append(r"\end{document}")
    out_path.write_text("\n".join(parts_out) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.name}: {len(lessons)} lessons, {total_terms} glossary terms")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help="comma-separated subset of lesson numbers")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    if args.only:
        nums = sorted({int(x.strip()) for x in args.only.split(",") if x.strip()})
    else:
        nums = sorted(
            int(re.search(r"lesson-(\d{2})-khmer\.tex$", p.name).group(1))
            for p in KHMER_DIR.glob("lesson-[0-9][0-9]-khmer.tex")
        )
    if not nums:
        print("error: no lesson-NN-khmer.tex found", file=sys.stderr)
        return 1
    build_book(nums, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
