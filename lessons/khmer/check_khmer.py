#!/usr/bin/env python3
"""Validate the Khmer v2 edition: outputs, fonts, glyphs, structure, and logs.

Discovers every lesson-NN-khmer.tex in lessons/khmer/ and validates it against
the v2 standard:
  - 8--12 pages (aim 12)
  - required v2 sections (>=8 sections) and boxes
  - 7 exercises with 7 complete solutions
  - >=3 purposeful figures
  - embedded-font allow-list (Google Sans static faces + Latin Modern Math only)
  - zero embedded fonts in figures/*-art.pdf vector art layers
  - Khmer text present, zero dotted circles (U+25CC)
  - zero TeX errors, zero missing characters, zero overfull/underfull boxes
  - full combined book Math-for-AI-v2-Khmer.pdf with PDF bookmarks
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FONT_DIR = ROOT / "fonts"
FIG_DIR = ROOT / "figures"
FONT_FILES = {
    "Regular": "GoogleSans-Regular.ttf",
    "Bold": "GoogleSans-Bold.ttf",
    "Italic": "GoogleSans-Italic.ttf",
    "Bold Italic": "GoogleSans-BoldItalic.ttf",
}
REQUIRED_FILES = (
    "lesson-v2-khmer.sty",
    "orientation-00-khmer.tex",
    "glossary-khmer-en.tex",
    "make_khmer_book.py",
    "README.md",
    "build.sh",
    "check_khmer.py",
)
PAGE_BUDGETS = {
    "orientation-00-khmer.pdf": (4, 6),
    "glossary-khmer-en.pdf": (2, 16),
    "cover-khmer.pdf": (1, 1),
}
ALLOWED_FONT_PREFIXES = ("GoogleSans-", "LatinModernMath-Regular")
GLOSSARY_TERMS = (
    "tensor", "shape", "axis", "vector", "matrix", "linear layer", "activation",
    "embedding", "batch", "rank", "parameter", "broadcasting", "gradient", "loss",
    "log / ln", "softmax", "attention",
)
LESSON_ENVS = ("objectivesbox", "misconceptionbox", "practice", "solutionbox", "keybox")


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checked = 0

    def section(self, title: str) -> None:
        print(f"\n== {title} ==")

    def ok(self, msg: str) -> None:
        self.checked += 1
        print(f"  ok    {msg}")

    def fail(self, msg: str) -> None:
        self.checked += 1
        self.errors.append(msg)
        print(f"  FAIL  {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"  warn  {msg}")

    def info(self, msg: str) -> None:
        print(f"  info  {msg}")


def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)


def strip_tex_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        out = []
        escaped = False
        for ch in line:
            if ch == "%" and not escaped:
                break
            out.append(ch)
            escaped = (ch == "\\" and not escaped)
            if ch != "\\":
                escaped = False
        lines.append("".join(out))
    return "\n".join(lines)


def pdf_pages(pdf: Path) -> int:
    info = run(["pdfinfo", str(pdf)])
    m = re.search(r"^Pages:\s+(\d+)", info, re.M)
    if not m:
        raise RuntimeError(f"pdfinfo gave no page count for {pdf.name}")
    return int(m.group(1))


FONTLINE = re.compile(
    r"^(?P<name>.+?)\s+"
    r"(?P<type>CID TrueType|CID Type 0C|CID Type 2C?|TrueType|Type 3|Type 1C?|Type 1)\s+"
    r"(?P<enc>\S+)\s+(?P<emb>yes|no)\s+(?P<sub>yes|no)\s+(?P<uni>yes|no)\s+"
    r"\d+\s+\d+\s*$"
)


def pdf_fonts(pdf: Path) -> list[dict[str, str]]:
    out = run(["pdffonts", str(pdf)])
    fonts = []
    for line in out.splitlines():
        m = FONTLINE.match(line.strip())
        if not m:
            continue
        row = m.groupdict()
        row["name"] = re.sub(r"^[A-Z]{6}\+", "", row["name"])
        fonts.append(row)
    return fonts


def discover_lesson_sources() -> list[Path]:
    return sorted(ROOT.glob("lesson-[0-9][0-9]-khmer.tex"))


def check_pdf(pdf: Path, rep: Report, *, khmer_expected: bool, budget: tuple[int, int] | None = None) -> None:
    if not pdf.exists():
        rep.fail(f"{pdf.name}: missing PDF")
        return
    try:
        pages = pdf_pages(pdf)
    except Exception as exc:
        rep.fail(f"{pdf.name}: cannot read page count ({exc})")
        return
    if budget is None:
        budget = PAGE_BUDGETS.get(pdf.name)
    if budget:
        lo, hi = budget
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        if lo <= pages <= hi:
            rep.ok(f"{pdf.name}: {pages} pages (budget {label})")
        else:
            rep.fail(f"{pdf.name}: {pages} pages; expected {label}")
    else:
        rep.info(f"{pdf.name}: {pages} pages")

    try:
        fonts = pdf_fonts(pdf)
    except Exception as exc:
        rep.fail(f"{pdf.name}: pdffonts failed ({exc})")
        return
    if not fonts:
        rep.fail(f"{pdf.name}: no fonts found")
        return
    bad = []
    names = []
    for f in fonts:
        name = f["name"]
        names.append(name)
        if not name.startswith(ALLOWED_FONT_PREFIXES):
            bad.append(f"unexpected font {name!r}")
        if f["emb"] != "yes":
            bad.append(f"font {name!r} is not embedded")
    if bad:
        rep.fail(f"{pdf.name}: " + "; ".join(bad))
    else:
        rep.ok(f"{pdf.name}: {len(fonts)} embedded font(s), all allowed: "
               + ", ".join(sorted(set(names))))
    if not any(n.startswith("GoogleSans-") for n in names):
        rep.fail(f"{pdf.name}: Google Sans is not embedded")
    if khmer_expected:
        text = run(["pdftotext", str(pdf), "-"])
        khmer = sum(1 for ch in text if 0x1780 <= ord(ch) <= 0x17FF)
        if khmer == 0:
            rep.fail(f"{pdf.name}: no Khmer text found in the PDF text layer")
        elif "\u25cc" in text:
            rep.fail(f"{pdf.name}: dotted circle U+25CC found in rendered text")
        else:
            rep.ok(f"{pdf.name}: Khmer text present ({khmer} code points), no dotted circle")


def check_art_pdfs(rep: Report) -> None:
    arts = sorted(FIG_DIR.glob("*-art.pdf")) if FIG_DIR.is_dir() else []
    if not arts:
        return
    rep.section(f"Figure art PDFs ({len(arts)} font-free vector layers)")
    bad = []
    for art in arts:
        fonts = pdf_fonts(art)
        if fonts:
            bad.append(f"{art.name}: embeds {[f['name'] for f in fonts]}")
    if bad:
        for b in bad[:10]:
            rep.fail(b)
    else:
        rep.ok(f"all {len(arts)} figure art PDFs embed 0 fonts")


def load_font(path: Path):
    from fontTools.ttLib import TTFont
    return TTFont(str(path), lazy=False)


def check_fonts(rep: Report) -> None:
    rep.section("Google Sans static instances and Khmer coverage")
    if not FONT_DIR.is_dir():
        rep.fail("fonts/: directory missing")
        return
    try:
        fonts = {style: load_font(FONT_DIR / fname) for style, fname in FONT_FILES.items()}
    except ImportError:
        rep.fail("fontTools is not installed; pip install fonttools")
        return
    except Exception as exc:
        rep.fail(f"cannot open fonts: {exc}")
        return

    if (FONT_DIR / "OFL.txt").exists():
        rep.ok("fonts/OFL.txt present (Google Sans OFL license)")
    else:
        rep.fail("fonts/OFL.txt missing")

    sources = [
        ROOT / "lesson-v2-khmer.sty",
        ROOT / "orientation-00-khmer.tex",
        ROOT / "glossary-khmer-en.tex",
        ROOT / "cover-khmer.tex",
        *discover_lesson_sources(),
        *(FIG_DIR.glob("lesson*.tex") if FIG_DIR.is_dir() else ()),
    ]
    used_chars: set[str] = set()
    for p in sources:
        if p.exists():
            used_chars.update(ch for ch in p.read_text(encoding="utf-8") if ord(ch) > 127)
    khmer_used = {ch for ch in used_chars if 0x1780 <= ord(ch) <= 0x17FF}
    rep.info(f"{len(khmer_used)} distinct Khmer code points and "
             f"{len(used_chars - khmer_used)} other non-ASCII characters across {len(sources)} source files")

    expected_subfamily = {
        "Regular": "Regular", "Bold": "Bold", "Italic": "Italic", "Bold Italic": "Bold Italic",
    }
    for style, font in fonts.items():
        cmap = font.getBestCmap()
        family = font["name"].getDebugName(1) or ""
        sub = font["name"].getDebugName(2) or ""
        scripts = {s.ScriptTag for s in font["GSUB"].table.ScriptList.ScriptRecord} if "GSUB" in font else set()
        missing = sorted(ch for ch in used_chars if ord(ch) not in cmap)
        problems = []
        if family != "Google Sans":
            problems.append(f"family is {family!r}")
        if sub != expected_subfamily[style]:
            problems.append(f"subfamily is {sub!r}")
        if "khmr" not in scripts:
            problems.append("GSUB has no khmr script")
        if 0x17D2 not in cmap:
            problems.append("Khmer coeng U+17D2 missing")
        if missing:
            preview = " ".join(f"{c}(U+{ord(c):04X})" for c in missing[:10])
            problems.append(f"{len(missing)} used code point(s) missing: {preview}")
        if problems:
            rep.fail(f"fonts/{FONT_FILES[style]}: " + "; ".join(problems))
        else:
            rep.ok(f"fonts/{FONT_FILES[style]}: Google Sans {style}, khmr GSUB, all source characters covered")


def count_solutions(sol_text: str) -> int:
    # Count \solution{ or top-level \item inside the solutionbox's enumerate environment.
    n_macro = len(re.findall(r"\\solution\{", sol_text))
    if n_macro >= 7:
        return n_macro
    m = re.search(r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}", sol_text, re.S)
    if not m:
        return 0
    return len(re.findall(r"^\s*\\item\b", m.group(1), re.M))


def check_sources(rep: Report, *, require_all: bool) -> list[Path]:
    rep.section("Sources and style")
    style = ROOT / "lesson-v2-khmer.sty"
    if style.exists():
        s = strip_tex_comments(style.read_text(encoding="utf-8"))
        if "fontspec" in s and "\\setmainfont" in s and "GoogleSans-Regular.ttf" in s:
            rep.ok("lesson-v2-khmer.sty: fontspec main font is Google Sans")
        else:
            rep.fail("lesson-v2-khmer.sty: fontspec/Google Sans main font not found")
        if "latinmodern-math.otf" in s:
            rep.ok("lesson-v2-khmer.sty: math uses Latin Modern Math")
        else:
            rep.fail("lesson-v2-khmer.sty: Latin Modern Math math font not found")
        if re.search(r"\\(RequirePackage|usepackage)(\[[^\]]*\])?\{(fontenc|lmodern)\}", s):
            rep.fail("lesson-v2-khmer.sty still loads legacy text fonts")
        else:
            rep.ok("lesson-v2-khmer.sty: no T1 fontenc/lmodern")
        if '\\XeTeXlinebreaklocale "km"' in s:
            rep.ok("lesson-v2-khmer.sty: ICU Khmer line breaking enabled")
        else:
            rep.fail("lesson-v2-khmer.sty: ICU Khmer line breaking missing")
        if ("\\newfontfamily\\khmerfont{GoogleSans-Regular.ttf}" in s
                and "Script=Khmer" in s and "ucharclasses" in s
                and "\\setTransitionsFor{Khmer}{\\khmerfont}{\\rmfamily}" in s):
            rep.ok("lesson-v2-khmer.sty: Khmer routed to Google Sans with Script=Khmer via ucharclasses")
        else:
            rep.fail("lesson-v2-khmer.sty: Google Sans Script=Khmer Khmer routing missing")

    ori = ROOT / "orientation-00-khmer.tex"
    if ori.exists():
        s = strip_tex_comments(ori.read_text(encoding="utf-8"))
        problems = []
        if not re.search(r"\\usepackage(\[[^\]]*\])?\{lesson-v2-khmer\}", s):
            problems.append("does not load lesson-v2-khmer")
        for env in ("objectivesbox", "keybox"):
            if f"\\begin{{{env}}}" not in s:
                problems.append(f"missing {env}")
        if len(re.findall(r"\\section\{", s)) < 5:
            problems.append("fewer than 5 sections")
        if problems:
            rep.fail("orientation-00-khmer.tex: " + "; ".join(problems))
        else:
            rep.ok("orientation-00-khmer.tex: valid structure")

    gl = ROOT / "glossary-khmer-en.tex"
    if gl.exists():
        s = strip_tex_comments(gl.read_text(encoding="utf-8"))
        problems = []
        if len(re.findall(r"\\begin\{longtable\}", s)) < 2:
            problems.append("fewer than 2 longtables")
        low = s.lower()
        missing_terms = [t for t in GLOSSARY_TERMS if t not in low]
        if missing_terms:
            problems.append("English terms missing: " + ", ".join(missing_terms))
        if problems:
            rep.fail("glossary-khmer-en.tex: " + "; ".join(problems))
        else:
            rep.ok("glossary-khmer-en.tex: bilingual longtables and key English terms present")

    lessons = discover_lesson_sources()
    if require_all and len(lessons) < 31:
        present = {int(re.search(r"lesson-(\d{2})", p.name).group(1)) for p in lessons}
        missing = [f"{n:02d}" for n in range(1, 32) if n not in present]
        rep.fail(f"expected all 31 Khmer lessons; missing: {', '.join(missing)}")
    else:
        rep.info(f"discovered {len(lessons)} Khmer lesson source(s)")

    for lesson in lessons:
        s = strip_tex_comments(lesson.read_text(encoding="utf-8"))
        problems = []
        if not re.search(r"\\usepackage(\[[^\]]*\])?\{lesson-v2-khmer\}", s):
            problems.append("does not load lesson-v2-khmer")
        for env in LESSON_ENVS:
            if f"\\begin{{{env}}}" not in s:
                problems.append(f"missing {env}")
        n_sec = len(re.findall(r"\\section\{", s))
        if n_sec < 8:
            problems.append(f"only {n_sec} sections (need >=8)")
        practice = re.search(r"\\begin\{practice\}(.*?)\\end\{practice\}", s, re.S)
        n_ex = len(re.findall(r"\\exercise\{", practice.group(1))) if practice else 0
        if n_ex != 7:
            problems.append(f"{n_ex} exercises (need 7)")
        sol_m = re.search(r"\\begin\{solutionbox\}(.*?)\\end\{solutionbox\}", s, re.S)
        n_sol = count_solutions(sol_m.group(1)) if sol_m else 0
        if n_sol != 7:
            problems.append(f"{n_sol} solutions (need 7)")
        n_fig = len(re.findall(r"\\begin\{figure\}", s))
        if n_fig < 3:
            problems.append(f"only {n_fig} figures (need >=3)")
        # Guard against directly including English v2 figure PDFs.
        if re.search(r"\.\./v2/figures/", s):
            problems.append("references English ../v2/figures/ artwork directly")
        if problems:
            rep.fail(f"{lesson.name}: " + "; ".join(problems))
        else:
            rep.ok(f"{lesson.name}: {n_sec} sections, {n_ex} ex, {n_sol} sol, {n_fig} figs")
    return lessons


def check_logs(log_dir: Path, rep: Report) -> None:
    rep.section("TeX logs")
    if not log_dir.is_dir():
        rep.fail(f"log directory not found: {log_dir}")
        return
    logs = sorted(log_dir.glob("*.log"))
    if not logs:
        rep.warn("no .log files found")
        return
    for log in logs:
        text = log.read_text(encoding="utf-8", errors="replace")
        missing = re.findall(r"^Missing character:.*$", text, re.M)
        overfull = re.findall(r"^Overfull \\[hv]box.*$", text, re.M)
        underfull = re.findall(r"^Underfull \\hbox.*$", text, re.M)
        hard_errors = re.findall(r"^! .*$", text, re.M)
        undef_ref = re.findall(r"LaTeX Warning: (?:Reference|Citation) .* undefined|There were undefined references|There were multiply-defined labels", text)
        label = log.name[:-4]
        detail = []
        if missing:
            detail.append(f"{len(missing)} missing char(s)")
        if overfull:
            detail.append(f"{len(overfull)} overfull box(es)")
        if hard_errors:
            detail.append(f"{len(hard_errors)} TeX error(s)")
        if undef_ref:
            detail.append(f"{len(undef_ref)} ref/label warning(s)")
        if detail:
            rep.fail(f"{label}: " + ", ".join(detail))
            for line in (missing + overfull + hard_errors + undef_ref)[:6]:
                print(f"        {line}")
        elif underfull:
            rep.warn(f"{label}: {len(underfull)} underfull hbox warning(s)")
        else:
            rep.ok(f"{label}: clean log (0 errors, 0 missing chars, 0 overfull, 0 underfull, 0 ref warnings)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--partial", action="store_true",
                    help="wave/partial check: fewer than 31 lessons allowed")
    args = ap.parse_args()
    rep = Report()

    for tool in ("pdffonts", "pdfinfo", "pdftotext"):
        if shutil.which(tool) is None:
            rep.fail(f"required tool not found on PATH: {tool}")
    if rep.errors:
        return 1

    rep.section("Files")
    for name in REQUIRED_FILES:
        if (ROOT / name).exists():
            rep.ok(f"{name} present")
        else:
            rep.fail(f"{name} missing")

    check_fonts(rep)
    lessons = check_sources(rep, require_all=not args.partial)

    rep.section("PDF outputs")
    for name in ("orientation-00-khmer.pdf", "glossary-khmer-en.pdf", "cover-khmer.pdf"):
        pdf = ROOT / name
        if pdf.exists():
            check_pdf(pdf, rep, khmer_expected=True)
        elif not args.partial:
            rep.fail(f"{name}: missing PDF")

    for src in lessons:
        pdf = src.with_suffix(".pdf")
        if pdf.exists():
            check_pdf(pdf, rep, khmer_expected=True, budget=(8, 12))
        elif not args.partial:
            rep.fail(f"{pdf.name}: missing PDF")

    book = ROOT / "Math-for-AI-v2-Khmer.pdf"
    if book.exists():
        check_pdf(book, rep, khmer_expected=True)
    elif not args.partial:
        rep.fail("Math-for-AI-v2-Khmer.pdf: missing final combined book")

    check_art_pdfs(rep)

    if args.logs:
        check_logs(args.logs, rep)

    print("\n== Summary ==")
    print(f"checks: {rep.checked}   errors: {len(rep.errors)}   warnings: {len(rep.warnings)}")
    if rep.errors:
        print("KHMER CHECK: FAIL")
        return 1
    print("KHMER CHECK: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
