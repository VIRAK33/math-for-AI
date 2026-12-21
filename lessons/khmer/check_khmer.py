#!/usr/bin/env python3
"""Validate the Khmer v2 pilot: outputs, fonts, glyph coverage and structure.

Run from anywhere:  python3 check_khmer.py
The build script also runs it with --logs <temporary-log-dir> and --partial for
single-document builds. Lesson 01 and the combined book are validated when their
sources/PDFs are present; their absence is reported as pending, not as an error.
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
GOOGLE_FONT_FILES = {
    "Regular": "GoogleSans-Regular.ttf",
    "Bold": "GoogleSans-Bold.ttf",
    "Italic": "GoogleSans-Italic.ttf",
    "Bold Italic": "GoogleSans-BoldItalic.ttf",
}
KANTUMRUY_FONT_FILES = {
    "Regular": "KantumruyPro-Regular.ttf",
    "Bold": "KantumruyPro-Bold.ttf",
    "Italic": "KantumruyPro-Italic.ttf",
    "Bold Italic": "KantumruyPro-BoldItalic.ttf",
}
# Latin/UI faces use Google Sans; Khmer runs use Kantumruy Pro.
TEXT_FILES = ("orientation-00-khmer.tex", "glossary-khmer-en.tex",
              "cover-khmer.tex", "lesson-01-khmer.tex", "lesson-v2-khmer.sty")
REQUIRED_FILES = (
    "lesson-v2-khmer.sty",
    "orientation-00-khmer.tex",
    "orientation-00-khmer.pdf",
    "glossary-khmer-en.tex",
    "glossary-khmer-en.pdf",
    "README.md",
    "build.sh",
    "check_khmer.py",
)
PAGE_BUDGETS = {
    "orientation-00-khmer.pdf": (4, 6),
    "glossary-khmer-en.pdf": (2, 4),
    "cover-khmer.pdf": (1, 1),
    "lesson-01-khmer.pdf": (8, 12),
}
ALLOWED_FONT_PREFIXES = ("GoogleSans-", "KantumruyPro-", "LatinModernMath-Regular")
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


def check_pdf(pdf: Path, rep: Report, *, khmer_expected: bool) -> None:
    if not pdf.exists():
        rep.fail(f"{pdf.name}: missing PDF")
        return
    try:
        pages = pdf_pages(pdf)
    except Exception as exc:  # pragma: no cover - defensive
        rep.fail(f"{pdf.name}: cannot read page count ({exc})")
        return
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
    except Exception as exc:  # pragma: no cover - defensive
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
    if khmer_expected and not any(n.startswith("KantumruyPro-") for n in names):
        rep.fail(f"{pdf.name}: Kantumruy Pro (Khmer) is not embedded")
    if khmer_expected:
        text = run(["pdftotext", str(pdf), "-"])
        khmer = sum(1 for ch in text if 0x1780 <= ord(ch) <= 0x17FF)
        if khmer == 0:
            rep.fail(f"{pdf.name}: no Khmer text found in the PDF text layer")
        elif "\u25cc" in text:
            rep.fail(f"{pdf.name}: dotted circle U+25CC found in rendered text")
        else:
            rep.ok(f"{pdf.name}: Khmer text present ({khmer} code points), "
                   "no dotted circle in the text layer")


def load_font(path: Path):
    from fontTools.ttLib import TTFont
    return TTFont(str(path), lazy=False)


def _load_font_set(files: dict[str, str], rep: Report) -> dict:
    loaded = {}
    for style, fname in files.items():
        path = FONT_DIR / fname
        if not path.exists():
            rep.fail(f"fonts/{fname}: missing")
            continue
        try:
            loaded[style] = load_font(path)
        except Exception as exc:
            rep.fail(f"fonts/{fname}: cannot open ({exc})")
    return loaded


def check_fonts(rep: Report) -> None:
    rep.section("Static fonts: Google Sans (Latin/UI) and Kantumruy Pro (Khmer)")
    if not FONT_DIR.is_dir():
        rep.fail("fonts/: directory missing")
        return
    try:
        import fontTools.ttLib  # noqa: F401
    except ImportError:
        rep.fail("fontTools is not installed; cannot verify glyph coverage "
                 "(pip install fonttools)")
        return
    google = _load_font_set(GOOGLE_FONT_FILES, rep)
    kantumruy = _load_font_set(KANTUMRUY_FONT_FILES, rep)

    for fname, label in (("OFL.txt", "Google Sans OFL license"),
                         ("KantumruyPro-OFL.txt", "Kantumruy Pro OFL license")):
        if (FONT_DIR / fname).exists():
            rep.ok(f"fonts/{fname} present ({label})")
        else:
            rep.fail(f"fonts/{fname} missing ({label})")

    # Characters used by the Khmer sources (comments included: harmless).
    used_chars: set[str] = set()
    for name in TEXT_FILES:
        p = ROOT / name
        if p.exists():
            used_chars.update(ch for ch in p.read_text(encoding="utf-8") if ord(ch) > 127)
    khmer_used = {ch for ch in used_chars if 0x1780 <= ord(ch) <= 0x17FF}
    other_used = used_chars - khmer_used
    rep.info(f"{len(khmer_used)} distinct Khmer code points and "
             f"{len(other_used)} other non-ASCII characters used in sources")

    expected_subfamily = {
        "Regular": "Regular", "Bold": "Bold", "Italic": "Italic", "Bold Italic": "Bold Italic",
    }

    # Google Sans: Latin/UI family (static instances, loaded without Script=Khmer).
    for style, font in google.items():
        cmap = font.getBestCmap()
        family = font["name"].getDebugName(1) or ""
        sub = font["name"].getDebugName(2) or ""
        missing = sorted(ch for ch in other_used if ord(ch) not in cmap)
        problems = []
        if family != "Google Sans":
            problems.append(f"family is {family!r}")
        if sub != expected_subfamily[style]:
            problems.append(f"subfamily is {sub!r}, expected {expected_subfamily[style]!r}")
        if "fvar" in font:
            problems.append("variable font; expected a static instance")
        if missing:
            preview = " ".join(f"{c}(U+{ord(c):04X})" for c in missing[:8])
            problems.append(f"{len(missing)} non-Khmer code point(s) missing: {preview}")
        if problems:
            rep.fail(f"fonts/{GOOGLE_FONT_FILES[style]}: " + "; ".join(problems))
        else:
            rep.ok(f"fonts/{GOOGLE_FONT_FILES[style]}: Google Sans {style}; "
                   f"covers all {len(other_used)} non-Khmer source characters")

    # Kantumruy Pro: Khmer family (static instances, loaded with Script=Khmer).
    for style, font in kantumruy.items():
        cmap = font.getBestCmap()
        family = font["name"].getDebugName(1) or ""
        sub = font["name"].getDebugName(2) or ""
        scripts = set()
        if "GSUB" in font:
            scripts = {s.ScriptTag for s in font["GSUB"].table.ScriptList.ScriptRecord}
        missing = sorted(ch for ch in khmer_used if ord(ch) not in cmap)
        problems = []
        if family != "Kantumruy Pro":
            problems.append(f"family is {family!r}")
        if sub != expected_subfamily[style]:
            problems.append(f"subfamily is {sub!r}, expected {expected_subfamily[style]!r}")
        if "fvar" in font:
            problems.append("variable font; expected a static instance")
        if "khmr" not in scripts:
            problems.append("GSUB has no khmr script")
        if 0x17D2 not in cmap:
            problems.append("Khmer coeng U+17D2 missing")
        if missing:
            preview = " ".join(f"{c}(U+{ord(c):04X})" for c in missing[:8])
            problems.append(f"{len(missing)} Khmer code point(s) missing: {preview}")
        if problems:
            rep.fail(f"fonts/{KANTUMRUY_FONT_FILES[style]}: " + "; ".join(problems))
        else:
            rep.ok(f"fonts/{KANTUMRUY_FONT_FILES[style]}: Kantumruy Pro {style}, "
                   f"khmr GSUB, covers all {len(khmer_used)} Khmer code points")

def check_sources(rep: Report) -> None:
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
        legacy = []
        if re.search(r"\[T1\]\{fontenc\}", s) or re.search(r"\\usepackage(\[[^\]]*\])?\{fontenc\}", s):
            legacy.append("T1 fontenc")
        if re.search(r"\\RequirePackage(\[[^\]]*\])?\{lmodern\}", s) or \
           re.search(r"\\usepackage(\[[^\]]*\])?\{lmodern\}", s):
            legacy.append("lmodern")
        if legacy:
            rep.fail("lesson-v2-khmer.sty still loads legacy text fonts: " + ", ".join(legacy))
        else:
            rep.ok("lesson-v2-khmer.sty: no T1 fontenc/lmodern")
        if '\\XeTeXlinebreaklocale "km"' in s:
            rep.ok("lesson-v2-khmer.sty: ICU Khmer line breaking enabled")
        else:
            rep.fail("lesson-v2-khmer.sty: \\XeTeXlinebreaklocale \"km\" not found")
        if ("KantumruyPro-Regular.ttf" in s and "Script=Khmer" in s
                and "ucharclasses" in s and "\\setTransitionsFor{Khmer}" in s):
            rep.ok("lesson-v2-khmer.sty: Khmer routed to Kantumruy Pro "
                   "(Script=Khmer) via ucharclasses")
        else:
            rep.fail("lesson-v2-khmer.sty: Kantumruy Pro/ucharclasses Khmer "
                     "routing not found")

    ori = ROOT / "orientation-00-khmer.tex"
    if ori.exists():
        s = strip_tex_comments(ori.read_text(encoding="utf-8"))
        problems = []
        if not re.search(r"\\usepackage\{lesson-v2-khmer\}", s):
            problems.append("does not load lesson-v2-khmer")
        if "\\begin{objectivesbox}" not in s:
            problems.append("missing objectivesbox")
        if "\\begin{keybox}" not in s:
            problems.append("missing keybox")
        if len(re.findall(r"\\section\{", s)) < 5:
            problems.append("fewer than 5 sections")
        if not ("longtable" in s or "tabular" in s):
            problems.append("no table")
        if problems:
            rep.fail("orientation-00-khmer.tex: " + "; ".join(problems))
        else:
            rep.ok("orientation-00-khmer.tex: loads the Khmer style; objectives box, "
                   "key box, table and >=5 sections present")

    gl = ROOT / "glossary-khmer-en.tex"
    if gl.exists():
        s = strip_tex_comments(gl.read_text(encoding="utf-8"))
        problems = []
        if not re.search(r"\\usepackage\{lesson-v2-khmer\}", s):
            problems.append("does not load lesson-v2-khmer")
        if len(re.findall(r"\\begin\{longtable\}", s)) < 2:
            problems.append("fewer than 2 longtables")
        low = s.lower()
        missing_terms = [t for t in GLOSSARY_TERMS if t not in low]
        if missing_terms:
            problems.append("English terms missing: " + ", ".join(missing_terms))
        if problems:
            rep.fail("glossary-khmer-en.tex: " + "; ".join(problems))
        else:
            rep.ok("glossary-khmer-en.tex: bilingual longtables and all key English "
                   "terms present")

    lesson = ROOT / "lesson-01-khmer.tex"
    if lesson.exists():
        s = strip_tex_comments(lesson.read_text(encoding="utf-8"))
        problems = []
        if not re.search(r"\\usepackage\{lesson-v2-khmer\}", s):
            problems.append("does not load lesson-v2-khmer")
        for env in LESSON_ENVS:
            if f"\\begin{{{env}}}" not in s:
                problems.append(f"missing {env} environment")
        if len(re.findall(r"\\section\{", s)) < 8:
            problems.append("fewer than 8 sections")
        practice = re.search(r"\\begin\{practice\}(.*?)\\end\{practice\}", s, re.S)
        n_ex = len(re.findall(r"\\exercise\{", practice.group(1))) if practice else 0
        if n_ex < 7:
            problems.append(f"only {n_ex} exercises (need 7)")
        n_fig = len(re.findall(r"\\begin\{figure\}", s))
        if n_fig < 3:
            problems.append(f"only {n_fig} figures (need 3)")
        if problems:
            rep.fail("lesson-01-khmer.tex: " + "; ".join(problems))
        else:
            rep.ok("lesson-01-khmer.tex: v2 structure present "
                   f"({n_ex} exercises, {n_fig} figures)")
    else:
        rep.info("lesson-01-khmer.tex not present yet (planned follow-up)")


def check_logs(log_dir: Path, rep: Report) -> None:
    rep.section("TeX logs")
    if not log_dir.is_dir():
        rep.fail(f"log directory not found: {log_dir}")
        return
    logs = sorted(log_dir.glob("*.log"))
    if not logs:
        rep.warn("no .log files found in the supplied log directory")
        return
    for log in logs:
        text = log.read_text(encoding="utf-8", errors="replace")
        missing = re.findall(r"^Missing character:.*$", text, re.M)
        overfull = re.findall(r"^Overfull \\hbox.*$", text, re.M)
        underfull = re.findall(r"^Underfull \\hbox.*$", text, re.M)
        hard_errors = re.findall(r"^! .*$", text, re.M)
        label = log.name[:-4]
        if missing or overfull or hard_errors:
            detail = []
            if missing:
                detail.append(f"{len(missing)} missing character(s)")
            if overfull:
                detail.append(f"{len(overfull)} overfull box(es)")
            if hard_errors:
                detail.append(f"{len(hard_errors)} TeX error(s)")
            rep.fail(f"{label}: " + ", ".join(detail))
            for line in (missing + overfull + hard_errors)[:4]:
                print(f"        {line}")
        else:
            rep.ok(f"{label}: no missing characters, no overfull boxes, no TeX errors "
                   f"({len(underfull)} underfull box warning(s))")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=None,
                    help="directory of TeX .log files from the last build")
    ap.add_argument("--partial", action="store_true",
                    help="single-document build: missing PDFs are pending, not errors")
    args = ap.parse_args()
    rep = Report()

    for tool in ("pdffonts", "pdfinfo", "pdftotext", "pdfunite"):
        if shutil.which(tool) is None:
            rep.fail(f"required tool not found on PATH: {tool}")
    if rep.errors:
        for e in rep.errors:
            print(f"FAIL: {e}")
        return 1

    rep.section("Files")
    for name in REQUIRED_FILES:
        p = ROOT / name
        if p.exists():
            rep.ok(f"{name} present")
        elif args.partial:
            rep.info(f"{name} not present yet")
        else:
            rep.fail(f"{name} missing")

    check_fonts(rep)
    check_sources(rep)

    rep.section("PDF outputs")
    # PDF -> whether Khmer text is expected.
    docs = {
        "orientation-00-khmer.pdf": True,
        "glossary-khmer-en.pdf": True,
    }
    if (ROOT / "cover-khmer.tex").exists() or (ROOT / "cover-khmer.pdf").exists():
        docs["cover-khmer.pdf"] = True
    if (ROOT / "lesson-01-khmer.tex").exists() or (ROOT / "lesson-01-khmer.pdf").exists():
        docs["lesson-01-khmer.pdf"] = True
    for name, khmer in docs.items():
        pdf = ROOT / name
        if not pdf.exists():
            if args.partial:
                rep.info(f"{name} not built yet")
            else:
                rep.fail(f"{name}: missing PDF")
            continue
        check_pdf(pdf, rep, khmer_expected=khmer)

    combined = ROOT / "Khmer-Pilot-v2.pdf"
    lesson_pdf = ROOT / "lesson-01-khmer.pdf"
    if combined.exists():
        try:
            cpages = pdf_pages(combined)
            expected = sum(pdf_pages(ROOT / n) for n in
                           ("cover-khmer.pdf", "orientation-00-khmer.pdf",
                            "glossary-khmer-en.pdf") if (ROOT / n).exists())
            if lesson_pdf.exists():
                expected += pdf_pages(lesson_pdf)
            if cpages == expected:
                rep.ok(f"Khmer-Pilot-v2.pdf: {cpages} pages = sum of components")
            else:
                rep.fail(f"Khmer-Pilot-v2.pdf: {cpages} pages; components sum to {expected}")
        except Exception as exc:
            rep.fail(f"Khmer-Pilot-v2.pdf: cannot validate ({exc})")
        check_pdf(combined, rep, khmer_expected=True)
    elif (ROOT / "lesson-01-khmer.tex").exists():
        if args.partial:
            rep.info("Khmer-Pilot-v2.pdf not built yet")
        else:
            rep.fail("Khmer-Pilot-v2.pdf missing while lesson-01-khmer.tex exists")
    else:
        rep.info("Khmer-Pilot-v2.pdf pending: add lesson-01-khmer.tex then run ./build.sh all")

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
