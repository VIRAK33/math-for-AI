#!/usr/bin/env python3
"""Audit the built Math for AI v2 master PDF.

Checks:
  * 31 lesson starts in numeric order, each occupying exactly 12 contiguous pages;
  * global "Page X of Y" footer on every page and correct lesson context;
  * cover content and absence of v1 Orientation/Notation front matter;
  * seven ToC parts, 31 lesson rows, printed page numbers, and clickable
    title/page-number regions pointing to the matching lesson start;
  * PDF outline with Parts I--VII, 31 lesson bookmarks and eight section-level
    bookmarks per lesson;
  * clean LaTeX log (no warnings, overfull/underfull boxes, missing glyphs,
    undefined references or duplicate destinations);
  * no broken internal links, and body lesson links present;
  * optional (default when the standalone v2 PDFs exist): all 372 lesson pages
    match the standalone v2 pages in a footer-masked 72 dpi raster comparison.

Requirements: pdftotext (poppler), pdfinfo (poppler), pdftk, qpdf, Python 3.10+.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
V2_DIR = ROOT.parent / "v2"
DEFAULT_PDF = ROOT / "Math-for-AI-v2.pdf"
DEFAULT_LOG = ROOT / "_build" / "Math-for-AI-v2.log"
GENERATED_TEX = ROOT / "Math-for-AI-v2.tex"

sys.path.insert(0, str(ROOT))
try:
    from make_master import PARTS, REQUIRED_SECTIONS
except Exception:  # pragma: no cover - fallback keeps the audit standalone
    PARTS = [
        ("I", "Linear Algebra", 1, 6),
        ("II", "Calculus", 7, 11),
        ("III", "Probability", 12, 18),
        ("IV", "Optimisation", 19, 22),
        ("V", "Supporting Topics", 23, 24),
        ("VI", "Integration and Practice", 25, 26),
        ("VII", "Applied Machine Learning", 27, 31),
    ]
    REQUIRED_SECTIONS = (
        r"\section{Visual intuition}",
        r"\section{Concept and derivation}",
        r"\section{Worked example}",
        r"\section{Second example and limiting case}",
        r"\section{Common misconceptions}",
        r"\section{Practice exercises}",
        r"\section{Complete solutions}",
        r"\section{Concept map and checklist}",
    )

SECTION_TITLES = [re.fullmatch(r"\\section\{(.+)\}", item).group(1) for item in REQUIRED_SECTIONS]  # type: ignore[union-attr]


def run(cmd: list[str]) -> str:
    result = subprocess.run(
        cmd,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout)[-1500:]
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(cmd)}\n{tail}")
    return result.stdout


def normalize(text: str) -> str:
    """Whitespace/typography-insensitive text for comparisons."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(
        str.maketrans(
            {
                "\u2013": "-",
                "\u2014": "-",
                "\u2212": "-",
                "\u2019": "'",
                "\u2018": "'",
                "\u201c": '"',
                "\u201d": '"',
                "\u00a0": " ",
            }
        )
    )
    return re.sub(r"\s+", " ", text).strip()


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_title(text: str) -> str:
    """Normalize a lesson title: LaTeX '--' and the PDF en dash compare equal."""
    return normalize(text).replace("--", "-")


def expected_titles() -> dict[int, str]:
    titles: dict[int, str] = {}
    for number in range(1, 32):
        path = V2_DIR / f"lesson-{number:02d}-v2.tex"
        raw = path.read_text(encoding="utf-8")
        match = re.search(r"\\concept\{(\d{2})\}\{([^{}]*)\}\{", raw)
        if match is None or int(match.group(1)) != number:
            raise RuntimeError(f"cannot read concept title from {path}")
        titles[number] = match.group(2)
    return titles


def extract_warnings(log_text: str) -> list[str]:
    """Return first lines of LaTeX/hyperref/rerun warnings and box problems."""
    findings: list[str] = []
    for number, line in enumerate(log_text.splitlines(), 1):
        if (
            re.match(r"^(?:LaTeX|Package|Class|Module|pdfTeX|LuaTeX|XeTeX)\b.*\bWarning\b", line)
            or line.startswith("Overfull \\")
            or line.startswith("Underfull \\")
            or line.startswith("Missing character:")
            or line.startswith("! ")
            or "destination with the same identifier" in line
            or "Rerun to get" in line
            or "undefined references" in line
            or "multiply-defined labels" in line
        ):
            findings.append(f"log line {number}: {line}")
    return findings


# ---------------------------------------------------------------------------
# qpdf-based link and destination inspection
# ---------------------------------------------------------------------------
class PdfLinks:
    def __init__(self, pdf: Path):
        data = json.loads(run(["qpdf", "--json=1", str(pdf)]))
        self.objects: dict[str, Any] = data["objects"]
        self.pages: list[dict[str, Any]] = data["pages"]
        self.page_by_object = {page["object"]: index + 1 for index, page in enumerate(self.pages)}
        self.raw_dests: dict[str, Any] = {}
        self.dests: dict[str, int | None] = {}
        self._load_dests()
        self._link_cache: dict[int, list[dict[str, Any]]] = {}
        self.catalog = next(
            obj
            for obj in self.objects.values()
            if isinstance(obj, dict) and obj.get("/Type") == "/Catalog"
        )

    @staticmethod
    def is_ref(value: Any) -> bool:
        return isinstance(value, str) and re.fullmatch(r"\d+ \d+ R", value) is not None

    def deref(self, value: Any) -> Any:
        seen: set[str] = set()
        while self.is_ref(value) and value not in seen:
            seen.add(value)
            value = self.objects.get(value, value)
        return value

    def _load_dests(self) -> None:
        names_ref = self.catalog_get("/Names")
        names_dict = self.deref(names_ref)
        if not isinstance(names_dict, dict):
            return
        dests_root = names_dict.get("/Dests")
        if dests_root is None:
            return

        def walk(node_ref: Any) -> None:
            node = self.deref(node_ref)
            if not isinstance(node, dict):
                return
            kids = node.get("/Kids")
            if isinstance(kids, list):
                for kid in kids:
                    walk(kid)
            names = node.get("/Names")
            if isinstance(names, list):
                for i in range(0, len(names) - 1, 2):
                    self.raw_dests[names[i]] = names[i + 1]

        walk(dests_root)
        for name, value in self.raw_dests.items():
            self.dests[name] = self._destination_page(value)

    def catalog_get(self, key: str) -> Any:
        # The catalog is found lazily because _load_dests runs in __init__.
        for obj in self.objects.values():
            if isinstance(obj, dict) and obj.get("/Type") == "/Catalog":
                return obj.get(key)
        return None

    def _destination_page(self, value: Any, depth: int = 0) -> int | None:
        if depth > 12:
            return None
        value = self.deref(value)
        if isinstance(value, str):
            return self.dests.get(value)
        if isinstance(value, list) and value:
            first = value[0]
            if isinstance(first, str) and first in self.page_by_object:
                return self.page_by_object[first]
            resolved = self.deref(first)
            if isinstance(resolved, dict) and resolved.get("/Type") == "/Page":
                for obj, page_no in self.page_by_object.items():
                    if self.objects.get(obj) is resolved:
                        return page_no
            return None
        if isinstance(value, dict):
            if "/D" in value:
                return self._destination_page(value["/D"], depth + 1)
            if "/Page" in value:
                return self._destination_page([value["/Page"]], depth + 1)
        return None

    def links(self, page_no: int) -> list[dict[str, Any]]:
        if page_no in self._link_cache:
            return self._link_cache[page_no]
        result: list[dict[str, Any]] = []
        page = self.deref(self.pages[page_no - 1]["object"])
        if not isinstance(page, dict) or "/Annots" not in page:
            self._link_cache[page_no] = result
            return result
        annotations = self.deref(page["/Annots"])
        if isinstance(annotations, dict):
            annotations = [annotations]
        if not isinstance(annotations, list):
            self._link_cache[page_no] = result
            return result
        for annot_ref in annotations:
            annot = self.deref(annot_ref)
            if not isinstance(annot, dict) or annot.get("/Subtype") != "/Link":
                continue
            target: int | None = None
            external = False
            action = self.deref(annot.get("/A"))
            if isinstance(action, dict):
                action_type = action.get("/S")
                if action_type == "/GoTo":
                    target = self._destination_page(action.get("/D"))
                elif action_type == "/URI":
                    external = True
            elif "/Dest" in annot:
                target = self._destination_page(annot["/Dest"])
            rect_raw = annot.get("/Rect")
            if not isinstance(rect_raw, list) or len(rect_raw) != 4:
                continue
            rect = [float(value) for value in rect_raw]
            result.append(
                {
                    "rect": rect,
                    "target": target,
                    "external": external,
                    "pdf_page": page_no,
                }
            )
        self._link_cache[page_no] = result
        return result


# ---------------------------------------------------------------------------
# Word boxes for clickable ToC row checks
# ---------------------------------------------------------------------------
def word_boxes(pdf: Path, page_no: int) -> tuple[float, list[dict[str, Any]]]:
    xml_text = run(
        ["pdftotext", "-bbox", "-f", str(page_no), "-l", str(page_no), str(pdf), "-"]
    )
    root = ET.fromstring(xml_text)
    page_el = next(el for el in root.iter() if el.tag.endswith("page"))
    height = float(page_el.attrib["height"])
    words: list[dict[str, Any]] = []
    for el in root.iter():
        if not el.tag.endswith("word") or not (el.text and el.text.strip()):
            continue
        words.append(
            {
                "text": el.text.strip(),
                "x1": float(el.attrib["xMin"]),
                "x2": float(el.attrib["xMax"]),
                "y1": float(el.attrib["yMin"]),
                "y2": float(el.attrib["yMax"]),
            }
        )
    return height, words


def group_words_into_rows(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    centers: list[float] = []
    for word in sorted(words, key=lambda item: (item["y1"], item["x1"])):
        center_y = (word["y1"] + word["y2"]) / 2
        if centers and abs(center_y - centers[-1]) <= 3.0:
            rows[-1].append(word)
        else:
            rows.append([word])
            centers.append(center_y)
    return [sorted(row, key=lambda item: item["x1"]) for row in rows]


def covering_targets(
    links: list[dict[str, Any]], word: dict[str, Any], page_height: float
) -> set[int]:
    cx = (word["x1"] + word["x2"]) / 2
    cy_top = (word["y1"] + word["y2"]) / 2
    cy = page_height - cy_top
    targets: set[int] = set()
    for link in links:
        x1, y1, x2, y2 = link["rect"]
        if x1 - 0.3 <= cx <= x2 + 0.3 and y1 - 0.3 <= cy <= y2 + 0.3:
            if link["target"] is not None:
                targets.add(int(link["target"]))
    return targets


def read_pgm(path: Path) -> tuple[int, int, bytes]:
    """Read a binary P5 PGM produced by `pdftoppm -gray`."""
    raw = path.read_bytes()
    header = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", raw)
    if header is None or int(header.group(3)) != 255:
        raise RuntimeError(f"unsupported PGM output: {path}")
    width, height = int(header.group(1)), int(header.group(2))
    pixels = raw[header.end() :]
    if len(pixels) != width * height:
        raise RuntimeError(
            f"unexpected PGM raster size in {path}: {len(pixels)} != {width * height}"
        )
    return width, height, pixels


def dump_data_outline(pdf: Path) -> list[dict[str, Any]]:
    data = run(["pdftk", str(pdf), "dump_data"])
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in data.splitlines():
        if line.startswith("BookmarkTitle: "):
            # pdftk-java serializes non-ASCII bookmark text as HTML entities.
            current = {"title": html.unescape(line[len("BookmarkTitle: ") :])}
        elif line.startswith("BookmarkLevel: ") and current:
            current["level"] = int(line[len("BookmarkLevel: ") :])
        elif line.startswith("BookmarkPageNumber: ") and current:
            current["page"] = int(line[len("BookmarkPageNumber: ") :])
            entries.append(current)
            current = {}
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument(
        "--skip-v2-compare",
        action="store_true",
        help="skip the optional 372-page raster comparison with lessons/v2/*.pdf",
    )
    parser.add_argument(
        "--extract-warnings",
        nargs=2,
        metavar=("LOG", "OUT"),
        help="only scan LOG for warnings and write the finding list to OUT",
    )
    args = parser.parse_args(argv)

    if args.extract_warnings:
        source_log, out_path = (Path(value) for value in args.extract_warnings)
        if not source_log.exists():
            print(f"check_master: missing build log {source_log}", file=sys.stderr)
            return 2
        findings = extract_warnings(source_log.read_text(encoding="utf-8", errors="replace"))
        Path(out_path).write_text(
            ("\n".join(findings) + "\n") if findings else "(none)\n", encoding="utf-8"
        )
        print(f"build warnings: {len(findings)}")
        return 1 if findings else 0

    pdf = args.pdf.resolve()
    log_path = args.log.resolve()
    problems: list[str] = []
    notes: list[str] = []

    def fail(message: str) -> None:
        problems.append(message)

    if not pdf.exists():
        print(f"check_master: missing PDF {pdf}", file=sys.stderr)
        return 2

    try:
        titles = expected_titles()
    except Exception as exc:
        print(f"check_master: {exc}", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------
    # Log warnings
    # ------------------------------------------------------------------
    warning_findings: list[str] = []
    if not log_path.exists():
        fail(f"missing build log {log_path} (run build.sh first)")
    else:
        warning_findings = extract_warnings(
            log_path.read_text(encoding="utf-8", errors="replace")
        )
        if warning_findings:
            fail(f"{len(warning_findings)} LaTeX warning(s)/box problem(s) in {log_path.name}")
        notes.append(
            f"warnings: {len(warning_findings)} LaTeX warnings, overfull/underfull boxes, "
            "missing glyphs, undefined refs or duplicate destinations in build log"
        )

    # ------------------------------------------------------------------
    # Page counts and text
    # ------------------------------------------------------------------
    info = run(["pdfinfo", str(pdf)])
    match = re.search(r"^Pages:\s+(\d+)\s*$", info, re.M)
    if match is None:
        fail("pdfinfo did not report a page count")
        return 1
    pdf_page_count = int(match.group(1))
    raw_text = run(["pdftotext", "-layout", str(pdf), "-"])
    pages = raw_text.split("\f")
    while pages and not pages[-1].strip():
        pages.pop()
    if len(pages) != pdf_page_count:
        fail(f"pdftotext returned {len(pages)} pages but pdfinfo reports {pdf_page_count}")
        return 1
    if pdf_page_count < 31 * 12 + 2:
        fail(f"implausibly short master PDF: {pdf_page_count} pages")

    # ------------------------------------------------------------------
    # Cover
    # ------------------------------------------------------------------
    cover_normalized = normalize(pages[0])
    for token in (
        "Math for AI",
        "Lesson Sheets",
        "v2 expanded edition",
        "31 lessons",
        "December 2026",
        "ENGLISH EDITION",
        "SEVEN PARTS",
    ):
        if normalize(token) not in cover_normalized:
            fail(f"cover page is missing required text: {token!r}")
    notes.append(
        "cover: page 1 has title, subtitle, '31 lessons', edition/date and seven-part imprint"
    )

    # ------------------------------------------------------------------
    # Lesson starts and 12-page blocks
    # ------------------------------------------------------------------
    start_pages: dict[int, int] = {}
    for page_no, page in enumerate(pages, 1):
        found = re.search(r"Concept\s+(\d{2})\s*:", page)
        if found is None:
            continue
        number = int(found.group(1))
        if not 1 <= number <= 31:
            fail(f"unexpected Concept number {found.group(1)} on PDF page {page_no}")
            continue
        if number in start_pages:
            fail(
                f"Lesson {number:02d} has multiple Concept headings "
                f"(pages {start_pages[number]} and {page_no})"
            )
        start_pages[number] = page_no

    missing_starts = [number for number in range(1, 32) if number not in start_pages]
    if missing_starts:
        fail(f"missing lesson start page(s): {missing_starts}")
        for finding in warning_findings[:8]:
            print("  ", finding, file=sys.stderr)
        return 1

    first_lesson_page = start_pages[1]
    front_pages = first_lesson_page - 1
    if front_pages < 2:
        fail(f"expected cover + contents before the lessons, found only {front_pages} front page(s)")
    for number in range(1, 32):
        expected_start = first_lesson_page + (number - 1) * 12
        if start_pages[number] != expected_start:
            fail(
                f"Lesson {number:02d} starts on page {start_pages[number]}, "
                f"expected {expected_start} (not a 12-page contiguous block)"
            )
        first_page = pages[start_pages[number] - 1]
        if normalize_title(titles[number]) not in normalize_title(first_page):
            fail(f"Lesson {number:02d} title {titles[number]!r} not found on its start page")
    expected_total = front_pages + 31 * 12
    if pdf_page_count != expected_total:
        fail(
            f"page total {pdf_page_count} != front matter {front_pages} + 372 lesson pages "
            f"= {expected_total}"
        )
    expected_last_page = start_pages[31] + 11
    if expected_last_page != pdf_page_count:
        fail(f"last lesson ends on page {expected_last_page}, PDF has {pdf_page_count} pages")

    # ------------------------------------------------------------------
    # Global footer and lesson context
    # ------------------------------------------------------------------
    footer_failures = 0
    for page_no, page in enumerate(pages, 1):
        matches = re.findall(r"Page\s+(\d+)\s+of\s+(\d+)", page)
        if not matches:
            fail(f"page {page_no}: no 'Page X of Y' footer found")
            footer_failures += 1
            continue
        if len(matches) != 1:
            fail(f"page {page_no}: expected one global footer, found {matches}")
            footer_failures += 1
        shown_page, shown_total = (int(value) for value in matches[-1])
        if shown_page != page_no or shown_total != pdf_page_count:
            fail(
                f"page {page_no}: footer says Page {shown_page} of {shown_total}, "
                f"expected Page {page_no} of {pdf_page_count}"
            )
            footer_failures += 1
        flattened = collapse_ws(page)
        if page_no == 1:
            expected_left = "Math for AI v2 · Expanded edition"
        elif page_no < first_lesson_page:
            expected_left = "Math for AI v2 · Contents"
        else:
            lesson_no = (page_no - first_lesson_page) // 12 + 1
            expected_left = f"Math for AI v2 · Lesson {lesson_no:02d}"
        if expected_left not in flattened:
            fail(f"page {page_no}: expected footer left context {expected_left!r}")
            footer_failures += 1
    if footer_failures == 0:
        notes.append(
            f"footer: 'Page X of {pdf_page_count}' on all {pdf_page_count} pages; "
            "cover/Contents/lesson contexts correct, no per-lesson restart"
        )

    # ------------------------------------------------------------------
    # Table of contents text, printed page numbers and link targets
    # ------------------------------------------------------------------
    toc_pages = list(range(2, first_lesson_page))
    if not toc_pages:
        fail("no contents pages found between cover and Lesson 01")
    toc_flattened = normalize(" ".join(pages[page_no - 1] for page_no in toc_pages))
    front_flattened = normalize(" ".join(pages[page_no - 1] for page_no in range(1, first_lesson_page)))
    for roman, part_title, _first, _last in PARTS:
        if normalize_title(f"Part {roman} {part_title}") not in normalize_title(toc_flattened):
            fail(f"contents is missing part heading: Part {roman} {part_title}")
    for stale in ("Orientation 00", "Notation Reference"):
        if normalize(stale) in front_flattened:
            fail(f"old v1 front matter entry {stale!r} appears in cover/contents")
    if "??" in toc_flattened:
        fail("contents contains an unresolved '??' page reference")

    try:
        link_model = PdfLinks(pdf)
    except Exception as exc:
        fail(f"could not inspect PDF links: {exc}")
        link_model = None

    toc_row_count = 0
    toc_title_link_count = 0
    toc_page_link_count = 0
    toc_rows_seen: set[int] = set()
    toc_row_pages: dict[int, int] = {}
    for page_no in toc_pages:
        height, words = word_boxes(pdf, page_no)
        rows = group_words_into_rows(words)
        links_on_page = link_model.links(page_no) if link_model is not None else []
        for row in rows:
            if len(row) < 3 or not re.fullmatch(r"\d{2}", row[0]["text"]):
                continue
            number = int(row[0]["text"])
            if not 1 <= number <= 31 or not row[-1]["text"].isdigit():
                continue
            title_words: list[dict[str, Any]] = []
            for word in row[1:]:
                if set(word["text"]) <= {"."}:
                    break
                title_words.append(word)
            if not title_words:
                continue
            printed_page = int(row[-1]["text"])
            toc_row_count += 1
            if number in toc_rows_seen:
                fail(f"contents has duplicate row for Lesson {number:02d}")
            toc_rows_seen.add(number)
            toc_row_pages[number] = printed_page
            row_title = " ".join(word["text"] for word in title_words)
            if normalize_title(row_title) != normalize_title(titles[number]):
                fail(
                    f"contents row {number:02d} title {row_title!r} != {titles[number]!r}"
                )
            if printed_page != start_pages[number]:
                fail(
                    f"contents row {number:02d} prints page {printed_page}, "
                    f"but the lesson starts on PDF page {start_pages[number]}"
                )
            if link_model is not None:
                title_targets = covering_targets(links_on_page, title_words[0], height)
                page_targets = covering_targets(links_on_page, row[-1], height)
                if title_targets != {start_pages[number]}:
                    fail(
                        f"contents title/link row {number:02d} targets {sorted(title_targets)}, "
                        f"expected page {start_pages[number]}"
                    )
                else:
                    toc_title_link_count += 1
                if page_targets != {start_pages[number]}:
                    fail(
                        f"contents printed page {printed_page} for Lesson {number:02d} is linked to "
                        f"{sorted(page_targets)}, expected {start_pages[number]}"
                    )
                else:
                    toc_page_link_count += 1

    if toc_row_count != 31 or toc_rows_seen != set(range(1, 32)):
        fail(
            f"contents has {toc_row_count} lesson rows for {len(toc_rows_seen)} distinct lessons; "
            "expected 31"
        )
    if link_model is not None:
        if toc_title_link_count != 31:
            fail(f"only {toc_title_link_count}/31 contents title rows are correctly clickable")
        if toc_page_link_count != 31:
            fail(f"only {toc_page_link_count}/31 contents page numbers are correctly clickable")
    if toc_title_link_count == 31 and toc_page_link_count == 31:
        notes.append(
            "contents: 7 part headings and 31 lesson rows; printed page numbers match PDF "
            "page indices; 31/31 title-row links and 31/31 page-number links resolve to the "
            "matching lesson start"
        )
    sample_numbers = [1, 9, 17, 24, 31]
    notes.append(
        "contents sample page checks: "
        + ", ".join(
            f"L{n:02d}->p.{toc_row_pages.get(n, '?')}" for n in sample_numbers
        )
    )

    # ------------------------------------------------------------------
    # Outline
    # ------------------------------------------------------------------
    try:
        outline = dump_data_outline(pdf)
    except Exception as exc:
        fail(f"could not read PDF outline: {exc}")
        outline = []
    if len(outline) < 38:
        fail(f"PDF outline has only {len(outline)} bookmarks; expected at least 38")

    top_level = [entry for entry in outline if entry.get("level") == 1]
    part_entries = [entry for entry in top_level if entry["title"].startswith("Part ")]
    expected_part_titles = {
        normalize_title(f"Part {roman}: {title}") for roman, title, _first, _last in PARTS
    }
    actual_part_titles = {normalize_title(entry["title"]) for entry in part_entries}
    if actual_part_titles != expected_part_titles:
        fail(
            "top-level Part bookmarks differ: "
            f"missing={sorted(expected_part_titles - actual_part_titles)}, "
            f"extra={sorted(actual_part_titles - expected_part_titles)}"
        )
    if "Contents" not in {entry["title"] for entry in top_level}:
        fail("contents has no top-level PDF bookmark")

    lesson_bookmarks: dict[int, dict[str, Any]] = {}
    for entry in outline:
        if entry.get("level") != 2:
            continue
        match = re.match(r"Lesson\s+(\d{2}):\s+(.*)$", entry["title"])
        if match is None:
            continue
        number = int(match.group(1))
        lesson_bookmarks[number] = entry
        if normalize_title(match.group(2)) != normalize_title(titles[number]):
            fail(
                f"outline Lesson {number:02d} title {match.group(2)!r} != {titles[number]!r}"
            )
        if entry["page"] != start_pages[number]:
            fail(
                f"outline Lesson {number:02d} points to page {entry['page']}, "
                f"expected {start_pages[number]}"
            )
    if set(lesson_bookmarks) != set(range(1, 32)):
        fail(
            f"outline has {len(lesson_bookmarks)}/31 lesson bookmarks; "
            f"missing {sorted(set(range(1, 32)) - set(lesson_bookmarks))}"
        )

    section_counts: dict[int, int] = defaultdict(int)
    section_sequences: dict[int, list[str]] = defaultdict(list)
    current_lesson: int | None = None
    for entry in outline:
        level = int(entry.get("level", 0))
        title = entry["title"]
        if level <= 2:
            match = re.match(r"Lesson\s+(\d{2}):", title) if level == 2 else None
            current_lesson = int(match.group(1)) if match else None
            continue
        if current_lesson is None or level != 3:
            continue
        section_sequences[current_lesson].append(title)
        section_counts[current_lesson] += 1
        if not (start_pages[current_lesson] <= entry["page"] <= start_pages[current_lesson] + 11):
            fail(
                f"section bookmark {title!r} of Lesson {current_lesson:02d} points to "
                f"page {entry['page']}, outside the lesson block"
            )
    for number in range(1, 32):
        actual = section_sequences.get(number, [])
        if actual != SECTION_TITLES:
            fail(
                f"Lesson {number:02d} outline sections differ from the eight expected sections: {actual}"
            )
    total_sections = sum(section_counts.values())
    if len(outline) >= 38 and set(lesson_bookmarks) == set(range(1, 32)):
        notes.append(
            f"outline: {len(outline)} bookmarks total = 1 Contents + 7 parts + 31 lessons + "
            f"{total_sections} section-level bookmarks (8 per lesson)"
        )
        notes.append(
            "outline samples: "
            + ", ".join(
                f"Lesson {n:02d}->p.{lesson_bookmarks[n]['page']}, "
                f"{section_counts[n]} sections"
                for n in sample_numbers
            )
        )

    # ------------------------------------------------------------------
    # Internal links, body lesson-link count
    # ------------------------------------------------------------------
    if link_model is not None:
        broken: list[str] = []
        total_links_all = 0
        content_links = 0
        lesson_page_content_links = 0
        body_lesson_target_links = 0
        lesson_start_pages = set(start_pages.values())
        for page_no in range(1, pdf_page_count + 1):
            for link in link_model.links(page_no):
                total_links_all += 1
                if link["external"]:
                    continue
                if link["target"] is None or not (1 <= link["target"] <= pdf_page_count):
                    broken.append(f"page {page_no}: rect={link['rect']} target={link['target']}")
                    continue
                if link["rect"][3] <= 50:  # running-footer LastPage link
                    continue
                content_links += 1
                if page_no >= first_lesson_page:
                    lesson_page_content_links += 1
                    if link["target"] in lesson_start_pages:
                        body_lesson_target_links += 1
        if broken:
            fail(f"{len(broken)} broken internal link(s), e.g. {broken[:3]}")

        expected_plain_links = 0
        if GENERATED_TEX.exists():
            generated = GENERATED_TEX.read_text(encoding="utf-8")
            expected_plain_links = len(re.findall(r"\\hyperref\[lesson:\d{2}\]", generated))
        if expected_plain_links == 0:
            fail(
                "generated source has no \\hyperref[lesson:NN] plain-text links "
                "(or generated .tex is missing)"
            )
        if body_lesson_target_links < expected_plain_links:
            fail(
                f"only {body_lesson_target_links} lesson-page body links target a lesson start; "
                f"expected at least the {expected_plain_links} converted plain-text references"
            )
        if not broken:
            notes.append(
                f"internal links: 0 broken; {total_links_all} link annotations total, "
                f"{content_links} outside footers, {lesson_page_content_links} on lesson pages; "
                f"{body_lesson_target_links} body links target lesson starts "
                f"({expected_plain_links} plain-text Lesson references converted)"
            )

    # ------------------------------------------------------------------
    # Faithfulness against standalone v2 PDFs
    # ------------------------------------------------------------------
    if not args.skip_v2_compare:
        # The math glyphs use legacy Type 1 Latin Modern fonts.  In one large
        # PDF, pdftotext's ToUnicode fallback can mis-name some math glyphs even
        # though their rendered shapes are identical.  We therefore compare the
        # rendered page bodies (above the footer) rather than trusting that
        # extraction table.  pdftoppm renders grayscale PGM rapidly; Python's
        # standard library is enough to compare the rasters.
        compared_pages = 0
        mismatch_pages: list[str] = []
        antialias_pages = 0
        global_max_delta = 0
        global_max_mean = 0.0
        with tempfile.TemporaryDirectory(prefix="mfa-master-v2-") as scratch:
            scratch_dir = Path(scratch)
            try:
                run(
                    ["pdftoppm", "-r", "72", "-gray", str(pdf), str(scratch_dir / "master")]
                )
            except Exception as exc:
                fail(f"could not rasterize master for v2 comparison: {exc}")
                master_rasters: list[Path] = []
            else:
                master_rasters = sorted(scratch_dir.glob("master-*.pgm"))
                if len(master_rasters) != pdf_page_count:
                    fail(
                        f"pdftoppm produced {len(master_rasters)} master rasters for "
                        f"{pdf_page_count} PDF pages"
                    )
            if len(master_rasters) == pdf_page_count:
                for number in range(1, 32):
                    standalone = V2_DIR / f"lesson-{number:02d}-v2.pdf"
                    if not standalone.exists():
                        fail(f"cannot run v2 fidelity comparison: missing {standalone.name}")
                        break
                    prefix = scratch_dir / f"v2-{number:02d}"
                    try:
                        run(
                            ["pdftoppm", "-r", "72", "-gray", str(standalone), str(prefix)]
                        )
                    except Exception as exc:
                        fail(f"could not rasterize {standalone.name}: {exc}")
                        break
                    standalone_rasters = sorted(scratch_dir.glob(f"v2-{number:02d}-*.pgm"))
                    if len(standalone_rasters) != 12:
                        fail(
                            f"standalone v2 Lesson {number:02d} rasterizes to "
                            f"{len(standalone_rasters)} pages, expected 12"
                        )
                        continue
                    for local_page, standalone_raster in enumerate(standalone_rasters):
                        master_page = start_pages[number] + local_page
                        master_raster = master_rasters[master_page - 1]
                        width, height, master_pixels = read_pgm(master_raster)
                        other_width, other_height, other_pixels = read_pgm(standalone_raster)
                        if (width, height) != (other_width, other_height):
                            fail(
                                f"raster geometry differs for Lesson {number:02d} "
                                f"page {local_page + 1}"
                            )
                            continue
                        # The body text block ends around 91.6% of the page height
                        # (bottom margin 2.5 cm); the footer starts around 95.3%.
                        # Mask below 94% to remove the changed global footer only.
                        body_rows = int(round(height * 0.94))
                        body_length = body_rows * width
                        master_body = master_pixels[:body_length]
                        other_body = other_pixels[:body_length]
                        compared_pages += 1
                        if master_body == other_body:
                            continue
                        max_delta = 0
                        total_delta = 0
                        for left_byte, right_byte in zip(master_body, other_body):
                            if left_byte != right_byte:
                                delta = abs(left_byte - right_byte)
                                total_delta += delta
                                if delta > max_delta:
                                    max_delta = delta
                        mean_delta = total_delta / body_length
                        antialias_pages += 1
                        global_max_delta = max(global_max_delta, max_delta)
                        global_max_mean = max(global_max_mean, mean_delta)
                        # Hyperlinked glyphs rasterize with tiny antialiasing
                        # differences (~64/255 at a handful of edge pixels).
                        # A real glyph/layout change produces much larger deltas.
                        if max_delta > 96 or mean_delta > 0.02:
                            mismatch_pages.append(
                                f"Lesson {number:02d} v2 page {local_page + 1} vs master "
                                f"page {master_page} (max delta {max_delta}/255, "
                                f"mean {mean_delta:.4f})"
                            )
            if mismatch_pages:
                fail(
                    f"{len(mismatch_pages)}/{compared_pages} lesson pages fail the footer-masked "
                    "72 dpi raster comparison: "
                    + "; ".join(mismatch_pages[:8])
                )
            elif compared_pages == 372:
                notes.append(
                    f"v2 fidelity: {compared_pages}/372 lesson pages pass the footer-masked "
                    "72 dpi grayscale raster comparison; "
                    f"{antialias_pages} page(s) differ only by link-glyph raster noise "
                    f"(max delta {global_max_delta}/255, max mean delta "
                    f"{global_max_mean:.4f}/255; tolerance 96 and 0.02)"
                )
            else:
                fail(
                    f"v2 fidelity comparison covered only {compared_pages}/372 lesson pages"
                )

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    ok = not problems and not warning_findings
    print(f"Math for AI v2 master audit: {'PASSED' if ok else 'FAILED'}")
    print(f"PDF: {pdf}")
    print(
        f"pages: {pdf_page_count} = cover 1 + contents {front_pages - 1} + "
        f"{31 * 12} lesson pages"
    )
    print(
        "lesson ranges: "
        + ", ".join(f"{n:02d}:{start_pages[n]}-{start_pages[n] + 11}" for n in range(1, 32))
    )
    for note in notes:
        print(" - " + note)
    if warning_findings:
        print(f"Warning findings ({len(warning_findings)}):")
        for finding in warning_findings[:12]:
            print("  !", finding)
    if problems:
        print(f"Problems ({len(problems)}):")
        for problem in problems:
            print("  !", problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
