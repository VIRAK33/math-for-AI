#!/usr/bin/env python3
r"""Generate the single-file Math for AI v2 master edition.

Reads lessons/v2/lesson-NN-v2.tex without modifying the source files and writes
the complete LaTeX source (preamble + cover + contents + 31 lesson bodies) to
lessons/master/Math-for-AI-v2.tex.

The generator:
  * hoists the shared v2 style, packages and TikZ libraries into one preamble;
  * keeps each lesson's own macros and spacing commands inside a TeX group;
  * resets lesson-local counters and gives every hyperref anchor a lesson prefix;
  * namespaces every local \label and rewrites the matching \ref/\eqref;
  * adds stable lesson:NN anchors, part/lesson bookmarks and a linked contents list;
  * turns plain-text Lesson references in safe running text into internal links.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Callable

MASTER_DIR = Path(__file__).resolve().parent
V2_DIR = MASTER_DIR.parent / "v2"
TEMPLATE = MASTER_DIR / "master-template.tex"
DEFAULT_OUTPUT = MASTER_DIR / "Math-for-AI-v2.tex"
ALL_LESSONS = list(range(1, 32))

# (part label, title, first lesson, last lesson) -- the seven-part course map.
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

LABEL_REF_RE = re.compile(
    r"\\(label|ref|eqref|pageref|autoref|cref|Cref|nameref|vref|Vref)\{([^{}]+)\}"
)
CONCEPT_RE = re.compile(r"\\concept\{(\d{2})\}\{([^{}]*)\}\{([^{}]*)\}")
DECLARE_OP_RE = re.compile(
    r"\\DeclareMathOperator(\*?)\{(\\([A-Za-z@]+))\}\{(.*)\}"
)

# ---------------------------------------------------------------------------
# Plain-text Lesson reference linking
# ---------------------------------------------------------------------------
NUM = r"(?:(?:[12][0-9]|3[01]|0?[1-9])(?!\d))"
WORD_GAP = r"[ \t\r\n~]"
NUM_RE = re.compile(NUM)
PLURAL_RE = re.compile(
    r"(?<![A-Za-z])Lessons(" + WORD_GAP + r"+)("
    + NUM
    + r"(?:(?:--|\u2013|-|,\s*|\s+and\s+)"
    + WORD_GAP
    + r"*"
    + NUM
    + r")*)(?![0-9])"
)
SINGULAR_RE = re.compile(
    r"(?<![A-Za-z])Lesson(" + WORD_GAP + r"+)(" + NUM + r")(?![0-9])"
)

CONTROL_RE = re.compile(r"\\([A-Za-z@]+\*?|.)", re.S)
ENV_BEGIN_RE = re.compile(r"\\begin\{([A-Za-z@*]+)\}")

PROTECTED_ENVS = {
    # maths
    "math", "displaymath", "equation", "equation*", "align", "align*",
    "alignat", "alignat*", "gather", "gather*", "multline", "multline*",
    "flalign", "flalign*", "eqnarray", "eqnarray*",
    # code-like / verbatim / diagrams
    "verbatim", "verbatim*", "Verbatim", "lstlisting", "minted", "comment",
    "tikzpicture", "filecontents", "filecontents*",
}

# Command -> (number of optional arguments, number of required arguments).
# We copy the whole command unchanged so that display text, moving arguments,
# code, labels and existing links are never modified by the plain-ref pass.
SKIP_ARG_SPECS: dict[str, tuple[int, int]] = {
    # existing links and URLs
    "hyperref": (1, 1),
    "href": (0, 2),
    "url": (0, 1),
    "nolinkurl": (0, 1),
    "path": (0, 1),
    "texorpdfstring": (0, 2),
    # labels and cross-references
    "label": (0, 1),
    "ref": (0, 1),
    "eqref": (0, 1),
    "pageref": (0, 1),
    "autoref": (0, 1),
    "cref": (0, 1),
    "Cref": (0, 1),
    "nameref": (0, 1),
    "vref": (0, 1),
    "Vref": (0, 1),
    # moving arguments / titles
    "caption": (1, 1),
    "captionof": (1, 2),
    "section": (1, 1),
    "subsection": (1, 1),
    "subsubsection": (1, 1),
    "paragraph": (1, 1),
    "subparagraph": (1, 1),
    "pdfbookmark": (1, 2),
    "titlespacing": (0, 4),
    "footnote": (1, 1),
    "footnotetext": (1, 1),
    "marginpar": (1, 1),
    "thanks": (0, 1),
    # code-like text and graphics
    "texttt": (0, 1),
    "includegraphics": (1, 1),
    "input": (0, 1),
    "include": (0, 1),
    # citations
    "cite": (1, 1),
    "citep": (1, 1),
    "citet": (1, 1),
    "citealp": (1, 1),
    "citealt": (1, 1),
    "parencite": (1, 1),
    "textcite": (1, 1),
    "bibitem": (1, 1),
}


class MasterError(RuntimeError):
    """A structural problem in a source file or in the generated master."""


def split_comment(line: str) -> tuple[str, str]:
    """Return (code, comment) for one line, respecting escaped percent signs."""
    for i, char in enumerate(line):
        if char != "%":
            continue
        slashes = 0
        j = i - 1
        while j >= 0 and line[j] == "\\":
            slashes += 1
            j -= 1
        if slashes % 2 == 0:
            return line[:i], line[i:]
    return line, ""


def apply_to_uncommented(text: str, func: Callable[[str], str]) -> str:
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        code, comment = split_comment(line)
        out.append(func(code))
        out.append(comment)
    return "".join(out)


def consume_delimited(text: str, pos: int, opening: str, closing: str) -> int:
    """Return the index just after a balanced delimited group starting at pos."""
    if pos >= len(text) or text[pos] != opening:
        raise MasterError(f"expected {opening!r} at offset {pos}: {text[pos:pos+50]!r}")
    depth = 0
    n = len(text)
    while pos < n:
        char = text[pos]
        if char == "\\":
            match = CONTROL_RE.match(text, pos)
            if match is None:
                raise MasterError("trailing backslash while skipping command argument")
            pos = match.end()
            continue
        if opening == "[" and char == "{":
            pos = consume_delimited(text, pos, "{", "}")
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    raise MasterError(f"unterminated {opening}{closing} group at offset {pos}")


def skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in " \t\r\n":
        pos += 1
    return pos


def skip_command_arguments(text: str, pos: int, n_opt: int, n_req: int) -> int:
    pos = skip_whitespace(text, pos)
    for _ in range(n_opt):
        if pos < len(text) and text[pos] == "[":
            pos = consume_delimited(text, pos, "[", "]")
            pos = skip_whitespace(text, pos)
        else:
            break
    for _ in range(n_req):
        pos = skip_whitespace(text, pos)
        if pos >= len(text) or text[pos] != "{":
            raise MasterError(
                f"expected {{...}} argument at offset {pos}: {text[pos:pos+60]!r}"
            )
        pos = consume_delimited(text, pos, "{", "}")
    return pos


def skip_dollar_math(text: str, pos: int) -> int:
    n = len(text)
    if text.startswith("$$", pos):
        pos += 2
        while pos < n:
            if text[pos] == "\\":
                match = CONTROL_RE.match(text, pos)
                pos = match.end() if match else pos + 1
            elif text.startswith("$$", pos):
                return pos + 2
            else:
                pos += 1
        raise MasterError("unterminated $$ display maths")
    pos += 1
    while pos < n:
        if text[pos] == "\\":
            match = CONTROL_RE.match(text, pos)
            pos = match.end() if match else pos + 1
        elif text[pos] == "$":
            return pos + 1
        else:
            pos += 1
    raise MasterError("unterminated $ inline maths")


def make_lesson_link(number_text: str) -> str:
    number = int(number_text)
    if not 1 <= number <= 31:
        raise MasterError(f"cross-reference number outside 01--31: {number_text!r}")
    return f"\\hyperref[lesson:{number:02d}]{{{number_text}}}"


def linkify_plain(segment: str) -> str:
    """Link direct Lesson references in a segment known to be ordinary text."""
    def replace_plural(match: re.Match[str]) -> str:
        gap, number_list = match.group(1), match.group(2)
        linked = NUM_RE.sub(lambda m: make_lesson_link(m.group(0)), number_list)
        return "Lessons" + gap + linked

    segment = PLURAL_RE.sub(replace_plural, segment)

    def replace_singular(match: re.Match[str]) -> str:
        gap, number_text = match.group(1), match.group(2)
        return "Lesson" + gap + make_lesson_link(number_text)

    return SINGULAR_RE.sub(replace_singular, segment)


def link_plain_lesson_refs(text: str) -> str:
    """Rewrite safe plain-text references while copying protected spans verbatim.

    Skipped: comments; inline, display and environment maths; TikZ pictures;
    verbatim/code-like content; section/caption/footnote arguments; existing
    links, \\url, \\texttt, labels and cross-reference commands.  Ordinary
    running text, list items, tables and coloured boxes are processed.
    """
    out: list[str] = []
    buffer: list[str] = []
    n = len(text)
    i = 0

    def flush() -> None:
        if buffer:
            out.append(linkify_plain("".join(buffer)))
            buffer.clear()

    while i < n:
        char = text[i]

        if char == "%":  # an escaped % was already consumed as a control symbol
            flush()
            end = text.find("\n", i)
            end = n if end == -1 else end + 1
            out.append(text[i:end])
            i = end
            continue

        if text.startswith("\\begin{", i):
            env_match = ENV_BEGIN_RE.match(text, i)
            if env_match is not None:
                env = env_match.group(1)
                if env in PROTECTED_ENVS:
                    flush()
                    end_marker = "\\end{" + env + "}"
                    end = text.find(end_marker, env_match.end())
                    if end == -1:
                        raise MasterError(f"missing {end_marker} after offset {i}")
                    end += len(end_marker)
                    out.append(text[i:end])
                    i = end
                    continue
                buffer.append(env_match.group(0))
                i = env_match.end()
                continue

        if text.startswith("\\[", i) or text.startswith("\\(", i):
            flush()
            end_marker = "\\]" if text.startswith("\\[", i) else "\\)"
            end = text.find(end_marker, i + 2)
            if end == -1:
                raise MasterError(f"missing {end_marker} after offset {i}")
            end += 2
            out.append(text[i:end])
            i = end
            continue

        if char == "$":
            flush()
            end = skip_dollar_math(text, i)
            out.append(text[i:end])
            i = end
            continue

        if char == "\\":
            control = CONTROL_RE.match(text, i)
            if control is None:
                raise MasterError(f"trailing backslash at offset {i}")
            name = control.group(1)
            base = name.rstrip("*")
            if base in {"verb", "verb*"}:
                flush()
                delim_pos = control.end()
                if delim_pos >= n:
                    raise MasterError("\\verb without a delimiter")
                delim = text[delim_pos]
                end = text.find(delim, delim_pos + 1)
                if end == -1:
                    raise MasterError("unterminated \\verb")
                end += 1
                out.append(text[i:end])
                i = end
                continue
            if base == "lstinline":
                flush()
                pos = control.end()
                saved = pos
                pos = skip_whitespace(text, pos)
                if pos < n and text[pos] == "[":
                    pos = consume_delimited(text, pos, "[", "]")
                    pos = skip_whitespace(text, pos)
                if pos >= n:
                    raise MasterError("\\lstinline without a delimiter")
                delim = text[pos]
                end = text.find(delim, pos + 1)
                if end == -1:
                    raise MasterError("unterminated \\lstinline")
                end += 1
                out.append(text[i:end])
                i = end
                continue
            if base in SKIP_ARG_SPECS:
                flush()
                n_opt, n_req = SKIP_ARG_SPECS[base]
                end = skip_command_arguments(text, control.end(), n_opt, n_req)
                out.append(text[i:end])
                i = end
                continue
            buffer.append(control.group(0))
            i = control.end()
            continue

        buffer.append(char)
        i += 1

    flush()
    return "".join(out)


# ---------------------------------------------------------------------------
# Source parsing
# ---------------------------------------------------------------------------
def extract_preamble(raw: str, number: int) -> list[str]:
    """Return local preamble statements, dropping packages and hoisted items."""
    local: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.startswith("\\documentclass"):
            continue
        if stripped.startswith("\\usepackage"):
            continue
        if stripped.startswith("\\usetikzlibrary"):
            continue
        if re.fullmatch(r"\\renewcommand\{\\thelesson\}\{\d{2}\}", stripped):
            continue
        if stripped.startswith("\\newcolumntype{L}"):
            continue
        if "\\newcolumntype" in stripped:
            raise MasterError(
                f"L{number:02d}: only the shared column type L is expected; found {stripped!r}"
            )
        if "\\begin{document}" in stripped or "\\end{document}" in stripped:
            continue
        # amsmath's \DeclareMathOperator is preamble-only; \operatorname is
        # available in the document too, so use the equivalent \newcommand
        # inside the lesson group.
        operator = DECLARE_OP_RE.fullmatch(stripped)
        if operator is not None:
            star, name, text = operator.group(1), operator.group(2), operator.group(4)
            op = "\\operatorname" + star
            local.append(f"\\newcommand{{{name}}}{{{op}{{{text}}}}}")
            continue
        local.append(stripped)
    return local


def read_lesson(number: int) -> dict[str, object]:
    path = V2_DIR / f"lesson-{number:02d}-v2.tex"
    if not path.exists():
        raise MasterError(f"missing v2 source: {path}")
    raw = path.read_text(encoding="utf-8")
    if raw.count("\\begin{document}") != 1 or raw.count("\\end{document}") != 1:
        raise MasterError(f"{path.name}: expected exactly one document environment")
    preamble, rest = raw.split("\\begin{document}", 1)
    body, tail = rest.rsplit("\\end{document}", 1)
    if tail.strip():
        raise MasterError(f"{path.name}: unexpected text after \\end{{document}}")
    if not preamble.lstrip().startswith("%"):
        # Not fatal, but the source convention starts with a comment block.
        pass

    title_match = CONCEPT_RE.search(body)
    if title_match is None:
        raise MasterError(f"{path.name}: no \\concept{{NN}}{{title}}{{subtitle}} found")
    concept_number, title, subtitle = title_match.groups()
    if int(concept_number) != number:
        raise MasterError(
            f"{path.name}: \\concept number {concept_number} does not match lesson {number}"
        )
    if not re.fullmatch(r"[\d]{2}", concept_number):
        raise MasterError(f"{path.name}: concept number must be two digits")
    for section in REQUIRED_SECTIONS:
        if section not in body:
            raise MasterError(f"{path.name}: missing required section {section}")
    if r"\newcolumntype" in body:
        raise MasterError(f"{path.name}: unexpected column type in body")

    # Identify labels in uncommented body text and namespace them.
    code_only = apply_to_uncommented(body, lambda code: code)
    labels = re.findall(r"\\label\{([^{}]+)\}", code_only)
    if len(labels) != len(set(labels)):
        raise MasterError(f"{path.name}: duplicate local labels: {sorted(labels)}")
    label_set = set(labels)
    prefix = f"lesson-{number:02d}:"
    for label in labels:
        if label.startswith("lesson:"):
            raise MasterError(f"{path.name}: lesson-level label clashes with generated label")
    n_refs = 0

    def rewrite_code(code: str) -> str:
        nonlocal n_refs

        def replace(match: re.Match[str]) -> str:
            nonlocal n_refs
            command, target = match.group(1), match.group(2).strip()
            if command == "label":
                return f"\\label{{{prefix}{target}}}"
            if target not in label_set:
                raise MasterError(
                    f"{path.name}: \\{command}{{{target}}} has no local label in Lesson {number:02d}"
                )
            n_refs += 1
            return f"\\{command}{{{prefix}{target}}}"

        return LABEL_REF_RE.sub(replace, code)

    namespaced_body = apply_to_uncommented(body, rewrite_code)

    # Plain-text references are linked in ordinary running text only.
    linked_body = link_plain_lesson_refs(namespaced_body)
    n_plain_links = len(re.findall(r"\\hyperref\[lesson:\d{2}\]", linked_body))

    # All local labels should now be namespaced; catch accidental double prefixes.
    final_labels = re.findall(r"\\label\{([^{}]+)\}", linked_body)
    if len(final_labels) != len(labels) or any(
        not label.startswith(prefix) for label in final_labels
    ):
        raise MasterError(f"{path.name}: label namespacing did not round-trip")
    if f"\\label{{lesson:{number:02d}}}" in linked_body:
        raise MasterError(f"{path.name}: source already defines the generated lesson label")

    return {
        "n": number,
        "path": path,
        "title": title,
        "subtitle": subtitle,
        "local_preamble": extract_preamble(preamble, number),
        "body": linked_body.strip(),
        "n_labels": len(labels),
        "n_refs": n_refs,
        "n_plain_links": n_plain_links,
    }


# ---------------------------------------------------------------------------
# LaTeX generation
# ---------------------------------------------------------------------------
def generate_toc(lessons: list[dict[str, object]]) -> str:
    by_number = {int(lesson["n"]): lesson for lesson in lessons}
    # In the complete edition, split after Part III so both contents pages are
    # balanced.  Small --only previews keep the contents on one page.
    split_after_iii = any(n >= 19 for n in by_number)
    lines: list[str] = []
    add = lines.append

    add(r"% ===========================================================================")
    add(r"% CONTENTS -- linked lesson rows and linked page numbers, computed by \pageref")
    add(r"% ===========================================================================")
    add(r"\renewcommand{\mastercontext}{Contents}")
    add(r"\thispagestyle{fancy}")
    add(r"\pdfbookmark[0]{Contents}{contents}")
    add(r"\noindent{\color{steel}\small\bfseries MATH FOR AI \enspace\textperiodcentered\enspace v2 EXPANDED EDITION}\par")
    add(r"\vspace{0.45em}")
    add(r"{\color{navy}\fontsize{34}{40}\selectfont\bfseries Contents}\par")
    add(r"\vspace{0.38em}")
    add(r"{\color{linegray}\hrule height 0.6pt}\par")
    add(r"\vspace{0.50em}")
    add(r"\noindent{\color{notegray}\small Thirty-one lessons in seven parts. Lesson titles and printed page numbers are live links;\\ the PDF bookmark panel mirrors the same structure.}\par")
    add(r"\vspace{0.20em}")

    def add_continuation_heading() -> None:
        add(r"\clearpage")
        add(r"\noindent{\color{navy}\LARGE\bfseries Contents}\enspace{\color{notegray}\small continued}\par")
        add(r"\vspace{0.22em}")
        add(r"{\color{linegray}\hrule height 0.5pt}\par")
        add(r"\vspace{0.30em}")

    for roman, part_title, first, last in PARTS:
        included = [n for n in range(first, last + 1) if n in by_number]
        if not included:
            continue
        add(rf"\tocpart{{Part {roman}}}{{{part_title}}}{{{first:02d}}}")
        for number in included:
            lesson = by_number[number]
            add(rf"\toclesson{{{number:02d}}}{{{lesson['title']}}}")
        if roman == "III" and split_after_iii:
            add_continuation_heading()

    add(r"\vfill")
    add(r"\begin{keybox}[colback=softblue!75, top=8pt, bottom=8pt]")
    add(
        r"\textbf{\color{navy}How to use this edition.} Each lesson begins on a fresh page "
        r"and runs for exactly twelve pages. Use the PDF bookmarks, or click a lesson title "
        r"or its printed page number above, to jump to the lesson start. Direct references "
        r"to other lessons in the running text are live links too. Every footer shows the "
        r"same global page number as this contents list; the cover is page 1 and Lesson 01 "
        r"begins on page \pageref{lesson:01}."
    )
    add(r"\end{keybox}")
    return "\n".join(lines)


def generate_lesson(lesson: dict[str, object], part_start: tuple[str, str] | None) -> str:
    number = int(lesson["n"])
    nn = f"{number:02d}"
    title = str(lesson["title"])
    lines: list[str] = []
    add = lines.append
    add(r"% ===========================================================================")
    add(rf"% LESSON {nn}: {title}")
    add(rf"% Source: lessons/v2/lesson-{nn}-v2.tex (unmodified, 12 pages in v2)")
    add(r"% ===========================================================================")
    add(r"\clearpage")
    if part_start is not None:
        roman, part_title = part_start
        add(rf"\pdfbookmark[0]{{Part {roman}: {part_title}}}{{part.{roman}}}")
    add(r"\begingroup")
    add(rf"\renewcommand{{\thelesson}}{{{nn}}}")
    add(rf"\renewcommand{{\mastercontext}}{{Lesson {nn}}}")
    # Reset every numbered counter used by a lesson.
    for counter in (
        "section", "subsection", "subsubsection", "paragraph", "subparagraph",
        "equation", "figure", "table", "footnote", "mpfootnote", "Hfootnote",
        "Item",
    ):
        add(rf"\setcounter{{{counter}}}{{0}}")
    # Give each lesson's hyperref destinations a private namespace.
    add(rf"\renewcommand{{\theHsection}}{{L{nn}.\arabic{{section}}}}")
    add(rf"\renewcommand{{\theHsubsection}}{{L{nn}.\arabic{{section}}.\arabic{{subsection}}}}")
    add(rf"\renewcommand{{\theHsubsubsection}}{{L{nn}.\arabic{{section}}.\arabic{{subsection}}.\arabic{{subsubsection}}}}")
    add(rf"\renewcommand{{\theHfigure}}{{L{nn}.fig.\arabic{{figure}}}}")
    add(rf"\renewcommand{{\theHtable}}{{L{nn}.tab.\arabic{{table}}}}")
    add(rf"\renewcommand{{\theHequation}}{{L{nn}.eq.\arabic{{equation}}}}")
    add(rf"\renewcommand{{\theHHfootnote}}{{L{nn}.fn.\arabic{{Hfootnote}}}}")
    add(rf"\renewcommand{{\theHmpfootnote}}{{L{nn}.mfn.\arabic{{mpfootnote}}}}")
    add(rf"\renewcommand{{\theHItem}}{{L{nn}.item.\arabic{{Item}}}}")
    # Local prelude retained from this lesson's v2 source, inside the group.
    add(r"% --- local preamble from the v2 source (scoped to this lesson) ---")
    for statement in lesson["local_preamble"]:
        add(statement)
    # Reproduce the reset that LaTeX performs at the start of a standalone
    # document: \normalsize applies the local \linespread and restores the
    # class's font-size-dependent display/list skips.  Those skips were set in
    # the original preamble before \begin{document}, so LaTeX overwrote them
    # there too; applying them here would make the master tighter than v2.
    add(r"\normalsize")
    add(r"% --- stable lesson destination and PDF bookmark ---")
    add(rf"\pdfbookmark[1]{{Lesson {nn}: {title}}}{{lesson.{nn}}}")
    add(r"\phantomsection")
    add(rf"\label{{lesson:{nn}}}")
    add(r"% --- lesson body ---")
    add(str(lesson["body"]))
    add(r"% --- end of lesson: ship every page while the lesson context is active ---")
    add(r"\clearpage")
    add(r"\endgroup")
    return "\n".join(lines)


def build_document(lessons: list[dict[str, object]]) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    for token in ("@@TOC@@", "@@LESSONS@@"):
        if template.count(token) != 1:
            raise MasterError(f"template must contain exactly one {token} line")
    included = {int(lesson["n"]) for lesson in lessons}

    lesson_blocks: list[str] = []
    for number, lesson in zip(sorted(included), lessons):
        part_start = None
        for roman, part_title, first, _last in PARTS:
            if number == first:
                part_start = (roman, part_title)
                break
        lesson_blocks.append(generate_lesson(lesson, part_start))
    lessons_text = "\n\n".join(lesson_blocks)
    return template.replace("@@TOC@@", generate_toc(lessons)).replace(
        "@@LESSONS@@", lessons_text
    )


def parse_only(value: str | None) -> list[int]:
    if value is None:
        return ALL_LESSONS
    numbers: list[int] = []
    for piece in value.split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            number = int(piece, 10)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"not a lesson number: {piece!r}") from exc
        if not 1 <= number <= 31:
            raise argparse.ArgumentTypeError(f"lesson out of range: {number}")
        if number not in numbers:
            numbers.append(number)
    if not numbers:
        raise argparse.ArgumentTypeError("empty lesson selection")
    return sorted(numbers)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        metavar="N,N,...",
        help="development preview: include only the listed lessons (default: all 31)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"generated .tex path (default: {DEFAULT_OUTPUT.name})",
    )
    args = parser.parse_args(argv)
    try:
        numbers = parse_only(args.only)
        lessons = [read_lesson(number) for number in numbers]
        # Keep PARTS ordering even if --only is supplied in a different order.
        lessons.sort(key=lambda item: int(item["n"]))
        document = build_document(lessons)
        output = args.output.resolve()
        output.write_text(document, encoding="utf-8")
    except MasterError as exc:
        print(f"make_master: ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {output}")
    print(f"  lessons: {len(lessons)}")
    print(f"  lines: {len(document.splitlines())}")
    print(f"  labels namespaced: {sum(int(l['n_labels']) for l in lessons)}")
    print(f"  refs/eqrefs rewritten: {sum(int(l['n_refs']) for l in lessons)}")
    print(f"  plain Lesson links added: {sum(int(l['n_plain_links']) for l in lessons)}")
    for lesson in lessons:
        print(
            f"  L{int(lesson['n']):02d}: labels={lesson['n_labels']} "
            f"refs={lesson['n_refs']} plain-links={lesson['n_plain_links']} "
            f"local-preamble-lines={len(lesson['local_preamble'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
