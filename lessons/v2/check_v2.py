#!/usr/bin/env python3
"""Structural and page-budget checks for every v2 lesson present in this directory."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Discover converted lessons automatically so each rollout batch is checked as it lands.
LESSONS = tuple(
    sorted(int(path.name.split("-")[1]) for path in ROOT.glob("lesson-??-v2.tex"))
)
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


def page_count(pdf: Path) -> int | None:
    if not pdf.exists():
        return None
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    match = re.search(r"^Pages:\s+(\d+)", info, re.M)
    return int(match.group(1)) if match else None


def check_lesson(n: int) -> list[str]:
    problems: list[str] = []
    tex = ROOT / f"lesson-{n:02d}-v2.tex"
    pdf = ROOT / f"lesson-{n:02d}-v2.pdf"
    script = ROOT / "figures" / f"make_lesson{n:02d}.py"
    if not tex.exists():
        return [f"L{n:02d}: missing {tex.name}"]
    if not script.exists():
        problems.append(f"L{n:02d}: missing figure generator {script.name}")
    source = tex.read_text()
    pages = page_count(pdf)
    if pages is None:
        problems.append(f"L{n:02d}: missing {pdf.name}")
    elif not 8 <= pages <= 12:
        problems.append(f"L{n:02d}: {pages} pages, expected 8–12")

    for required in REQUIRED_SECTIONS:
        if required not in source:
            problems.append(f"L{n:02d}: missing section {required}")

    required_envs = (
        "objectivesbox",
        "misconceptionbox",
        "practice",
        "solutionbox",
        "keybox",
    )
    for env in required_envs:
        if rf"\begin{{{env}}}" not in source:
            problems.append(f"L{n:02d}: missing {env} environment")

    figures = len(re.findall(r"\\begin\{figure\}", source))
    if figures < 3:
        problems.append(f"L{n:02d}: only {figures} figure floats; expected at least 3")

    practice = re.search(
        r"\\begin\{practice\}(.*?)\\end\{practice\}", source, re.S
    )
    n_ex = len(re.findall(r"\\exercise\{", practice.group(1))) if practice else 0
    if n_ex < 7:
        problems.append(f"L{n:02d}: only {n_ex} exercises; expected at least 7")

    solutions = re.search(
        r"\\begin\{solutionbox\}(.*?)\\end\{solutionbox\}", source, re.S
    )
    n_sol = len(re.findall(r"\\item\b", solutions.group(1))) if solutions else 0
    if n_sol < n_ex:
        problems.append(f"L{n:02d}: {n_sol} solution items for {n_ex} exercises")

    for path in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source):
        resolved = ROOT / (path if path.endswith(".pdf") else path + ".pdf")
        if not resolved.exists():
            problems.append(f"L{n:02d}: missing figure file {path}")
    return problems


def main() -> int:
    problems: list[str] = []
    for n in LESSONS:
        problems.extend(check_lesson(n))
    if problems:
        print("v2 pilot audit: FAILED")
        for problem in problems:
            print(" -", problem)
        return 1
    print("v2 pilot audit: PASSED")
    print(f" - {len(LESSONS)}/{len(LESSONS)} lessons compile to 8–12 pages")
    print(" - required sections, boxes, figure counts, exercises and solutions present")
    print(" - every included figure PDF exists")
    return 0


if __name__ == "__main__":
    sys.exit(main())
