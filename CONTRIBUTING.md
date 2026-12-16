# Contributing to Math for AI Lesson Sheets

## Scope

This repository contains 31 four-page lesson sheets, a two-page Orientation 00, a seven-page
Notation Reference, a compiled book, executable checks, and the `tiny_transformer` reference
project. Contributions should improve correctness, clarity, reproducibility, or accessibility
without changing the four-page format of Lessons 01–31.

## Development Setup

From the repository root:

```bash
python3 -m pip install -r requirements.txt
cd build
python3 run_all.py
```

The PDF build requires either `pdflatex` with TeX Live, or Tectonic 0.17 or newer, together with
`pdfunite` and `pdfinfo`.

```bash
cd lessons
./build.sh all
./build.sh book
```

## Editing a Lesson

1. Read `lessons/lesson-template.tex` and the existing lesson before editing it.
2. Keep the six-part structure: motivating example, conceptual overview, summary of formulas,
   practice exercises with solutions, checklist, and implementation task.
3. Run the lesson's check from `build/` and confirm that the lesson still has four pages.
4. Rebuild the book with `./build.sh book`.
5. Run the full check suite with `python3 build/run_all.py`.

## Headings and Style

Use formal academic wording. Standard section headings are:

- `Motivating example`
- `Conceptual overview`
- `Summary of formulas`
- `Practice exercises`
- `Solutions`
- `Checklist ...`

Avoid contractions, rhetorical questions, and colloquial labels in headings. Keep the existing
notation macros and typographic conventions from `lessons/lesson.sty`.

## Third-Party Material

Do not add copyrighted books, papers, images, or datasets unless their licenses permit
redistribution in this repository. Cite external sources instead of copying them. Confirm the
provenance of every added asset.

## License

By contributing, you agree that your original contributions are licensed under the MIT License
in `LICENSE`. Third-party material remains subject to its own terms.
