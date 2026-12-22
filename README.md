# Math for AI Lesson Sheets: Sources and Build System

Everything behind the course: LaTeX sources, the style file, the TikZ figures, the build scripts,
the compiled PDFs, a runnable check for every lesson, and the slide-deck generator from the earlier
stage.

- **Single-file v2 master — 375 pages:** cover + two-page clickable contents + all 31 expanded
  v2 lessons in 12-page blocks, with continuous global page numbers, 287 PDF bookmarks and
  linked cross-lesson references (`lessons/master/Math-for-AI-v2.pdf`, local build output)
- **v2 preview — 372 pages:** all 31 expanded lessons, each 12 pages and 149 numbered figures
  (`lessons/v2/Math-for-AI-v2-Preview.pdf`, local build output)
- **Khmer edition — complete:** all 31 lessons translated into formal Khmer with Google Sans
  typesetting, a 139-entry bilingual glossary and a **383-page single-file Khmer book**:
  [`Math-for-AI-v2-Khmer.pdf`](lessons/khmer/Math-for-AI-v2-Khmer.pdf)
  ([source and build notes](lessons/khmer/README.md))
- **Legacy 134-page edition**: 1 cover + 2-page Orientation 00 + 7-page Notation Reference +
  31 four-page lesson sheets, with verified errata backported
- **Orientation 00** maps every box on a sheet, demonstrates how to read a formula, and gives the
  notation key and completion criteria. It has no build check.
- **Notation Reference** lists every sign used in Lessons 01–31, how to read it, what it means and
  the lesson/page where it appears. It has no build check.
- Every lesson sheet 01–31 ends with an **Implementation task (30 min)** block — one file, one number that proves
  it works, one symptom that means it doesn't
- Visual language copied from the reference sheet ("Concept 3: Counting Pairs Along a Diagonal")

---

## Upload policy

This branch is the Khmer edition. **Only the final combined Khmer PDF,
[`lessons/khmer/Math-for-AI-v2-Khmer.pdf`](lessons/khmer/Math-for-AI-v2-Khmer.pdf), is uploaded.**
All individual lesson PDFs, cover, Orientation 00, glossary, figure art and preview PDFs are
generated locally by `./build.sh all` and ignored by Git. The English master and legacy PDFs
inherited from `main` are not part of this branch's upload; their source files remain available
for reference. Full build instructions are in [`lessons/khmer/README.md`](lessons/khmer/README.md).

---

## 1. Repository Layout

```
lessons/
  lesson.sty               the whole visual system (colours, boxes, headings, footer, buildbox)
  00-front.tex             cover + two-column contents + reading guide
  lesson-00.tex            Orientation 00: how to read the sheets (2 pages, no check)
  notation.tex             Notation Reference: every sign by theme + lesson/page (7 pages, no check)
  lesson-01.tex … 31.tex   each ends with its implementation block
  lesson-template.tex      empty 4-page skeleton — start a new sheet from this
  build.sh, Makefile       compile individual files, all sheets, or the book
  *.pdf                    compiled output (cover + orientation + notation + 31 sheets + 134-page book)
build/
  BUILD.md                 the specification: 5 checkpoints, 31 steps, applied track, optional capstone
  run_all.py               runs every check; currently 31/31
  checks/s01..s31.py       one check per sheet, each asserting against the likely mistake
  capstone/                stub for sheet 26
  tiny_transformer/        applied reference project for sheets 27-31
deck/
  gen.py, gen2.py          the Feishu Slides generator (26-page dark-themed deck)
  slide-01..26.xml         the XML that was pushed
  references.json          slide → image mapping
assets/                    the 8 base figures used by the deck
assets/fonts/GoogleSans/   vendored OFL variable Google Sans fonts (source for the Khmer static faces)
lessons/v2/               all 31 expanded v2 lessons, 123 generated vector PDFs, shared style and checks
lessons/master/           true single-file v2 master generator, build, audit and 375-page PDF
lessons/khmer/            full Khmer edition: 31 lessons, Orientation 00, 139-term glossary, figures/fonts/tools
```

The sheets do not depend on `deck/` or `assets/`: every figure in them is TikZ, so `lessons/` is
self-contained.

---

## 2. Building the Lesson PDFs

Requirements: TeX Live with `pdflatex`, or Tectonic 0.17+, plus `pdfunite` and `pdfinfo`.
One pass is enough — no cross-references or citations.

```bash
cd lessons
./build.sh 14      # one sheet
./build.sh 0       # Orientation 00 (2 pages)
./build.sh notation # Notation Reference (7 pages)
./build.sh all     # cover + orientation + notation + all 31 sheets
./build.sh book    # pdfunite -> Math-for-AI-Lesson-Sheets.pdf
```

or `make`, `make book`, `make pages`, `make clean`.

Expanded v2, the single-file master and the Khmer edition build from their own directories with
Tectonic 0.17+ (no TeX Live installation required):

```bash
export TECTONIC_CACHE_DIR="${TMPDIR:-/tmp}/tectonic-cache-v2"
(cd lessons/v2 && ./build.sh book)      # 372-page preview, rebuilt from the 31 lesson sources
(cd lessons/master && ./build.sh)       # single-file 375-page master + audit
(cd lessons/khmer && ./build.sh all)    # complete Khmer edition + combined book
```

The master generator reads the unmodified v2 lessons and writes one LaTeX document plus a
cover and clickable contents; it does not use `pdfunite`. See
[`lessons/master/README.md`](lessons/master/README.md) for architecture and the global
page-number, contents, bookmark and link semantics.

**Page count is part of the spec:** lessons 01–31 are 4–6 pages; Orientation 00 is 2 pages, the
Notation Reference is 7 pages and the cover is 1. After every edit:

```bash
pdfinfo lesson-14.pdf | awk '/Pages/{print $2}'
```

---

## 3. Running the Build Checks

Install the Python dependencies from the repository root:

```bash
python3 -m pip install -r requirements.txt
```

Then run the checks:

```bash
cd build
python3 run_all.py             # 31/31
python3 run_all.py 06 14 24    # a subset
make check
```

Dependencies: `numpy`; `torch` for S06, S20 and S27-S31. S06 and S20 skip themselves if torch
is missing; the applied checks S27-S31 require it.
No test framework — each check is asserts that pass or raise.

**Checkpoints** (run before starting the next part):

| | Sheets | Proves |
|---|---|---|
| I. Shapes and attention | 01–06 | you can move a tensor through a block and match PyTorch |
| II. Your own autodiff | 07–11 | your backward passes survive a gradient check |
| III. The objective | 12–18 | probability → loss, computed two ways that agree |
| IV. Training | 19–26 | optimisers, stability, metrics, capstone contract |
| V. Applied | 27–31 | byte tokenisation, causal masking, training, KV-cache generation and held-out evaluation |

---

## 4. Style File Reference

`lesson.sty` is the only thing to keep the look consistent. Never restyle a single sheet.

| Macro | Use |
|---|---|
| `\concept{N}{Title}{subtitle}` | Sheet header. Keep the title under ~48 characters or it wraps. |
| `\section` / `\subsection` | "1. Motivating example", "1.1. Step 1: …" |
| `formbox` | Centred formula in a rounded blue frame — for the equation a step is about. |
| `keybox` | Soft-blue fill — "the one thing to remember", and the closing checklist. |
| `answerbox` | White, blue frame, "Answers" title on the top-left border. |
| `buildbox` | Amber block at the end: **Implementation task**, **Verification**, **Failure symptom**. |
| `\figcap{n}{text}` / `\tabcap{n}{text}` | Grey "Figure n:" / "Table n:" captions, placed after. |
| `\gcell{x}{y}{colour}{content}` | One rounded cell of a grid. Colours: `cellpink cellorange cellgold celllime cellgreen cellteal cellblue cellpurple`. |
| `practice`, `\exercise{text}{easy\|medium\|hard}` | Exercise list; difficulty right-aligned in grey. |
| `\thelesson{N}` | Footer text. Must be in the preamble. |

Palette: `navy #1B3A63`, `steel #2E5C9A`, `tabhead #DCE4F0`, `boxblue #2F6DB5`, `notegray #5B6675`,
`softblue #F2F6FC`, build box `amberfill #FDF6E7` / `amberrule #C0892F`.

**Length knobs** (in `lesson.sty`): `margin` in `geometry`, `\linespread{1.22}`, `\parskip{0.62em}`,
`\abovedisplayskip{9pt}`. Raising `\linespread` to 1.3 adds roughly half a page per sheet. Tune these
before cutting content — the 4-page rhythm is what makes the set uniform.

---

## 5. Adding a Lesson Sheet

1. `cp lessons/lesson-template.tex lessons/lesson-32.tex`
2. Set `\thelesson{32}` and `\concept{32}{Title}{subtitle}`.
3. Fill the six blocks **in this order** (the order is the pedagogy):
   *Motivating example* (3–4 numbered steps) · *Second example* · *Conceptual overview*
   (when to use / the idea / keybox / why it works) · *Summary of formulas* · *Practice exercises*
   (5) · *Solutions* + *Checklist*.
4. Add the amber `buildbox`: file, check, failure symptom.
5. Add `checks/s32.py` with `NAME` and `run()`; `python3 run_all.py 32` must pass.
6. `./build.sh 32`, confirm 4 pages, then add the sheet to the contents in `00-front.tex`.

### Common Formatting Pitfalls

- **Number-only tables drift.** `tabular` centres digits under a header whose label differs in width,
  so columns look shifted. Draw pure-number tables in TikZ on a fixed grid (see `lesson-14`):

  ```latex
  \begin{tikzpicture}[x=1cm,y=0.62cm,font=\small]
    \node[anchor=west] at (0.55,0) {$s$};
    \foreach \k/\a in {1/0,2/1,3/2,4/3,5/4,6/5,7/6}{\node at (1.9+0.85*\k,0) {$\a$};}
    \draw[line width=0.7pt] (0.55,0.45)--(8.6,0.45);
  \end{tikzpicture}
  ```

- **Long `\concept` titles wrap.** Prefer concise titles of roughly 45 characters or fewer, and
  check the compiled sheet.

### Coloured Diagonal Grid Macro

```latex
\begin{tikzpicture}[x=1cm,y=1cm,font=\scriptsize]
  \foreach \x in {0,1,2,3}{\foreach \y in {0,1,2,3}{
    \pgfmathtruncatemacro{\s}{\x+\y}
    \ifcase\s
      \def\col{cellpink}\or\def\col{cellorange}\or\def\col{cellgold}\or\def\col{celllime}%
      \or\def\col{cellgreen}\or\def\col{cellteal}\or\def\col{cellblue}%
    \fi
    \gcell{\x}{\y}{\col}{$s=\s$}}}
  \foreach \x in {0,1,2,3}{\node at ({1.62*\x+0.75},{-0.4}) {$x=\x$};}
  \foreach \y in {0,1,2,3}{\node at ({-0.55},{1.02*\y+0.46}) {$y=\y$};}
\end{tikzpicture}
```

`\gcell` places a 1.5 × 0.92 cm rounded cell at `(1.62x, 1.02y)`; the gap is the white grout.

---

## 6. Lesson Index

Start with Orientation 00 ([source](lessons/lesson-00.tex), local build output `lessons/lesson-00.pdf`): the
two-page map of the boxes, notation and definition of done. It has no check and is not part of the
31-lesson count.

Keep the [Notation Reference](lessons/notation.tex) (local build output `lessons/notation.pdf`) beside it: it has
every sign used in Lessons 01–31, organised by theme, with a plain-language reading, its meaning,
and the lesson/page where it appears (`L06 p2` means Lesson 06, page 2). It also has no check.

| # | File | Topic | Build |
|---|---|---|---|
| | **I. Linear Algebra** | | |
| 1 | lesson-01 | Tensors and Shapes | `shape.py` |
| 2 | lesson-02 | Matrices as Linear Transformations | `act.py` |
| 3 | lesson-03 | Linear Algebra Objects and Shape Rules | `rules.py` |
| 4 | lesson-04 | Eigenvalues and Eigenvectors | `power.py` |
| 5 | lesson-05 | SVD and Low-Rank Matrix Approximation | `lora.py` |
| 6 | lesson-06 | Embeddings and Scaled Dot-Product Attention | `attention.py` |
| | **II. Calculus** | | |
| 7 | lesson-07 | The Chain Rule | `chain.py` |
| 8 | lesson-08 | Elementary Differentiation Rules | `value.py` |
| 9 | lesson-09 | Backpropagation with a Single Parameter | `one_weight.py` |
| 10 | lesson-10 | Backpropagation in a Two-Layer Network | `mlp_bp.py` |
| 11 | lesson-11 | Gradients of Common Neural Network Layers | `layers_bp.py` |
| | **III. Probability** | | |
| 12 | lesson-12 | Random Variables and Summary Statistics | `counts.py` |
| 13 | lesson-13 | Probability Distributions and Loss Functions | `dists.py` |
| 14 | lesson-14 | Joint Distributions on a Discrete Grid | `joint.py` |
| 15 | lesson-15 | Conditioning, Independence, and Bayes' Theorem | `bayes.py` |
| 16 | lesson-16 | Expectation, Variance, and Sampling Distributions | `sample.py` |
| 17 | lesson-17 | Maximum Likelihood and Cross-Entropy | `ce.py` |
| 18 | lesson-18 | Entropy and Kullback--Leibler Divergence | `kl.py` |
| | **IV. Optimisation** | | |
| 19 | lesson-19 | Gradient Descent | `gd.py` |
| 20 | lesson-20 | Gradient Methods: SGD, Momentum, Adam, AdamW | `adam.py` |
| 21 | lesson-21 | Convexity, Curvature, and Saddle Points | `landscape.py` |
| 22 | lesson-22 | Regularisation and Generalisation | `reg.py` |
| | **V. Supporting Topics** | | |
| 23 | lesson-23 | Numerical Stability | `stable.py` |
| 24 | lesson-24 | Evaluation Metrics | `metrics.py` |
| | **VI. Integration and Practice** | | |
| 25 | lesson-25 | The Training Loop: Computation and Memory | `train.py` |
| 26 | lesson-26 | An Eight-Week Study Plan | `capstone/` |
| | **VII. Applied Machine Learning** | | |
| 27 | lesson-27 | From Text to Tensors | `tokenizer.py`, `data.py` |
| 28 | lesson-28 | The Causal Transformer Block | `model.py` |
| 29 | lesson-29 | Training a Language Model | `train.py` |
| 30 | lesson-30 | Generation and Inference | `generate.py` |
| 31 | lesson-31 | Evaluating a Generative Model | `evaluate.py` |

The code column for sheets 27–31 names modules in `build/tiny_transformer/`. That package is a
CPU-friendly reference implementation and quickstart; see its [README](build/tiny_transformer/README.md)
for commands, the parameter count and scope limits. It does not depend on the deck or on the sheet 26
capstone.

Values to verify after any edit:

- L9 — `x=2, w=3, y=7` → gradient `−2`, `w → 3.2`, loss `0.5 → 0.18`
- L10 — `δ₂ = −2`; corrected update gives `h=(1.04,2.04)`, `ŷ=3.1824`, loss `2 → 1.65183488`
- L14 — counts `1,2,3,4,3,2,1`, total weight `48`, `c = 1/48`
- L19 — `η = 0.1` converges, `1.0` oscillates, `1.1` diverges
- L20 — Adam first step `0.9`, AdamW `0.899`
- L24 — TP 40 / FP 10 / FN 20 / TN 930 → `.97 / .80 / .667 / .727`
- L25 — tied total 123,334,656 parameters; 4096 tokens/step; 3.031 × 10¹² linear + 0.232 × 10¹² attention FLOPs/step; 2,466,693,120 training tokens ≈ 5.07 h at 10¹⁴ FLOP/s
- L28 — default TinyGPT: V=256, T=64, d=64, L=2 → exactly 135,808 parameters
- L31 — probabilities [0.5, 0.25, 0.8, 0.4] → NLL 0.8047, perplexity √5 ≈ 2.236

---

## 7. Slide Deck (Earlier Stage)

`deck/` holds the generator for the 26-page Feishu Slides presentation:

- `gen.py` / `gen2.py` build `slide-NN.xml`, pushed with `lark-cli slides +add-slide`.
- `references.json` maps slide → asset.

Editing the presentation now means re-reading the live deck first (`lark-cli slides +xml-get`); the XML here is
the *input* to a push, not a mirror of the remote state.

---

## 8. Capstone Proposal

**Controlled-quality listing-copy generator, Khmer + English.** Two quality levels, an automatic
scorer, a demo, a blind panel. Details and pass numbers in `build/BUILD.md` §5. It is optional and
is not used by the Part VII lessons. At present it exists only as that plan and a toy contract check.

It is the same artefact as the thesis stimulus set, which is why it was chosen: generate copy at a
known quality level, verify the manipulation with the scorer, then run the consumer experiment on it.

---

## 9. License and Third-Party Material

The original lesson text, figures, compiled PDFs, documentation, and code in this repository are
released under the [MIT License](LICENSE). Contribution guidelines are in
[CONTRIBUTING.md](CONTRIBUTING.md).

Third-party material is not covered by that license. In particular, `mml-book.pdf` is a local
reference copy of *Mathematics for Machine Learning* by Deisenroth, Faisal, and Ong; it is excluded
by `.gitignore` and should not be redistributed without permission. Confirm the provenance and
redistribution rights of slide-deck images and any other external assets before publishing them.

---

## 10. Expanded v2 Set (All 31 Lessons)

The redesign lives in [`lessons/v2/`](lessons/v2/README.md). **All 31 lessons are converted:**
the pilot (01, 09, 17, 21, 28), Rollout Batch 1 (02–08), Rollout Batch 2 (10–16, 18), Rollout
Batch 3 (19, 20, 22–27), and Rollout Batch 4 (29–31). Each is **12 pages**, with prerequisites and
learning objectives, full derivations, worked examples with intermediate states, common
misconceptions, seven exercises with complete worked solutions, and **149 numbered figures** in
total (121 embedded vector PDFs generated by reproducible Python scripts, plus TikZ diagrams).
The combined `Math-for-AI-v2-Preview.pdf` (local build output) is **372 pages**.

The original 31-sheet set keeps its four-page pagination and the combined book remains 134 pages.
Mathematical errors found during conversion are recorded in
[`lessons/v2/CORRECTIONS.md`](lessons/v2/CORRECTIONS.md); verified corrections are backported to
the original sheets and the corresponding checks assert them. The single-file
[master edition](lessons/master/README.md) is now built: **375 pages** = cover (page 1) +
clickable contents (pages 2–3) + 31 × 12 lesson pages (pages 4–375). It is one native LaTeX
compile, not a PDF merge. The footer reads `Page X of 375` throughout; its contents rows and
page numbers link to each lesson, the outline has **287 bookmarks** (Contents, 7 parts, 31
lessons, 248 section-level entries), and 391 plain-text `Lesson NN` references are converted
to internal links where safe. All 372 lesson pages were checked by footer-masked raster
comparison with the standalone v2 PDFs. Orientation 00 and the Notation Reference are not yet
part of the English master; the Khmer pilot includes a newly written Orientation 00 for the
v2 lesson structure.

---

## 11. Khmer Edition (Complete)

This Khmer edition lives on the dedicated **`khmer` branch**; `main` contains the English
course and master only. The final combined Khmer book is the single tracked/uploaded PDF;
individual lesson, cover, glossary, figure and preview PDFs are local build outputs—run
`./build.sh all` to recreate them.

[`lessons/khmer/`](lessons/khmer/README.md) builds a complete Khmer edition from the expanded
English lessons rather than translating the compressed legacy sheets. **All 31 lessons are
translated** (8–12 pages each), with Orientation 00, a 139-entry bilingual glossary and a
single-file book generated by `./build.sh all`. The combined book has a formal cover and
clickable contents, global page numbering and PDF bookmarks; draft/pilot wording and edition
labels were removed from the reader-facing cover, headers, footers and metadata.

**Fonts.** The user requested Google Sans. Google Sans v14.000 includes Khmer glyphs and
`khmr` OpenType shaping and is redistributed under the SIL Open Font License 1.1. Static
faces (Regular, Bold, Italic, Bold Italic) are bundled in
[`lessons/khmer/fonts/`](lessons/khmer/fonts/OFL.txt), derived from the OFL variable fonts
in [`assets/fonts/GoogleSans/`](assets/fonts/GoogleSans/OFL.txt). Google Sans is used for
Khmer and Latin prose, headings, tables, captions and footers; mathematical formulas remain
in Latin Modern Math, so symbols and equation digits do not depend on the text font. The
main family serves Latin/UI text. Under XeTeX/Tectonic its default script mapping does not
apply Khmer coeng stacking, so `ucharclasses` routes Khmer runs to `\khmerfont` — the
**same Google Sans files** loaded with `Script=Khmer` at all four weights. There is no
second text typeface. XeTeX also enables ICU `km` line breaking and disables hyphenation of
English terms.

**Terminology.** Khmer prose retains established English technical terms in Latin script
(for example `tensor`, `shape`, `axis`, `embedding`, `softmax`, `gradient`), explained in
Khmer in the 139-entry bilingual glossary: English term | Khmer explanation | usage note.
Formulas, numerical values, examples, exercises and solutions stay faithful to the English
v2 source. Captions and figure labels are translated using font-free vector art with native
Google Sans/TikZ text overlays. A Khmer mathematical editor should proofread terminology and
register before classroom release.
