# Math for AI v2 — Khmer Pilot

This directory holds the **Khmer-language pilot** built from the expanded (`v2`) lessons. The
pilot keeps Khmer prose in formal academic Khmer while retaining standard English technical
terms in Latin script, with a bilingual glossary. The pilot is complete: **22 pages** in the
combined [`Khmer-Pilot-v2.pdf`](Khmer-Pilot-v2.pdf).

## Contents and status

| File | What it is | Pages | Status |
|---|---|---:|---|
| [`cover-khmer.pdf`](cover-khmer.pdf) | Bilingual pilot cover with Khmer/English title and pilot contents | 1 | built |
| [`orientation-00-khmer.pdf`](orientation-00-khmer.pdf) | New Orientation 00 explaining the v2 12-page lesson structure, study routine, prerequisites, formula reading, notation and completion criteria | 5 | built |
| [`lesson-01-khmer.pdf`](lesson-01-khmer.pdf) | Full Khmer edition of Lesson 01, Tensors and Shapes: objectives, derivations, worked examples, misconceptions, seven exercises and complete solutions, concept map/checklist, four translated figures | 12 | built |
| [`glossary-khmer-en.pdf`](glossary-khmer-en.pdf) | Bilingual glossary: 42 terms (38 used in Orientation/Lesson 01 + 4 related terms for later lessons) | 4 | built |
| [`Khmer-Pilot-v2.pdf`](Khmer-Pilot-v2.pdf) | Combined pilot: cover → Orientation 00 → Lesson 01 → glossary | **22** | built |

The combined book is assembled with `pdfunite` in the order above. Lesson 01 occupies combined
pages 7–18. `./build.sh all` rebuilds and unites the components and runs the checks.

## Pilot scope

- **Orientation 00 is new**, not a translation of the old four-page sheet. It explains the nine
  parts of the v2 lesson (objectives box, visual intuition, concept and derivation, worked
  example, second example and limiting case, misconceptions, practice exercises, complete
  solutions, concept map/checklist), how to study, prerequisites, how to read notation and
  formulas (with a worked dense-layer reading and a notation table), and completion criteria.
- **Lesson 01 is a full Khmer translation** of the English v2 lesson, not a summary. All
  equations, shapes, counts, tables, worked steps, exercises and solution values are preserved.
  Its four numbered figures (conceptual tensor/axis views, annotated shapes, parameter-count
  charts and procedure diagrams) were recreated inline in TikZ with translated labels
  (Kantumruy Pro for Khmer, Google Sans for Latin/UI). The original English vector figures are
  not embedded here.
- **Glossary** columns are `English term | Khmer explanation (ការពន្យល់ជាភាសាខ្មែរ) | Usage note
  (កំណត់សម្គាល់ការប្រើប្រាស់)`. English terms stay in Latin script. The last four entries
  (chain rule, backpropagation, entropy/cross-entropy, gradient descent) are related terms for
  upcoming lessons.
- **Not included yet:** Khmer Lessons 02–31 and a Khmer Notation Reference. The English master
  has its own cover and clickable contents; the Khmer pilot is intentionally only this sample.

## Typography and font setup

- **Engine:** Tectonic 0.17+ (XeTeX) with `fontspec`, `unicode-math` and `longtable`. Do **not**
  compile with pdfLaTeX: Khmer shaping and line breaking need XeTeX.
- **Text fonts:** Google Sans is the main/sans family for Latin prose, digits, English technical
  terms, headings, box titles, captions, tables, cover and footers. Khmer text (Unicode block
  U+1780–U+17FF) is automatically switched at character level to **Kantumruy Pro** (with true
  Regular, Bold, Italic and Bold Italic faces). Both families live in `fonts/`; the routing is
  automatic, so `.tex` sources need no per-run Khmer markup.
- **Math font:** Latin Modern Math (`latinmodern-math.otf`) via `unicode-math`. Formulas and
  equation digits remain in the math font; ordinary prose and table digits use Google Sans.
- **No legacy text fonts:** `lesson-v2-khmer.sty` is a Khmer adaptation of
  `lessons/v2/lesson-v2.sty`; the T1 `fontenc`/`lmodern` setup was removed. Original v2 files
  are untouched.
- **Code identifiers:** Lesson 01 uses a local `\code` macro in bold Google Sans instead of
  `\ttfamily`. `\ttfamily` remains available as Latin Modern Mono fallback, but the current
  documents do not embed a monospace face. PDFs embed Google Sans Regular/Bold, Kantumruy Pro
  Regular/Bold and Latin Modern Math (the combined book has additional subset records; all pass
  the allow-list). The italic faces of both families are installed and embedding-tested but are
  not used by the current documents.

### Google Sans: static instances and licence

The upstream fonts are the OFL variable fonts in
[`../../assets/fonts/GoogleSans/`](../../assets/fonts/GoogleSans/):

- `GoogleSans-Variable.ttf` — wght 400–700, Khmer + Latin coverage, `khmr` GSUB
- `GoogleSans-Italic-Variable.ttf` — italic variable counterpart
- `OFL.txt` — SIL Open Font License 1.1

Under Tectonic 0.17.0, XeTeX/fontspec cannot reliably select the `wght` axis (`Weight=700`
produces *Unknown feature* and the bold slot embeds the 400 instance). The pilot therefore uses
**static instances** generated from the same OFL fonts with fontTools 4.61.1:

```bash
V=../../assets/fonts/GoogleSans
python3 -m fontTools.varLib.instancer "$V/GoogleSans-Variable.ttf" \
  wght=400 opsz=18 GRAD=0 --static --update-name-table -o fonts/GoogleSans-Regular.ttf
python3 -m fontTools.varLib.instancer "$V/GoogleSans-Variable.ttf" \
  wght=700 opsz=18 GRAD=0 --static --update-name-table -o fonts/GoogleSans-Bold.ttf
python3 -m fontTools.varLib.instancer "$V/GoogleSans-Italic-Variable.ttf" \
  wght=400 opsz=18 GRAD=0 --static --update-name-table -o fonts/GoogleSans-Italic.ttf
python3 -m fontTools.varLib.instancer "$V/GoogleSans-Italic-Variable.ttf" \
  wght=700 opsz=18 GRAD=0 --static --update-name-table -o fonts/GoogleSans-BoldItalic.ttf
cp "$V/OFL.txt" fonts/OFL.txt
```

Result: genuine Regular, Bold, Italic and Bold Italic Google Sans (no `AutoFakeBold`), family
name `Google Sans`. The licence is copied to [`fonts/OFL.txt`](fonts/OFL.txt); the static
instances are redistributed under the same OFL. Italic faces are installed and embedding-tested
for future use; the current documents use Regular and Bold.

**Shaping note for maintainers:** load Google Sans **without** `Script=Khmer`. With Google Sans,
XeTeX's default shaping path produced correct Khmer coeng clusters in tests, whereas passing
`Script=Khmer` explicitly mis-shaped clusters (Tectonic 0.17.0). In the current pilot Google Sans
is therefore used only for Latin/UI text, and `Script=Khmer` is applied only to Kantumruy Pro.
(A font binary check shows Google Sans does contain the `khmr` GSUB/GPOS tables; this is an
engine/option interaction, not missing shaping data.)

### Kantumruy Pro: Khmer font and licence

- `fonts/KantumruyPro-Regular.ttf`, `KantumruyPro-Bold.ttf`, `KantumruyPro-Italic.ttf`,
  `KantumruyPro-BoldItalic.ttf` — static v1.002 instances of **Kantumruy Pro**
  (© 2022 The Kantumruy Project Authors), copied from the static OFL release installed on the
  build machine. Upstream: <https://github.com/googlefonts/kantumruy>. They have no `fvar`
  table and include `khmr` GSUB.
- `fonts/KantumruyPro-OFL.txt` — SIL Open Font License 1.1, included with the files.
- `Script=Khmer` is **required** for Kantumruy Pro under XeTeX/Tectonic: without it the coeng
  clusters are mis-shaped. This is the opposite requirement from Google Sans, so the style keeps
  two separately configured families.
- Automatic routing: `\RequirePackage{ucharclasses}` (all classes, not a restricted option list)
  and `\setTransitionsFor{Khmer}{\khmerfont}{\rmfamily}`. Khmer runs use `\khmerfont`
  (Kantumruy Pro, `Script=Khmer`, with its true Bold/Italic faces); leaving a Khmer run restores
  Google Sans via `\rmfamily`, preserving the current weight and shape. `{\khmerfont ...}` or
  `\textkm{...}` can force Kantumruy Pro explicitly for pure-Khmer runs; normal prose does not
  need them.
- Khmer symbols block: Kantumruy Pro has no glyphs in U+19E0–U+19FF. The pilot uses only the
  Khmer block U+1780–U+17FF, whose 67 used code points are all covered.

### Khmer line breaking and spacing

- `\XeTeXlinebreaklocale "km"` enables ICU Khmer word segmentation; paragraphs are normal Khmer
  prose without zero-width spaces.
- `\XeTeXlinebreakskip = 0pt plus 2.5pt`, `\tolerance=2500` and `\emergencystretch=3em` keep
  narrow Khmer table cells from going overfull or underfull. `\hyphenpenalty=10000` keeps English
  technical terms intact.
- Khmer punctuation (`៖`, `។`, `ៗ`) and guillemets (`« »`) are used in the text.
- To fit Lesson 01 into exactly 12 pages, local paragraph/section spacing and TikZ vertical
  scaling were tightened. Main body text remains 11pt, tables `\small`, diagrams `\footnotesize`;
  no font size was reduced to force the page budget.

## Translation and terminology conventions

- Register: formal, respectful academic Khmer. The learner is `អ្នកសិក្សា`; instructions use
  polite `សូម…` and `គួរ…`; inclusive `យើង` is used for “we” in derivations where natural.
- **Khmer prose; English technical terms stay in Latin script** — e.g. `tensor`, `shape`, `axis`,
  `vector`, `matrix`, `dense layer / linear layer`, `weight`, `bias`, `parameter`, `activation`,
  `embedding`, `token`, `batch`, `sequence length`, `feature`, `hidden`, `fibre`, `broadcasting`,
  `reshape`, `transpose`, `contraction`, `dot product`, `softmax`, `logits`, `attention`,
  `query/key/value`, `head`, `residual stream`, `layer norm`, `feed-forward network (FFN)`,
  `log / ln`, `loss`, `gradient`, `partial derivative`, `chain rule`, `backpropagation`,
  `entropy / cross-entropy`, `gradient descent`. The glossary explains each in Khmer.
- Established Khmer mathematical words are kept in Khmer: `ដេរីវេ` (derivative), `មុខងារ`
  (function), `អថេរ` (variable), `ប្រូបាប៊ីលីតេ` (probability), `លោការីត` (logarithm),
  `វិមាត្រ` (dimension), `សម្មតិកម្ម` (assumption).
- Translation is an adaptation, not word-for-word: the Khmer follows Khmer sentence structure
  and exposition conventions while preserving every mathematical statement, shape, number,
  formula and example order from English v2.
- Labels in Lesson 01 retain the English source names (`fig:`, `tab:`, `eq:`, `sec:`); there are
  no undefined or duplicate labels. Numbers in prose/tables and section numbers are Arabic;
  digits in formulas stay math digits.
- The footer is `Math for AI v2 · Khmer pilot · <document>` left and the page number right.
  Khmer characters there are routed to Kantumruy Pro automatically; Latin and digits stay in
  Google Sans. Override `\khmerfooter` per document.

## Build and validation

Run from this directory (or anywhere; the script changes to its own directory):

```bash
cd lessons/khmer
./build.sh all            # compile all four documents, unite the pilot, and run the full check
./build.sh orientation    # orientation-00-khmer.pdf
./build.sh glossary       # glossary-khmer-en.pdf
./build.sh cover          # cover-khmer.pdf
./build.sh lesson         # lesson-01-khmer.pdf
./build.sh book           # unite cover + orientation + lesson + glossary -> Khmer-Pilot-v2.pdf
./build.sh foundation     # orientation, glossary, cover
./build.sh check          # validate existing outputs without rebuilding
./build.sh clean          # remove TeX intermediates; PDFs and fonts are kept
```

`build.sh` uses `TECTONIC_CACHE_DIR="${TMPDIR:-/tmp}/tectonic-cache-v2"` and compiles with
`--keep-logs` in a temporary directory; `check_khmer.py --logs DIR` scans logs for missing
characters, overfull boxes and TeX errors. Requirements: Tectonic 0.17+, poppler-utils (`pdffonts`,
`pdfinfo`, `pdftotext`, `pdfunite`), Python 3.10+ and `fonttools` for `check_khmer.py`. The first
run downloads the Tectonic bundle into the shared cache.

`check_khmer.py` verifies:

- all four source/PDF pairs and the combined book exist; page budgets Orientation 4–6, glossary
  2–4, cover 1, Lesson 01 8–12 (it is 12), and combined book exactly the sum (22);
- every embedded PDF font is allow-listed (`GoogleSans-*`, `KantumruyPro-*`,
  `LatinModernMath-Regular`), embedded, and each Khmer PDF contains at least one Google Sans
  face and one Kantumruy Pro face; documents with formulas also embed Latin Modern Math;
- Khmer text is present in the PDF layer and no dotted circle `U+25CC` appears; currently 14,043
  Khmer code points in the lesson and 26,438 in the combined book;
- the four static Google Sans files are named correctly, are static, and cover every non-Khmer
  non-ASCII source character; the four static Kantumruy Pro files are named correctly, are
  static, have `khmr` GSUB and Khmer coeng `U+17D2`, and cover every Khmer code point used in
  the sources; both OFL licence files are present;
- the style loads fontspec + Google Sans as the main font, routes Khmer to Kantumruy Pro
  (`Script=Khmer`) via `ucharclasses`, uses Latin Modern Math, has no T1 `fontenc`/`lmodern`,
  and enables ICU Khmer line breaking;
- Orientation has the objectives box, key box, tables and ≥5 sections; the glossary has the
  bilingual longtables and key English terms; Lesson 01 has the v2 boxes, ≥8 sections, seven
  exercises, ≥3 figures and a checklist;
- logs contain no missing characters, no overfull boxes and no TeX errors.

Current validation:

- `./build.sh all`: **PASS — 45 checks, 0 errors, 0 warnings**.
- Standalone `python3 check_khmer.py`: **PASS — 41 checks, 0 errors, 0 warnings**.
- TeX logs: zero missing characters, zero overfull, zero underfull; only unicode-math's standard
  compatibility notices appear.
- Every page of the four documents was rendered and inspected in Poppler; Khmer coeng clusters,
  vowel placement and subscripts were checked at 100–110 dpi with 200–250 dpi crops of dense
  areas. No missing glyphs, clipping, overlaps, dotted circles or orphan headings were found.

## Review status and limitations

- **Status: draft for review.** The Khmer prose is a complete first draft following the glossary
  conventions; it has **not been independently reviewed by a Khmer-speaking mathematics teacher
  or professional Khmer editor**. Careful proofreading for spelling, register and terminology is
  required before classroom or formal publication. Treat glossary choices as proposed
  conventions, not an official standard.
- **Coverage:** pilot only — Orientation 00, Lesson 01 and the 42-term glossary. It is not the
  full Khmer edition and does not include Lessons 02–31 or a Khmer Notation Reference.
- **PDF text access:** automated extraction of shaped Khmer from the PDFs is imperfect because
  glyph runs' `ToUnicode` order can be non-linear. Copy/search/accessibility of Khmer in the PDF
  is limited; the `.tex` sources are authoritative. Dotted-circle and font checks are diagnostic,
  not substitutes for human visual proofreading.
- **Figures:** Lesson 01 figures are redrawn inline in TikZ and labelled in Khmer/Latin as
  appropriate; the English v2 figure PDFs remain untouched. No raster images are used.
- **Links:** the combined pilot is a `pdfunite` set of independently compiled documents; it has
  no cross-document hyperlinks, outline or global cross-lesson reference system. The pilot
  cover lists the components without links. (The separate English master has its own clickable
  contents, bookmarks and cross-links.)

## File layout

```text
lessons/khmer/
  README.md                    this file
  build.sh                     Tectonic/pdfunite build driver + check
  check_khmer.py               structural + font/glyph + log checks
  lesson-v2-khmer.sty          Khmer v2 style (Google Sans + Kantumruy Pro + LM Math)
  cover-khmer.tex / .pdf       bilingual cover (1 page)
  orientation-00-khmer.tex/.pdf  Khmer Orientation 00 (5 pages)
  lesson-01-khmer.tex / .pdf   Khmer Lesson 01 (12 pages; four TikZ figures)
  glossary-khmer-en.tex / .pdf bilingual glossary (4 pages, 42 terms)
  Khmer-Pilot-v2.pdf           combined pilot (22 pages)
  fonts/
    GoogleSans-Regular.ttf     static instance wght 400, opsz 18, GRAD 0
    GoogleSans-Bold.ttf        static instance wght 700, opsz 18, GRAD 0
    GoogleSans-Italic.ttf      static italic instance wght 400
    GoogleSans-BoldItalic.ttf  static italic instance wght 700
    OFL.txt                    Google Sans OFL license
    KantumruyPro-Regular.ttf   static Khmer font, Regular
    KantumruyPro-Bold.ttf      static Khmer font, Bold
    KantumruyPro-Italic.ttf    static Khmer font, Italic
    KantumruyPro-BoldItalic.ttf static Khmer font, Bold Italic
    KantumruyPro-OFL.txt       Kantumruy Pro OFL license
```

Related read-only sources used for content alignment:
[`../v2/lesson-template-v2.tex`](../v2/lesson-template-v2.tex),
[`../v2/README.md`](../v2/README.md),
[`../v2/lesson-01-v2.tex`](../v2/lesson-01-v2.tex),
[`../lesson-00.tex`](../lesson-00.tex) and
[`../v2/lesson-v2.sty`](../v2/lesson-v2.sty).
