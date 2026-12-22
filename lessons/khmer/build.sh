#!/usr/bin/env bash
# Build the Khmer v2 edition with Tectonic (XeTeX).
#
#   ./build.sh              build foundation docs, figures, all discovered Khmer
#                           lessons, Math-for-AI-v2-Khmer.pdf, and run checks
#   ./build.sh figures [NN...]  build Khmer figure overlays + font-free art PDFs
#   ./build.sh orientation  build orientation-00-khmer.pdf
#   ./build.sh glossary     build glossary-khmer-en.pdf
#   ./build.sh cover        build cover-khmer.pdf
#   ./build.sh lesson NN... build specific lesson-NN-khmer.pdf file(s)
#   ./build.sh lessons      build all discovered lesson-NN-khmer.tex files
#   ./build.sh book         generate and compile Math-for-AI-v2-Khmer.pdf
#   ./build.sh foundation   build orientation, glossary, and cover
#   ./build.sh check        run check_khmer.py on the existing outputs
#   ./build.sh clean        remove temporary TeX intermediates (keeps PDFs/fonts)
#
# Requirements: Tectonic 0.17+ (XeTeX engine), poppler (pdffonts/pdfinfo/pdftotext),
# Python 3.10+ with fontTools, numpy, and matplotlib.
set -euo pipefail
cd "$(dirname "$0")"

export TECTONIC_CACHE_DIR="${TMPDIR:-/tmp}/tectonic-cache-v2"
mkdir -p "$TECTONIC_CACHE_DIR"

TECTONIC="${TECTONIC_BIN:-tectonic}"
if ! command -v "$TECTONIC" >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/tectonic" ]; then
    TECTONIC="$HOME/.local/bin/tectonic"
  else
    printf 'error: tectonic not found on PATH (need Tectonic 0.17+)\n' >&2
    exit 1
  fi
fi
if [ ! -f fonts/GoogleSans-Regular.ttf ]; then
  printf 'error: static fonts missing from fonts/ (see README.md)\n' >&2
  exit 1
fi

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/khmer-v2-logs.XXXXXX")"
cleanup() { rm -rf "$LOG_DIR"; }
trap cleanup EXIT

compile() {
  local tex="$1" base="${1%.tex}"
  printf 'compiling %s ... ' "$tex"
  if ! "$TECTONIC" -X compile --keep-logs "$tex" > "$LOG_DIR/$base.tectonic.txt" 2>&1; then
    printf 'FAILED\n' >&2
    tail -n 35 "$LOG_DIR/$base.tectonic.txt" >&2
    [ -f "$base.log" ] && mv "$base.log" "$LOG_DIR/$base.log" || true
    exit 1
  fi
  if [ -f "$base.log" ]; then mv "$base.log" "$LOG_DIR/$base.log"; fi
  printf '%s pages\n' "$(pdfinfo "$base.pdf" | awk '/^Pages:/{print $2}')"
}

build_figures() {
  if [ "$#" -gt 0 ]; then
    python3 figures/khmer_fig.py --strict "$@"
  else
    python3 figures/khmer_fig.py --strict --all
  fi
}

discover_lessons() {
  # Portable across GNU/BSD find and macOS: shell globs need no find dialect.
  for tex in lesson-[0-9][0-9]-khmer.tex; do
    [ -f "$tex" ] && printf '%s\n' "$tex"
  done | sort
}

build_foundation() {
  compile orientation-00-khmer.tex
  compile glossary-khmer-en.tex
  if [ -f cover-khmer.tex ]; then compile cover-khmer.tex; fi
}

build_lessons() {
  local files
  files="$(discover_lessons)"
  if [ -z "$files" ]; then
    printf 'skip: no lesson-NN-khmer.tex files found\n'
    return 0
  fi
  for tex in $files; do
    compile "$tex"
  done
}

build_book() {
  python3 make_khmer_book.py --output Math-for-AI-v2-Khmer.tex
  compile Math-for-AI-v2-Khmer.tex
}

run_check() {
  python3 check_khmer.py --logs "$LOG_DIR" "$@"
}

cmd="${1:-all}"
if [ "$#" -gt 0 ]; then shift; fi

case "$cmd" in
  all)
    build_figures
    build_foundation
    build_lessons
    build_book
    # While the Khmer edition is being translated in waves, validate every
    # available lesson; once all 31 exist, enforce the complete-edition check.
    if [ "$(discover_lessons | wc -l | tr -d ' ')" -lt 31 ]; then
      run_check --partial
    else
      run_check
    fi
    ;;
  figures)
    build_figures "$@"
    ;;
  foundation)
    build_foundation
    run_check --partial
    ;;
  orientation)
    compile orientation-00-khmer.tex
    run_check --partial
    ;;
  glossary)
    compile glossary-khmer-en.tex
    run_check --partial
    ;;
  cover)
    compile cover-khmer.tex
    run_check --partial
    ;;
  lessons)
    build_lessons
    run_check --partial
    ;;
  lesson)
    if [ "$#" -eq 0 ]; then
      printf 'usage: ./build.sh lesson NN [NN...]\n' >&2
      exit 2
    fi
    for nn in "$@"; do
      nn="$(printf '%02d' "$((10#$nn))")"
      if [ -f "figures/labels/labels_${nn}.json" ]; then
        build_figures "$nn"
      fi
      compile "lesson-${nn}-khmer.tex"
    done
    run_check --partial
    ;;
  lesson-[0-9][0-9])
    nn="${cmd#lesson-}"
    if [ -f "figures/labels/labels_${nn}.json" ]; then
      build_figures "$nn"
    fi
    compile "lesson-${nn}-khmer.tex"
    run_check --partial
    ;;
  book)
    build_figures
    build_book
    run_check --partial
    ;;
  check)
    python3 check_khmer.py "$@"
    ;;
  clean)
    rm -f ./*.aux ./*.log ./*.out ./*.toc ./*.xdv ./*.synctex.gz ./*.fls ./*.fdb_latexmk
    printf 'cleaned temporary TeX intermediates (PDFs and fonts kept)\n'
    ;;
  -h | --help | help)
    sed -n '2,18p' "$0"
    ;;
  *)
    printf 'unknown target: %s (use: all|figures|foundation|orientation|glossary|cover|lesson|lessons|book|check|clean)\n' "$cmd" >&2
    exit 2
    ;;
esac
