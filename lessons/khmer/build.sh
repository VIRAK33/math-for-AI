#!/usr/bin/env bash
# Build the Khmer v2 pilot with Tectonic (XeTeX).
#
#   ./build.sh              build foundation docs, cover, Lesson 01 if present,
#                           the combined pilot book if Lesson 01 is present, then check
#   ./build.sh orientation  build orientation-00-khmer.pdf
#   ./build.sh glossary     build glossary-khmer-en.pdf
#   ./build.sh cover        build cover-khmer.pdf
#   ./build.sh lesson       build lesson-01-khmer.pdf when the source exists
#   ./build.sh book         build Lesson 01 (if present) and Khmer-Pilot-v2.pdf
#   ./build.sh check        run check_khmer.py on the existing outputs
#   ./build.sh clean        remove temporary TeX intermediates (keeps PDFs/fonts)
#
# Requirements: Tectonic 0.17+ (XeTeX engine), poppler (pdffonts/pdfinfo/pdftotext/
# pdfunite), Python 3.10+ with fontTools. The static Google Sans files are in fonts/.
set -euo pipefail
cd "$(dirname "$0")"

export TECTONIC_CACHE_DIR="${TMPDIR:-/tmp}/tectonic-cache-v2"
mkdir -p "$TECTONIC_CACHE_DIR"

TECTONIC="${TECTONIC_BIN:-tectonic}"
if ! command -v "$TECTONIC" >/dev/null 2>&1; then
  printf 'error: tectonic not found on PATH (need Tectonic 0.17+)\n' >&2
  exit 1
fi
for f in fonts/GoogleSans-Regular.ttf fonts/KantumruyPro-Regular.ttf; do
  if [ ! -f "$f" ]; then
    printf 'error: %s missing (static fonts are required; see README.md)\n' "$f" >&2
    exit 1
  fi
done

LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/khmer-v2-logs.XXXXXX")"
cleanup() { rm -rf "$LOG_DIR"; }
trap cleanup EXIT

compile() {
  local tex="$1" base="${1%.tex}"
  printf 'compiling %s ... ' "$tex"
  if ! "$TECTONIC" -X compile --keep-logs "$tex" > "$LOG_DIR/$base.tectonic.txt" 2>&1; then
    printf 'FAILED\n' >&2
    tail -n 25 "$LOG_DIR/$base.tectonic.txt" >&2
    [ -f "$base.log" ] && mv "$base.log" "$LOG_DIR/$base.log" || true
    exit 1
  fi
  if [ -f "$base.log" ]; then mv "$base.log" "$LOG_DIR/$base.log"; fi
  printf '%s pages\n' "$(pdfinfo "$base.pdf" | awk '/^Pages:/{print $2}')"
}

build_foundation() {
  compile orientation-00-khmer.tex
  compile glossary-khmer-en.tex
  if [ -f cover-khmer.tex ]; then compile cover-khmer.tex; fi
}

build_book() {
  if [ ! -f lesson-01-khmer.tex ]; then
    printf 'skip: Khmer-Pilot-v2.pdf needs lesson-01-khmer.tex (not present yet)\n'
    return 0
  fi
  compile lesson-01-khmer.tex
  local parts=()
  [ -f cover-khmer.tex ] && parts+=(cover-khmer.pdf)
  parts+=(orientation-00-khmer.pdf lesson-01-khmer.pdf glossary-khmer-en.pdf)
  pdfunite "${parts[@]}" Khmer-Pilot-v2.pdf
  printf 'combined Khmer-Pilot-v2.pdf: %s pages\n' \
    "$(pdfinfo Khmer-Pilot-v2.pdf | awk '/^Pages:/{print $2}')"
}

run_check() {
  python3 check_khmer.py --logs "$LOG_DIR" "$@"
}

case "${1:-all}" in
  all)
    build_foundation
    build_book
    run_check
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
  lesson | lesson-01)
    if [ ! -f lesson-01-khmer.tex ]; then
      printf 'error: lesson-01-khmer.tex is not present yet\n' >&2
      exit 1
    fi
    compile lesson-01-khmer.tex
    run_check --partial
    ;;
  book)
    build_book
    run_check
    ;;
  check)
    python3 check_khmer.py
    ;;
  clean)
    rm -f ./*.aux ./*.log ./*.out ./*.toc ./*.xdv ./*.synctex.gz ./*.fls ./*.fdb_latexmk
    printf 'cleaned temporary TeX intermediates (PDFs and fonts kept)\n'
    ;;
  -h | --help | help)
    sed -n '2,18p' "$0"
    ;;
  *)
    printf 'unknown target: %s (use: all|foundation|orientation|glossary|cover|lesson|book|check|clean)\n' "$1" >&2
    exit 2
    ;;
esac
