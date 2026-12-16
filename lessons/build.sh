#!/usr/bin/env bash
# Compile one sheet:   ./build.sh 14   (or ./build.sh 7)
# Compile everything:  ./build.sh all   (cover, orientation, notation, 31 sheets)
# Rebuild the book:    ./build.sh book
set -e
cd "$(dirname "$0")"

compile() {
  local tex="$1"
  if command -v pdflatex >/dev/null 2>&1; then
    pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null
  elif command -v tectonic >/dev/null 2>&1; then
    local cache="${TECTONIC_CACHE_DIR:-${TMPDIR:-/tmp}/tectonic-cache}"
    mkdir -p "$cache"
    TECTONIC_CACHE_DIR="$cache" tectonic "$tex" >/dev/null
  else
    printf 'error: need pdflatex or tectonic (0.17+) on PATH\n' >&2
    exit 1
  fi
}

one() {
  local n; n=$(printf '%02d' "$1")
  compile "lesson-$n.tex"
  printf 'lesson-%s  %s pages\n' "$n" "$(pdfinfo "lesson-$n.pdf" | awk '/Pages/{print $2}')"
}

case "${1:-}" in
  book)
    compile 00-front.tex
    pdfunite 00-front.pdf lesson-00.pdf notation.pdf $(for i in $(seq 1 31); do printf 'lesson-%02d.pdf ' $i; done) Math-for-AI-Lesson-Sheets.pdf
    pdfinfo Math-for-AI-Lesson-Sheets.pdf | awk '/Pages/{print "book:",$2,"pages"}'
    ;;
  all)
    compile 00-front.tex
    one 0
    compile notation.tex
    printf 'notation   %s pages\n' "$(pdfinfo notation.pdf | awk '/Pages/{print $2}')"
    for i in $(seq 1 31); do one $i; done
    ;;
  notation)
    compile notation.tex
    printf 'notation   %s pages\n' "$(pdfinfo notation.pdf | awk '/Pages/{print $2}')"
    ;;
  "" | -h | --help)
    sed -n '2,5p' "$0"
    ;;
  *)
    one "$1"
    ;;
esac
