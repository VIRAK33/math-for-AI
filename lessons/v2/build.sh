#!/usr/bin/env bash
# Build the v2 pilot lessons.
#   ./build.sh 01          compile Lesson 01 (also applies to 09, 17, 21, 28)
#   ./build.sh figures     regenerate all figures via Python scripts
#   ./build.sh all         regenerate figures and compile all five pilots
#   ./build.sh book        compile all pilots and unite them into one PDF
set -euo pipefail
cd "$(dirname "$0")"

compile() {
  local tex="$1"
  if command -v pdflatex >/dev/null 2>&1; then
    pdflatex -interaction=nonstopmode -halt-on-error "$tex" >/dev/null
  elif command -v tectonic >/dev/null 2>&1; then
    local cache="${TECTONIC_CACHE_DIR:-${TMPDIR:-/tmp}/tectonic-cache-v2}"
    mkdir -p "$cache"
    TECTONIC_CACHE_DIR="$cache" tectonic "$tex" >/dev/null
  else
    printf 'error: need pdflatex or tectonic (0.17+) on PATH\n' >&2
    exit 1
  fi
}

one() {
  local n; n=$(printf '%02d' "$((10#$1))")
  compile "lesson-$n-v2.tex"
  printf 'lesson-%s-v2  %s pages\n' "$n" "$(pdfinfo "lesson-$n-v2.pdf" | awk '/Pages/{print $2}')"
}

figures() {
  local mpl="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/mathai-v2-mpl}"
  mkdir -p "$mpl"
  for script in figures/make_lesson*.py; do
    [ -e "$script" ] || continue
    printf 'generating %s\n' "$script"
    MPLCONFIGDIR="$mpl" python3 "$script"
  done
}

case "${1:-all}" in
  figures)
    figures
    ;;
  all)
    figures
    for n in 01 09 17 21 28; do one "$n"; done
    ;;
  book)
    for n in 01 09 17 21 28; do one "$n"; done
    pdfunite lesson-01-v2.pdf lesson-09-v2.pdf lesson-17-v2.pdf lesson-21-v2.pdf lesson-28-v2.pdf Math-for-AI-Pilot-v2.pdf
    printf 'book  %s pages\n' "$(pdfinfo Math-for-AI-Pilot-v2.pdf | awk '/Pages/{print $2}')"
    ;;
  *)
    one "$1"
    ;;
esac
