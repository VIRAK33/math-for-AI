#!/usr/bin/env bash
# Build the TRUE single-file Math for AI v2 master edition with Tectonic 0.17+.
#   ./build.sh                 regenerate .tex, compile one LaTeX document, audit it
#   MASTER_SKIP_V2_COMPARE=1 ./build.sh
#                              skip the optional 372-page text comparison with v2 PDFs
#
# The only inputs read from outside this directory are the unmodified v2 lesson
# sources and figures.  Nothing in lessons/v2 is written by this script.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
V2_DIR="$(cd "$ROOT/../v2" && pwd)"
cd "$ROOT"

export TECTONIC_CACHE_DIR="${TMPDIR:-/tmp}/tectonic-cache-v2"
mkdir -p "$TECTONIC_CACHE_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TECTONIC_BIN="${TECTONIC_BIN:-$(command -v tectonic || true)}"
if [ -z "$TECTONIC_BIN" ] || [ ! -x "$TECTONIC_BIN" ]; then
  printf 'error: Tectonic 0.17+ not found on PATH (set TECTONIC_BIN if needed)\n' >&2
  exit 1
fi
for tool in "$PYTHON_BIN" pdftotext pdfinfo pdftoppm pdftk qpdf; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    printf 'error: required tool not found: %s\n' "$tool" >&2
    exit 1
  fi
done

TECTONIC_VERSION="$("$TECTONIC_BIN" --version | awk 'NR==1 {print $2}')"
if ! "$PYTHON_BIN" - "$TECTONIC_VERSION" <<'PY'
import sys

version = sys.argv[1]
parts = version.split(".")
try:
    numeric = tuple(int(piece) for piece in parts[:3])
except ValueError:
    sys.exit(1)
if numeric < (0, 17, 0):
    print(f"error: Tectonic 0.17+ required, found {version}", file=sys.stderr)
    sys.exit(1)
PY
then
  exit 1
fi
printf 'Tectonic %s\n' "$TECTONIC_VERSION"
printf 'TECTONIC_CACHE_DIR=%s\n' "$TECTONIC_CACHE_DIR"

BUILD_DIR="$ROOT/_build"
LOG="$BUILD_DIR/Math-for-AI-v2.log"
PDF_IN_BUILD="$BUILD_DIR/Math-for-AI-v2.pdf"
FINAL_PDF="$ROOT/Math-for-AI-v2.pdf"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

printf '\n[1/4] Generating one LaTeX source from the 31 v2 lessons...\n'
"$PYTHON_BIN" make_master.py | tee "$BUILD_DIR/make_master.txt"

printf '\n[2/4] Compiling with Tectonic (automatic reruns for references/outlines)...\n'
# Tectonic itself iterates until .aux/.out settle.  This outer loop is a safety
# net for an outline/reference rerun request left in the final log.  The full
# build normally settles inside the first invocation.
attempt=1
while :; do
  printf '  pass invocation %d\n' "$attempt"
  if ! "$TECTONIC_BIN" --keep-logs --outdir "$BUILD_DIR" "Math-for-AI-v2.tex" \
      >> "$BUILD_DIR/chatter.txt" 2>&1; then
    printf 'error: Tectonic failed; tail of chatter follows\n' >&2
    tail -n 45 "$BUILD_DIR/chatter.txt" >&2
    if [ -f "$LOG" ]; then
      printf '%s\n' '--- relevant log tail ---' >&2
      tail -n 35 "$LOG" >&2
    fi
    exit 1
  fi
  if [ ! -s "$PDF_IN_BUILD" ] || [ ! -s "$LOG" ]; then
    printf 'error: Tectonic returned success without producing its PDF/log\n' >&2
    tail -n 30 "$BUILD_DIR/chatter.txt" >&2
    exit 1
  fi
  if grep -qE 'Rerun to get|There were undefined references|Label\(s\) may have changed|undefined references' "$LOG"; then
    if [ "$attempt" -ge 3 ]; then
      printf 'error: references/outlines still request a rerun after %d invocations\n' "$attempt" >&2
      grep -nE 'Rerun to get|undefined references|Label\(s\) may have changed' "$LOG" >&2 || true
      exit 1
    fi
    attempt=$((attempt + 1))
    continue
  fi
  break
done

cp "$PDF_IN_BUILD" "$FINAL_PDF"
printf '  wrote %s\n' "$FINAL_PDF"

printf '\n[3/4] Capturing warnings from the final LaTeX log...\n'
set +e
"$PYTHON_BIN" check_master.py --extract-warnings "$LOG" "$BUILD_DIR/warnings.txt"
WARN_RC=$?
set -e
printf '  warnings file: %s\n' "$BUILD_DIR/warnings.txt"
if [ "$WARN_RC" -ne 0 ]; then
  printf '  build produced warnings:\n'
  sed -n '1,20p' "$BUILD_DIR/warnings.txt"
else
  printf '  no warnings found\n'
fi

printf '\n[4/4] Auditing PDF structure, links, footers, outline and v2 fidelity...\n'
CHECK_ARGS=(--pdf "$FINAL_PDF" --log "$LOG")
if [ "${MASTER_SKIP_V2_COMPARE:-0}" = "1" ]; then
  CHECK_ARGS+=(--skip-v2-compare)
fi
"$PYTHON_BIN" check_master.py "${CHECK_ARGS[@]}" | tee "$BUILD_DIR/audit.txt"
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -ne 0 ]; then
  printf 'error: master audit failed (exit %d)\n' "$STATUS" >&2
  exit "$STATUS"
fi
printf '\nMaster build completed successfully.\n'
