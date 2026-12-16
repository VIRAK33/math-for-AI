TEX   := 00-front.tex notation.tex $(sort $(filter-out lesson-template.tex,$(wildcard lesson-*.tex)))
PDF   := $(TEX:.tex=.pdf)
BOOK  := Math-for-AI-Lesson-Sheets.pdf

all: $(PDF)

%.pdf: %.tex lesson.sty
	@if command -v pdflatex >/dev/null 2>&1; then pdflatex -interaction=nonstopmode -halt-on-error $< >/dev/null; \
	elif command -v tectonic >/dev/null 2>&1; then mkdir -p "$${TECTONIC_CACHE_DIR:-$${TMPDIR:-/tmp}/tectonic-cache}" && TECTONIC_CACHE_DIR="$${TECTONIC_CACHE_DIR:-$${TMPDIR:-/tmp}/tectonic-cache}" tectonic $< >/dev/null; \
	else echo 'need pdflatex or tectonic (0.17+) on PATH' >&2; exit 1; fi

book: all
	pdfunite 00-front.pdf lesson-00.pdf notation.pdf $(filter-out lesson-00.pdf,$(filter lesson-%.pdf,$(PDF))) $(BOOK)

pages:
	@for f in $(PDF); do printf '%-18s %s\n' $$f $$(pdfinfo $$f | awk '/Pages/{print $$2}'); done

clean:
	rm -f *.aux *.log *.out
