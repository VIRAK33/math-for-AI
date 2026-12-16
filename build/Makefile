SHEETS := $(shell seq -w 1 31)

check:
	@python3 run_all.py

$(SHEETS):
	@python3 run_all.py $@

clean:
	@find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null; true

.PHONY: check clean $(SHEETS)
