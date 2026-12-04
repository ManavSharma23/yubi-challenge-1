.PHONY: run test bench docker-run

VENV := .venv
PYTHON := $(VENV)/bin/python

$(VENV)/bin/python:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.11.9 $(VENV) && uv pip install --python $(PYTHON) -r requirements.txt; \
	elif command -v python3.11 >/dev/null 2>&1; then \
		python3.11 -m venv $(VENV) && $(VENV)/bin/pip install --no-cache-dir -r requirements.txt; \
	else \
		echo "Error: Python 3.11 or uv is required." >&2; exit 1; \
	fi

run: $(VENV)/bin/python
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark

test: $(VENV)/bin/python
	$(PYTHON) -m pytest -v

bench: $(VENV)/bin/python
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark --stress-n 10000 --full-bench

docker-run:
	docker build -t yubi-bond-pricer .
	docker run --rm yubi-bond-pricer
