.PHONY: run test bench docker-run

VENV := .venv
PYTHON := $(VENV)/bin/python

$(VENV)/bin/python:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install --no-cache-dir -r requirements.txt

run: $(VENV)/bin/python
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark

test: $(VENV)/bin/python
	$(PYTHON) -m pytest -v

bench: $(VENV)/bin/python
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark --stress-n 10000

docker-run:
	docker build -t yubi-bond-pricer .
	docker run --rm yubi-bond-pricer
