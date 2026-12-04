.PHONY: run test bench docker-run

PYTHON ?= .venv/bin/python

run:
	$(PYTHON) -m pytest -q
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark

test:
	$(PYTHON) -m pytest -v

bench:
	$(PYTHON) -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark --stress-n 10000

docker-run:
	docker build -t yubi-bond-pricer .
	docker run --rm yubi-bond-pricer
