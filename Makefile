PY ?= PYTHONPATH=src .venv/bin/python

.PHONY: install test lint run dashboard bench crosscheck

install:
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts

run:
	$(PY) -m gridhmm run

dashboard:
	$(PY) -m gridhmm dashboard

bench:
	$(PY) scripts/benchmark.py

crosscheck:
	$(PY) -m gridhmm export-r && Rscript r/crosscheck.R
