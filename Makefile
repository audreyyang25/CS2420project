# kvroute. Tabs matter in this file.
.PHONY: help test lint fmt figures figures-archive clean

PY ?= python3

help:
	@grep -E "^[a-z-]+:.*?## " $(MAKEFILE_LIST) | sed "s/:.*## /\t/"

test:  ## run the test suite (no GPU; GPU tests are marked and skipped)
	$(PY) -m pytest

lint:  ## ruff check + format check
	$(PY) -m ruff check kvroute tests
	$(PY) -m ruff format --check kvroute tests

fmt:  ## ruff autofix + format
	$(PY) -m ruff check --fix kvroute tests
	$(PY) -m ruff format kvroute tests

figures:  ## regenerate the main figures from committed results (no GPU, no turn records)
	$(PY) -m kvroute.figures.f7_teaser

figures-archive:  ## regenerate the archived figures whose inputs are committed
	$(PY) -m kvroute.figures.f6_headline
	$(PY) archive/preliminary/plots/results_tables.py
	$(PY) archive/preliminary/plots/slide_findings.py
	$(PY) archive/router/plots/paper_router_ckpt20.py

clean:  ## remove caches (never touches kvroute/data)
	rm -rf .pytest_cache .ruff_cache
	find kvroute tests -name __pycache__ -type d -exec rm -rf {} +
