# kvroute. Tabs matter in this file.
.PHONY: help test lint fmt figures clean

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

figures:  ## regenerate every paper figure from the turn records in kvroute/data
	$(PY) -m kvroute.figures.make_all

clean:  ## remove caches (never touches kvroute/data)
	rm -rf .pytest_cache .ruff_cache
	find kvroute tests -name __pycache__ -type d -exec rm -rf {} +
