.PHONY: install test fmt run clean

install:
	pip install -r requirements.txt

test:
	pytest -q tests/

fmt:
	python -m black src tests || true

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__
	rm -f runs.db
