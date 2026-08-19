.PHONY: install test smoke fmt run clean

install:
	pip install -r requirements.txt

test:
	pytest -q tests/

# Offline end-to-end smoke: no API keys, no network. Uses the mock provider.
smoke:
	python scripts/smoke.py

fmt:
	python -m black src tests || true

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ tests/__pycache__ \
	       src/llm/__pycache__ scripts/__pycache__ .pet_smoke
	rm -f runs.db *.db
