.PHONY: install test bench bench-minilm

install:
	pip install -e ".[dev]"

test:
	pytest -q

bench:
	python -m servepat.cli bench all --embedder hashing

bench-minilm:
	python -m servepat.cli bench cache --embedder minilm
	python -m servepat.cli bench memory --embedder minilm
