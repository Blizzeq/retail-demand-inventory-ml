.PHONY: install fetch run monitor test lint format check

install:
	uv sync --extra dev

fetch:
	uv run retail-ml fetch

run:
	uv run retail-ml run --config configs/default.yaml

monitor:
	uv run retail-ml monitor --config configs/default.yaml

test:
	uv run pytest --cov=retail_ml --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

check: lint test
