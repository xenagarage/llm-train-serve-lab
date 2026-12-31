# Every target runs inside the locked uv environment (dev group only; no GPU libraries).
# Use another interpreter with e.g. `UV_PYTHON=3.11 make check`.

# Lowest total coverage (lines and branches) measured across Python 3.11 to 3.15, rounded down.
COV_MIN := 99

.PHONY: check sync format-check lint typecheck test format

check: sync format-check lint typecheck test

sync:
	uv sync --locked

format-check:
	uv run --locked ruff format --check .

lint:
	uv run --locked ruff check .

typecheck:
	uv run --locked ty check

test:
	uv run --locked pytest --cov --cov-report=term-missing --cov-fail-under=$(COV_MIN)

# Rewrites files: apply the formatter and the safe lint fixes.
format:
	uv run --locked ruff format .
	uv run --locked ruff check --fix .
