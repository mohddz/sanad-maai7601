# Sanad task runner. Every recipe is also reachable as `uv run ...`.

default:
    @just --list

# Install dependencies (dev tools included).
install:
    uv sync

# Run one exercise. Example: just simulate seed=3
simulate seed="0":
    uv run sanad simulate --seed {{seed}}

# Same seed with all three hidden faults injected.
simulate-faults seed="0":
    uv run sanad simulate --seed {{seed}} -f F1-inventory -f F2-approval-delay -f F3-wrong-authority

test:
    uv run pytest -q

lint:
    uv run ruff check src tests
    uv run ruff format --check src tests

format:
    uv run ruff format src tests
    uv run ruff check --fix src tests

# Remove generated runs and caches.
clean:
    rm -rf runs/*/ .pytest_cache .ruff_cache
