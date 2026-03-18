# =============================================================================
# mithril — developer Makefile
# =============================================================================
# All commands assume Poetry is installed and available on $PATH.
# Run `make install` first, then use the other targets freely.
# =============================================================================

.DEFAULT_GOAL := help
.PHONY: help install run format lint typecheck test ci prebuild

# Source directories targeted by format / lint / typecheck.
SRC = mithril/ tests/ run_agent.py

# ---------------------------------------------------------------------------
# help
# ---------------------------------------------------------------------------
help:
	@echo ""
	@echo "  mithril — available make targets"
	@echo ""
	@echo "  install    Install all dependencies via Poetry"
	@echo "  run        Run the default (basic) agent"
	@echo "  format     Auto-format with black and ruff --fix"
	@echo "  lint       Lint with ruff (no auto-fix)"
	@echo "  typecheck  Static type-checking with mypy"
	@echo "  test       Run pytest test suite"
	@echo "  ci         format + lint + typecheck + test"
	@echo "  prebuild   Sanity check: poetry check + import test"
	@echo ""

# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------
install:
	poetry install

# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
run:
	poetry run python run_agent.py

# ---------------------------------------------------------------------------
# format
# ---------------------------------------------------------------------------
format:
	poetry run black $(SRC)
	poetry run ruff check --fix $(SRC)

# ---------------------------------------------------------------------------
# lint
# ---------------------------------------------------------------------------
lint:
	poetry run ruff check $(SRC)

# ---------------------------------------------------------------------------
# typecheck
# ---------------------------------------------------------------------------
typecheck:
	poetry run mypy $(SRC)

# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------
test:
	poetry run pytest tests/ --cov=mithril --cov-report=term-missing

# ---------------------------------------------------------------------------
# ci  (full quality gate)
# ---------------------------------------------------------------------------
ci: format lint typecheck test

# ---------------------------------------------------------------------------
# prebuild  (verify the package is importable before publishing)
# ---------------------------------------------------------------------------
prebuild:
	poetry check
	poetry run python -c "import mithril; print('mithril', mithril.__version__, '— import OK')"
