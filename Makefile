# PhishGuard developer commands. Run `make help`.
.DEFAULT_GOAL := help
SHELL := /bin/bash
UV ?= uv

.PHONY: help install hooks lint format typecheck test cov check data train train-quick demo serve ui \
        docker-build docker-run report figures clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with all dev dependencies (uv sync)
	$(UV) sync --all-groups

hooks: ## Install git hooks (pre-commit + pre-push)
	$(UV) run pre-commit install && $(UV) run pre-commit install --hook-type pre-push

lint: ## Ruff lint
	$(UV) run ruff check .

format: ## Ruff format + autofix
	$(UV) run ruff format . && $(UV) run ruff check --fix .

typecheck: ## basedpyright
	$(UV) run basedpyright

test: ## Fast tests (excludes @slow)
	$(UV) run pytest -m "not slow"

cov: ## All tests with coverage gate (85%)
	$(UV) run pytest --cov --cov-report=term --cov-report=html

check: lint typecheck cov ## Everything CI runs

data: ## Build data/processed/emails.parquet from data/raw/*.csv
	$(UV) run phishguard data build

train: data ## Full training run (≈15–20 min on a laptop, incl. cross-corpus)
	$(UV) run phishguard train --config configs/train.yaml

train-quick: ## Fast iteration (≈5 min, writes to models/quick)
	$(UV) run phishguard train --config configs/quick.yaml

demo: ## 60-second demo on synthetic data
	$(UV) run phishguard demo

serve: ## Run the API with auto-reload on http://127.0.0.1:8000/docs
	$(UV) run phishguard serve --reload

ui: ## Streamlit analyst console (needs a running API)
	$(UV) run --extra ui phishguard ui

docker-build: ## Build the API image
	docker build -t phishguard:local .

docker-run: ## Run the API image with ./models mounted
	docker run --rm -p 8000:8000 -v "$$PWD/models:/models:ro" phishguard:local

figures: ## Regenerate report figures from reports/
	$(UV) run --group report python scripts/make_figures.py

report: figures ## Build the LaTeX technical report (docs/report/report.pdf)
	cd docs/report && latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

clean: ## Remove caches and build outputs
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage coverage.xml junit.xml dist build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	cd docs/report && latexmk -C >/dev/null 2>&1 || true
