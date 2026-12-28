# TrustCheck developer commands. Run `make help` for the list.
# Uses the active Python (activate your venv first) unless PYTHON is given:
#   make install PYTHON=.venv/bin/python

PYTHON ?= python3
PIP := $(PYTHON) -m pip
NPM ?= npm
HOST ?= 127.0.0.1
PORT ?= 8000
IMAGE ?= trustcheck:local
TORCH_INDEX_URL ?= https://download.pytorch.org/whl/cpu
TORCH_SPEC := "torch>=2.13,<3" "torchvision>=0.28,<1"
# Pillow ImageMath advisory without a fixed release; not reachable from TrustCheck.
AUDIT_IGNORE := --ignore-vuln CVE-2026-137940

.DEFAULT_GOAL := help
.PHONY: help venv install install-slim install-dev dev run test test-all lint format typecheck \
        frontend frontend-dev build docker docker-run compose audit smoke check-env clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

venv: ## Create .venv (then: source .venv/bin/activate)
	$(PYTHON) -m venv .venv
	@echo "Run: source .venv/bin/activate"

install: ## Full product, CPU-only PyTorch
	$(PIP) install --upgrade pip
	$(PIP) install $(TORCH_SPEC) --index-url $(TORCH_INDEX_URL)
	$(PIP) install -r requirements.txt

install-slim: ## API only, no PyTorch/librosa (VAE + voice axes report unavailable)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-core.txt

install-dev: install ## Full product + test/lint/audit tooling + git hooks
	$(PIP) install -r requirements-dev.txt
	-$(PYTHON) -m pre_commit install

dev: ## API with auto-reload (HOST/PORT overridable, default 127.0.0.1:8000)
	$(PYTHON) -m uvicorn app:app --host $(HOST) --port $(PORT) --reload

run: ## API without reload (production-like)
	$(PYTHON) -m uvicorn app:app --host $(HOST) --port $(PORT) --proxy-headers

test: ## Unit tests with coverage (skips integration/network)
	$(PYTHON) -m pytest -m "not integration and not network" --cov --cov-report=term

test-all: ## Every test, including integration/network
	$(PYTHON) -m pytest --cov --cov-report=term

lint: ## ruff lint + format check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format: ## Auto-fix lint issues and format
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck: ## mypy (advisory)
	$(PYTHON) -m mypy .

frontend: ## Install frontend deps and build the static export (frontend/out)
	cd frontend && $(NPM) ci --no-audit --no-fund && $(NPM) run build

frontend-dev: ## Next.js dev server on :3000
	cd frontend && $(NPM) run dev

build: frontend ## Build everything needed to serve the UI from the API

docker: ## Build the production image
	docker build -t $(IMAGE) .

docker-run: ## Run the image (uses .env if present)
	docker run --rm -p $(PORT):8000 $(if $(wildcard .env),--env-file .env) $(IMAGE)

compose: ## docker compose up --build
	docker compose up --build

audit: ## pip-audit + npm audit + bandit
	$(PYTHON) -m pip_audit --progress-spinner off $(AUDIT_IGNORE)
	cd frontend && $(NPM) audit --omit=dev --audit-level=high
	$(PYTHON) -m bandit -c pyproject.toml -r . -ll

smoke: ## Smoke-test a running server (BASE_URL=http://127.0.0.1:8000)
	$(PYTHON) scripts/smoke_api.py --base-url $(or $(BASE_URL),http://$(HOST):$(PORT))

check-env: ## Show which env vars are SET/MISSING (never prints values)
	$(PYTHON) scripts/check_env.py

clean: ## Remove caches and build output
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml build dist *.egg-info
	find . -name __pycache__ -type d -not -path "./frontend/node_modules/*" -prune -exec rm -rf {} +
	rm -rf frontend/out frontend/.next
