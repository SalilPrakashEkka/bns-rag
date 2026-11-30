# Everyday commands. `make help` lists them.
COMPOSE ?= docker compose   # override: make up COMPOSE=docker-compose

help:  ## list commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

setup:  ## first run: install deps and create .env
	uv sync
	@test -f .env || (cp .env.example .env && echo "Created .env - add your NVIDIA_API_KEY")

up:  ## start Postgres and wait until healthy
	$(COMPOSE) up -d --wait

down:  ## stop Postgres (data kept)
	$(COMPOSE) down

reset-db:  ## stop Postgres and DELETE its data volume
	$(COMPOSE) down -v

psql:  ## open a SQL shell in the container
	$(COMPOSE) exec db psql -U bns -d bns_rag

lint:  ## ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt:  ## auto-fix lint and format
	uv run ruff check --fix .
	uv run ruff format .

test:  ## run tests (DB tests need `make up`)
	uv run pytest -v

.PHONY: help setup up down reset-db psql lint fmt test
