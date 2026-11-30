# Everyday commands. `make help` lists them.
COMPOSE ?= docker compose# override: make up COMPOSE=docker-compose

help:  ## list commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ -/'

setup:  ## first run: install deps and create .env
	uv sync
	@test -f .env || (cp .env.example .env && echo "Created .env - add your NVIDIA_API_KEY")

up:  ## start Postgres and wait until healthy
	$(COMPOSE) up -d --wait

down:  ## stop everything (data kept)
	$(COMPOSE) --profile app down

reset-db:  ## stop Postgres and DELETE its data volume
	$(COMPOSE) --profile app down -v

psql:  ## open a SQL shell in the container
	$(COMPOSE) exec db psql -U bns -d bns_rag

migrate:  ## apply pending SQL migrations
	uv run python -m bns_rag.migrate

ingest:  ## PDFs -> validated sections -> chunks (no API calls)
	uv run python -m bns_rag.ingest.run

load:  ## embed new/changed chunks and upsert into Postgres
	uv run python -m bns_rag.ingest.load

pipeline: migrate ingest load  ## full ingestion: migrate, parse, embed, load

api:  ## API on http://localhost:8030 (docs at /docs)
	uv run uvicorn bns_rag.api:app --port 8030 --reload

ui:  ## Streamlit demo on http://localhost:8501 (needs `make api`)
	uv run streamlit run app/streamlit_app.py

stack:  ## Postgres + API + UI in Docker
	$(COMPOSE) --profile app up -d --build --wait

eval:  ## retrieval ablation on the dev split
	uv run python eval/run_eval.py --split dev

eval-test:  ## retrieval + answers on the held-out test split (the numbers you quote)
	uv run python eval/run_eval.py --split test --answers

tune:  ## tune RRF and the refusal threshold on dev
	uv run python eval/run_eval.py --tune

lint:  ## ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

fmt:  ## auto-fix lint and format
	uv run ruff check --fix .
	uv run ruff format .

test:  ## unit + DB tests (DB tests need `make up`)
	uv run pytest -v

.PHONY: help setup up down reset-db psql migrate ingest load pipeline api ui stack eval eval-test tune lint fmt test
