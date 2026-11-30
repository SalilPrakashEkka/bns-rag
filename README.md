# BNS RAG

Ask India's new criminal laws (BNS, BNSS, BSA) and get answers that cite the exact section.

Version 2 rebuild. Stack: Python 3.12 (uv), PyMuPDF, PostgreSQL 17 + pgvector,
NVIDIA Nemotron models via build.nvidia.com, FastAPI, Streamlit.

## Run locally

```bash
make setup    # uv sync + create .env (then add your NVIDIA_API_KEY)
make up       # Postgres 17 + pgvector on localhost:5432
make test     # lint with `make lint`; all commands: `make help`
```

CI (`.github/workflows/ci.yml`) runs lint and the tests against the same pgvector
image on every push and pull request.

## Layout

```
src/bns_rag/
  config.py      settings from .env
  db.py          shared psycopg connection pool
  ingest/        PDF -> sections -> chunks -> embeddings -> Postgres
  search/        vector + keyword search, fusion, reranking
  answer/        prompt, LLM call, citation checks
sql/init/        runs once on a fresh DB volume (extensions)
data/raw/        official PDFs, never edited
data/reference/  IPC/CrPC -> BNS/BNSS mapping tables
app/             Streamlit UI
eval/            golden set and evaluation scripts
tests/
```
