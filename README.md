# BNS RAG: ask India's new criminal laws, get cited answers

[![ci](https://github.com/SalilPrakashEkka/bns-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/SalilPrakashEkka/bns-rag/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.12-blue) ![license](https://img.shields.io/badge/license-MIT-green)

Ask a question in plain English about India's three new criminal laws and get a short
answer that cites the exact section, built only from the official gazette text.

- **Bharatiya Nyaya Sanhita (BNS), 2023**: offences and punishments (replaced the IPC)
- **Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023**: police and court procedure (replaced the CrPC)
- **Bharatiya Sakshya Adhiniyam (BSA), 2023**: evidence (replaced the Indian Evidence Act)

```
Q: Someone grabbed my phone and ran away. What offence is that?
A: That is snatching [BNS 304(1)]. The punishment is imprisonment of either description
   for up to three years, and a fine [BNS 304(2)].
```

It also understands old section numbers (*"What replaced IPC 302?"* → BNS 103) and says
"I couldn't find this" instead of guessing when the laws don't cover a question.

## Results

Measured 2026-11-30 on a hand-checked golden set of 122 questions
([`eval/golden_set.jsonl`](eval/golden_set.jsonl)): 102 the laws answer (everyday wording,
legal wording, old IPC/CrPC/IEA numbers, named sections) and 20 they don't (tax, passports,
recipes...). Settings were tuned on the **dev** split only; the **test** split is held out.

**Finding the right section** (test split, 41 in-scope questions)

| Search | hit@5 | MRR |
|---|---|---|
| Keywords only | 65.9% | 0.541 |
| Meaning only (vectors) | 95.1% | 0.911 |
| Hybrid (weighted RRF) | 95.1% | 0.882 |
| **Hybrid + reranker** (what the app uses) | **100%** | **0.976** |

*hit@5: a correct section is in the top 5. MRR: 1.0 if the right section is always first.*

**Full answers**

| Check | Dev (73) | Test (49) |
|---|---|---|
| In-scope answers citing a correct section | 61 / 61 | 41 / 41 |
| Out-of-scope questions refused | 11 / 12 | 8 / 8 |
| Citations to a section that was not retrieved | 0 | 0 |
| Latency p50 / p95 | 2.8 s / 10.7 s | 2.4 s / 4.9 s |

The one dev miss ("Do I need to register a rent agreement?") was answered from BSA sections
on registered documents. Keyword search alone is weak on everyday wording, and adding it
does not raise hit@5 over vectors here; it is kept as a cheap extra source of candidates for
the reranker, which is what lifts MRR to 0.976. CI re-runs this and fails below
[`eval/baseline.json`](eval/baseline.json).

## How it works

```
 INGESTION (batch, re-runnable)                         QUERY (per question, ~2-3 s)
 data/raw/*.pdf                                          question
   │ extract   PyMuPDF; body vs margin titles              │ ├─ direct lookup ("BNS 103", "IPC 302")
   │ split     one record per section                      │ ├─ embed (query) ─► vector search  ┐ parallel
   │ validate  358 / 531 / 170 sections or FAIL            │ └─ keyword search (weighted tsv)   ┘
   │ map       IPC/CrPC/IEA → new, each row checked        │ weighted RRF (k=5)
   │ chunk     ≤350 words, contextual header               │ rerank top 20 → keep 5 sections
   ▼                                                       │ refuse if best score < threshold
 data/processed/*.jsonl + manifest.json                   │ LLM: only these sections, cite each claim
   │ load      embed changed chunks only, upsert           │ check every [LAW n] was retrieved
   ▼                                                       ▼
 Postgres 17: chunks(halfvec(2048) HNSW, tsvector GIN)   answer + sources (+ cache)
```

## Decision log

| Layer | Choice | Why |
|---|---|---|
| Storage | Postgres 17 + pgvector | ~1,200 chunks: one DB holds vectors, metadata and full-text search. A vector DB adds cost and moving parts for no gain |
| Vectors | `halfvec(2048)` + HNSW | Half the storage, same recall; HNSW caps full-precision vectors at 2,000 dims |
| Chunking | One section per chunk; long ones split at paragraphs with a contextual header | A section is the unit lawyers cite; fixed-size chunks split an offence from its punishment |
| Parsing check | Exact section counts per Act, titles present, mapping rows verified against text | Known ground truth turns parsing into a testable data-quality gate |
| Keyword search | Weighted tsvector (title A, heading B, body C) + legal stop-words | Unweighted OR-search let common words ("punishment", "person") drag weak sections up |
| Fusion | Weighted RRF, k=5, keyword weight 0.25 (tuned on dev) | k=60 let mid-ranked "in both lists" hits push out vector's rank-1 hit |
| Reranker | `nemotron-3.5-rerank-8b` | Reads question and passage together; its top score is the "do we know this?" signal |
| LLM | `nemotron-3.5-super-vl-120b-a12b`, temperature 0.1, thinking off | Faithful, repeatable answers in ~1-2 s |
| Pooling | `psycopg_pool`, vector types registered once per connection | v1 opened a connection and ran CREATE EXTENSION on every search |
| Schema | Numbered SQL migrations with checksums | Repeatable, reviewable schema changes; edits to applied files are refused |
| Loading | Content-hash incremental upsert, stale rows deleted | Re-runs cost zero API calls; idempotent |
| Evaluation | Hand-checked golden set, stratified dev/test split | Tune on dev, quote test: the numbers aren't fitted to themselves |

## Run it

```bash
make setup       # uv sync + .env (add NVIDIA_API_KEY from build.nvidia.com)
make up          # Postgres 17 + pgvector in Docker
make pipeline    # migrate, parse + validate PDFs, embed, load  (~1 min first time)
make api         # http://localhost:8030/docs
make ui          # http://localhost:8501   (in another terminal)
```

Or the whole stack in containers: `make stack`. All commands: `make help`.

```bash
make test        # 45 unit and DB tests (no API calls)
make eval        # retrieval ablation on the dev split
make eval-test   # held-out test split, with full answers
```

## Layout

```
src/bns_rag/
  config.py        settings from .env (models, tuning knobs)
  db.py            shared psycopg connection pool
  migrate.py       ordered, checksummed SQL migrations
  nvidia.py        embeddings, reranker, chat; retries only on 429/5xx/timeouts
  ingest/          extract → split + validate → map → chunk → load
  search/          direct lookup, vector, keyword, RRF, rerank (parallel)
  answer/          prompt, refusal, citation check, answer cache, streaming
  api.py           FastAPI: /ask, /ask/stream, /search, /health
app/               Streamlit UI (talks to the API over HTTP)
sql/migrations/    schema, versioned
eval/              golden set (dev/test) and the evaluation runner
data/raw/          official PDFs, never edited
data/reference/    old → new section mapping
```

## Known limitations

- The BNSS schedules (bailable/cognizable tables) are not parsed yet.
- 47 old-to-new mappings; questions about other IPC/CrPC numbers fall back to search.
- The golden set (122 questions) was written by the builder; real user phrasing will differ.
- Free NVIDIA endpoints log requests (fine for public law text); a real product would
  self-host the models.
- Legal information, not legal advice.

Built with AI assistance (Claude Code); design, tuning and evaluation are documented above.

Licensed under [MIT](LICENSE).
