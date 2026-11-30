"""HTTP API.   uv run uvicorn bns_rag.api:app --port 8030   (docs at /docs)

Endpoints are plain `def` (not async): FastAPI runs them in a thread pool, which
suits the synchronous psycopg pool and the blocking model calls.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from bns_rag import db
from bns_rag.answer.generate import answer, answer_stream
from bns_rag.config import settings
from bns_rag.search.retrieve import Mode, search

log = logging.getLogger("bns_rag.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.open_pool()  # fail at startup, not on the first user request
    yield
    db.close_pool()


app = FastAPI(title="BNS RAG", version="0.2.0", lifespan=lifespan)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    """If API_KEY is set, every request must send it as X-API-Key."""
    expected = settings.api_key
    if expected and (x_api_key is None or x_api_key != expected.get_secret_value()):
        raise HTTPException(401, "missing or wrong X-API-Key")


class Ask(BaseModel):
    # max_length is the first security control: no huge, costly or injection-padded prompts
    question: str = Field(min_length=3, max_length=500)
    mode: Mode = "hybrid+rerank"


@app.get("/health")
def health():
    ok = db.ping()
    if not ok:
        raise HTTPException(503, "database unavailable")
    return {"status": "ok"}


@app.post("/ask", dependencies=[Depends(require_key)])
def ask(body: Ask):
    t = time.perf_counter()
    ans = answer(body.question, mode=body.mode)
    log.info(
        "ask found=%s cached=%s %.0fms", ans.found, ans.cached, (time.perf_counter() - t) * 1000
    )
    return asdict(ans)


@app.post("/ask/stream", dependencies=[Depends(require_key)])
def ask_stream(body: Ask):
    """Server-sent events: `data: {"type": "token"|"done", ...}` lines."""

    def events() -> Iterator[str]:
        for ev in answer_stream(body.question, mode=body.mode):
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/search", dependencies=[Depends(require_key)])
def search_only(body: Ask):
    r = search(body.question, mode=body.mode)
    return {
        "direct": r.direct,
        "best_score": r.best_score,
        "timings_ms": r.timings_ms,
        "hits": [
            {
                "ref": h.ref,
                "chunk_no": h.chunk_no,
                "title": h.title,
                "score": h.score,
                "found_by": h.found_by,
                "excerpt": h.content[:200],
            }
            for h in r.hits
        ],
    }
