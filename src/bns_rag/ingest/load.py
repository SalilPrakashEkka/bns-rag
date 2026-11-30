"""Step 5: embed chunks and load them into Postgres. Incremental and idempotent.

  uv run python -m bns_rag.ingest.load

- Only chunks whose content_hash changed (or are new) are embedded: a re-run
  after no change makes zero API calls.
- Rows are upserted on (law, section, chunk_no), so re-running never duplicates.
- Rows for chunks that no longer exist (a section got shorter) are deleted.
- Each batch commits on its own, so a crash mid-run keeps finished batches and
  the next run picks up only what is left.
"""

import json
import logging
import time

from pgvector import HalfVector

from bns_rag import db, nvidia
from bns_rag.config import PROCESSED_DIR, settings

log = logging.getLogger("bns_rag.load")

UPSERT = """
INSERT INTO chunks (law, section, chunk_no, title, chapter, chapter_name, heading, page,
                    old_sections, content, search_text, content_hash, embedding)
VALUES (%(law)s, %(section)s, %(chunk_no)s, %(title)s, %(chapter)s, %(chapter_name)s,
        %(heading)s, %(page)s, %(old_sections)s, %(content)s, %(search_text)s,
        %(content_hash)s, %(embedding)s)
ON CONFLICT (law, section, chunk_no) DO UPDATE SET
    title = EXCLUDED.title, chapter = EXCLUDED.chapter,
    chapter_name = EXCLUDED.chapter_name, heading = EXCLUDED.heading,
    page = EXCLUDED.page, old_sections = EXCLUDED.old_sections,
    content = EXCLUDED.content, search_text = EXCLUDED.search_text,
    content_hash = EXCLUDED.content_hash, embedding = EXCLUDED.embedding,
    loaded_at = now()
"""


def read_chunks() -> list[dict]:
    path = PROCESSED_DIR / "chunks.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `make ingest` first")
    with open(path) as f:
        return [json.loads(line) for line in f]


def load() -> dict:
    chunks = read_chunks()
    key = lambda c: (c["law"], c["section"], c["chunk_no"])  # noqa: E731

    with db.connection() as conn:
        existing = {
            (r["law"], r["section"], r["chunk_no"]): r["content_hash"]
            for r in conn.execute("SELECT law, section, chunk_no, content_hash FROM chunks")
        }
    todo = [c for c in chunks if existing.get(key(c)) != c["content_hash"]]
    stale = set(existing) - {key(c) for c in chunks}
    log.info(
        "%d chunks: %d to embed, %d unchanged, %d stale",
        len(chunks),
        len(todo),
        len(chunks) - len(todo),
        len(stale),
    )

    t = time.perf_counter()
    for i in range(0, len(todo), settings.embed_batch):
        batch = todo[i : i + settings.embed_batch]
        vectors = nvidia.embed([c["search_text"] for c in batch], input_type="passage")
        for c, v in zip(batch, vectors, strict=True):
            if len(v) != settings.embed_dim:
                raise ValueError(
                    f"embedding has {len(v)} dims, schema expects {settings.embed_dim}"
                )
            c["embedding"] = HalfVector(v)
        with db.connection() as conn, conn.cursor() as cur:
            cur.executemany(UPSERT, batch)
        log.info("  loaded %d/%d", min(i + len(batch), len(todo)), len(todo))

    if stale:
        with db.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "DELETE FROM chunks WHERE law = %s AND section = %s AND chunk_no = %s",
                sorted(stale),
            )
    with db.connection() as conn:
        total = conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
    stats = {
        "embedded": len(todo),
        "deleted": len(stale),
        "rows": total,
        "seconds": round(time.perf_counter() - t, 1),
    }
    log.info("done: %s", stats)
    return stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    load()
