"""Apply sql/migrations/NNN_name.sql in order, each exactly once.

    uv run python -m bns_rag.migrate

Applied files are recorded in schema_migrations with a checksum. Each file runs in
its own transaction, so a failing migration leaves nothing half-applied. Editing a
file after it has been applied is refused: add a new migration instead.
"""

import hashlib
import logging

from bns_rag import db
from bns_rag.config import ROOT

MIGRATIONS_DIR = ROOT / "sql" / "migrations"
log = logging.getLogger("bns_rag.migrate")


class MigrationError(RuntimeError):
    pass


def migrate() -> list[str]:
    """Returns the names of the migrations applied this run."""
    with db.connection() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   name text PRIMARY KEY,
                   checksum text NOT NULL,
                   applied_at timestamptz NOT NULL DEFAULT now())"""
        )
        done = {r["name"]: r["checksum"] for r in conn.execute("SELECT * FROM schema_migrations")}

    applied = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        sql = path.read_text()
        checksum = hashlib.sha256(sql.encode()).hexdigest()
        if path.name in done:
            if done[path.name] != checksum:
                raise MigrationError(f"{path.name} changed after it was applied")
            continue
        with db.connection() as conn:  # one transaction per file
            conn.execute(sql)
            conn.execute(
                "INSERT INTO schema_migrations (name, checksum) VALUES (%s, %s)",
                (path.name, checksum),
            )
        log.info("applied %s", path.name)
        applied.append(path.name)
    if applied:
        db.close_pool()  # new types (e.g. halfvec) register on fresh connections
    return applied


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    log.info("%d migration(s) applied", len(migrate()))
