"""Postgres access through one shared psycopg connection pool.

Usage:
    from bns_rag import db

    with db.connection() as conn:          # borrowed from the pool, returned on exit
        rows = conn.execute("SELECT ...", params).fetchall()

`with db.connection()` runs in a transaction: it commits when the block ends
and rolls back if the block raises. Rows come back as dicts.

The pool opens lazily on first use. Long-running apps should call `open_pool()`
at startup and `close_pool()` at shutdown (e.g. in a FastAPI lifespan).
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from bns_rag.config import settings

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def _configure(conn: psycopg.Connection) -> None:
    """Runs once per new physical connection, not per checkout."""
    # Teaches psycopg the `vector` type, so embeddings go in and come out as numpy arrays.
    # Needs the extension to exist already (sql/init creates it); this never creates it.
    register_vector(conn)
    # register_vector ran a query, which opened a transaction; the pool needs it closed.
    conn.commit()


def _build_pool() -> ConnectionPool:
    return ConnectionPool(
        conninfo=settings.database_url,
        min_size=settings.db_pool_min,
        max_size=settings.db_pool_max,
        timeout=settings.db_pool_timeout,
        kwargs={"row_factory": dict_row, "application_name": "bns-rag"},
        configure=_configure,
        check=ConnectionPool.check_connection,  # drop dead connections (e.g. after a DB restart)
        open=False,
        name="bns-rag",
    )


def get_pool() -> ConnectionPool:
    """Return the shared pool, opening it on first call (thread-safe)."""
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                pool = _build_pool()
                pool.open(wait=True)  # fail fast here if the DB is unreachable
                _pool = pool
    return _pool


def open_pool() -> ConnectionPool:
    """Explicit startup hook; same as get_pool()."""
    return get_pool()


def close_pool() -> None:
    """Close every connection. Safe to call twice."""
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
            _pool = None


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """Borrow a connection for one unit of work (one transaction)."""
    with get_pool().connection() as conn:
        yield conn


def ping() -> bool:
    """True if the DB answers and pgvector is installed. For /health checks."""
    try:
        with connection() as conn:
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
        return row is not None
    except (psycopg.Error, TimeoutError):
        return False
