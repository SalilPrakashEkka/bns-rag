"""Integration tests for the pool. Skipped when Postgres isn't running."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg
import pytest

from bns_rag import db
from bns_rag.config import settings


def _db_up() -> bool:
    try:
        psycopg.connect(settings.database_url, connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


pytestmark = [
    pytest.mark.db,
    pytest.mark.skipif(not _db_up(), reason="Postgres not running: docker compose up -d"),
]


@pytest.fixture(autouse=True)
def fresh_pool():
    yield
    db.close_pool()


def test_ping_sees_pgvector():
    assert db.ping() is True


def test_rows_are_dicts():
    with db.connection() as conn:
        row = conn.execute("SELECT 1 AS one").fetchone()
    assert row == {"one": 1}


def test_vector_roundtrip():
    with db.connection() as conn:
        row = conn.execute("SELECT %s::vector AS v", (np.array([1.0, 2.0, 3.0]),)).fetchone()
    assert np.allclose(row["v"].to_numpy(), [1.0, 2.0, 3.0])


def test_cosine_distance_operator():
    with db.connection() as conn:
        row = conn.execute("SELECT '[1,0]'::vector <=> '[0,1]'::vector AS d").fetchone()
    assert row["d"] == pytest.approx(1.0)


def test_exception_rolls_back():
    with pytest.raises(RuntimeError), db.connection() as conn:
        conn.execute("CREATE TABLE rollback_probe (x int)")
        raise RuntimeError("boom")
    with db.connection() as conn:
        row = conn.execute("SELECT to_regclass('rollback_probe') AS t").fetchone()
    assert row["t"] is None


def test_concurrent_checkouts_share_the_pool():
    def work(_):
        with db.connection() as conn:
            return conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]

    with ThreadPoolExecutor(max_workers=20) as ex:
        pids = set(ex.map(work, range(100)))
    assert 1 <= len(pids) <= settings.db_pool_max
    assert db.get_pool().get_stats()["pool_max"] == settings.db_pool_max


def test_close_is_idempotent():
    db.get_pool()
    db.close_pool()
    db.close_pool()
