"""API contract with the pipeline stubbed out: no network, no database."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from bns_rag import api
from bns_rag.answer.generate import Answer
from bns_rag.config import settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api.db, "open_pool", lambda: None)
    monkeypatch.setattr(api.db, "close_pool", lambda: None)
    monkeypatch.setattr(api.db, "ping", lambda: True)
    monkeypatch.setattr(api, "answer", lambda q, mode: Answer(q, "It is theft [BNS 303].", True))
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ask(client):
    r = client.post("/ask", json={"question": "Someone took my bike"})
    assert r.status_code == 200
    assert r.json()["found"] is True and "disclaimer" in r.json()


@pytest.mark.parametrize("question", ["", "x" * 501])
def test_question_length_is_validated(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_api_key_enforced_when_set(client, monkeypatch):
    monkeypatch.setattr(settings, "api_key", SecretStr("s3cret"))
    assert client.post("/ask", json={"question": "what is theft"}).status_code == 401
    ok = client.post("/ask", json={"question": "what is theft"}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200
