"""NVIDIA hosted models (build.nvidia.com): embeddings, reranking, chat.

Embeddings and chat are OpenAI-compatible, so they use the `openai` client with
NVIDIA's base URL. Reranking is a separate REST endpoint; it reuses one httpx client
(connection pooling) instead of opening a new TCP+TLS connection per call.

Every call retries with exponential backoff, but only on errors worth retrying:
rate limits (429), server errors (5xx) and timeouts. A 400 or 401 fails at once.
"""

from collections.abc import Iterator
from functools import cache

import httpx
import openai
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from bns_rag.config import settings


class MissingKeyError(RuntimeError):
    pass


def _key() -> str:
    if settings.nvidia_api_key is None:
        raise MissingKeyError("NVIDIA_API_KEY is not set. Copy .env.example to .env and add it.")
    return settings.nvidia_api_key.get_secret_value()


@cache
def _openai() -> openai.OpenAI:
    # max_retries=0: tenacity below owns retrying, so attempts don't multiply.
    return openai.OpenAI(
        base_url=settings.nvidia_base_url, api_key=_key(), timeout=60, max_retries=0
    )


@cache
def _http() -> httpx.Client:
    return httpx.Client(
        headers={"Authorization": f"Bearer {_key()}", "Accept": "application/json"},
        timeout=httpx.Timeout(60, connect=10),
    )


def _transient(e: BaseException) -> bool:
    if isinstance(e, openai.RateLimitError | openai.APITimeoutError | openai.APIConnectionError):
        return True
    if isinstance(e, openai.APIStatusError):
        return e.status_code >= 500
    if isinstance(e, httpx.TimeoutException | httpx.TransportError):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        return e.response.status_code == 429 or e.response.status_code >= 500
    return False


retrying = retry(
    retry=retry_if_exception(_transient),
    stop=stop_after_attempt(5),
    wait=wait_exponential_jitter(initial=1, max=30),
    reraise=True,
)


@retrying
def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """input_type: "passage" for law text at ingestion, "query" for questions.
    The model encodes them differently; mixing them up silently hurts recall."""
    resp = _openai().embeddings.create(
        model=settings.embed_model,
        input=texts,
        encoding_format="float",
        extra_body={"input_type": input_type, "truncate": "END"},
    )
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


@retrying
def rerank(query: str, passages: list[str]) -> list[float]:
    """One relevance logit per passage, in the order given (higher = better)."""
    resp = _http().post(
        settings.rerank_url,
        json={
            "model": settings.rerank_model,
            "query": {"text": query},
            "passages": [{"text": p} for p in passages],
            "truncate": "END",
        },
    )
    resp.raise_for_status()
    scores = [float("-inf")] * len(passages)
    for r in resp.json()["rankings"]:  # [{"index": 1, "logit": 4.2}, ...]
        scores[r["index"]] = r["logit"]
    return scores


def _chat_args(messages: list[dict], max_tokens: int) -> dict:
    return {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": 0.1,  # low: the same faithful answer every time
        "max_tokens": max_tokens,
        # Nemotron can "think" first; slower and not needed for grounded answers.
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }


@retrying
def chat(messages: list[dict], max_tokens: int = 800) -> str:
    resp = _openai().chat.completions.create(**_chat_args(messages, max_tokens))
    return resp.choices[0].message.content or ""


def chat_stream(messages: list[dict], max_tokens: int = 800) -> Iterator[str]:
    """Yields text pieces as they arrive, so the UI shows words in ~1s, not ~10s.
    (Not retried: a retry mid-stream would repeat text already shown.)"""
    stream = _openai().chat.completions.create(**_chat_args(messages, max_tokens), stream=True)
    for event in stream:
        if event.choices and (piece := event.choices[0].delta.content):
            yield piece
