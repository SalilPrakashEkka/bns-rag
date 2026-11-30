"""Find the law sections that best match a question.

  1. Shortcuts: a named section ("BNS 103", "section 482 BNSS") or an old-law
     section ("IPC 302", "CrPC 438") is fetched directly.
  2. Vector search: the question's embedding vs every chunk's (meaning).
  3. Keyword search: weighted full-text search (exact legal terms).
  4. Weighted Reciprocal Rank Fusion merges 2 and 3 by rank, not raw score.
  5. Rerank: a cross-encoder reads question + candidate together; keep the best.

Steps 1-3 run in parallel threads (the embedding call is the slow one), and the
reranker is skipped when the question names its sections directly.
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from pgvector import HalfVector

from bns_rag import db, nvidia
from bns_rag.config import settings

Mode = Literal["vector", "keyword", "hybrid", "hybrid+rerank"]
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="search")


@dataclass
class Hit:
    id: int
    law: str
    section: int
    chunk_no: int
    title: str
    chapter: str
    chapter_name: str
    page: int | None
    old_sections: list[str]
    content: str
    search_text: str
    score: float | None = None  # reranker logit (higher = better)
    found_by: list[str] = field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.law} {self.section}"


@dataclass
class SearchResult:
    hits: list[Hit]  # chunks of the top sections, grouped by section
    direct: bool  # the question named a section, so search was a lookup
    best_score: float | None  # top reranker score, the "do we know this?" signal
    timings_ms: dict[str, float]


COLUMNS = (
    "id, law, section, chunk_no, title, chapter, chapter_name, page, old_sections, "
    "content, search_text"
)

# ---- 1. references named in the question ---------------------------------------
_NEW = r"(BNSS|BNS|BSA)"
_OLD = r"(IPC|CrPC|Cr\.?P\.?C\.?|IEA|Evidence Act)"
_SEC = r"(?:section|sec\.?|s\.)"
_NEW_BEFORE = re.compile(rf"\b{_NEW}\s*{_SEC}?\s*(\d{{1,3}})\b", re.I)
_NEW_AFTER = re.compile(rf"\b{_SEC}\s*(\d{{1,3}})\s*(?:of\s+(?:the\s+)?)?{_NEW}\b", re.I)
_OLD_BEFORE = re.compile(rf"\b{_OLD}\s*{_SEC}?\s*(\d{{1,3}}[A-Z]{{0,2}})\b", re.I)
_OLD_AFTER = re.compile(rf"\b{_SEC}\s*(\d{{1,3}}[A-Z]{{0,2}})\s*(?:of\s+(?:the\s+)?)?{_OLD}", re.I)
_SECTION_ONLY = re.compile(rf"\b{_SEC}\s*(\d{{1,3}})\b", re.I)


def _old_code(name: str) -> str:
    n = name.upper().replace(".", "")
    return {"IPC": "IPC", "CRPC": "CrPC", "IEA": "IEA", "EVIDENCE ACT": "IEA"}[n]


def find_references(question: str) -> tuple[list[tuple[str, int]], list[str]]:
    """([("BNS", 103)], ["IPC 302"]) for the sections a question names."""
    new = [(m[1].upper(), int(m[2])) for m in _NEW_BEFORE.finditer(question)]
    new += [(m[2].upper(), int(m[1])) for m in _NEW_AFTER.finditer(question)]
    old = [f"{_old_code(m[1])} {m[2].upper()}" for m in _OLD_BEFORE.finditer(question)]
    old += [f"{_old_code(m[2])} {m[1].upper()}" for m in _OLD_AFTER.finditer(question)]
    if not new and not old:  # bare "section 103": assume BNS
        new = [("BNS", int(m[1])) for m in _SECTION_ONLY.finditer(question)]
    return list(dict.fromkeys(new)), list(dict.fromkeys(old))


def direct_lookup(question: str) -> list[Hit]:
    new, old = find_references(question)
    if not new and not old:
        return []
    hits: list[Hit] = []
    with db.connection() as conn:
        for law, section in new:
            rows = conn.execute(
                f"SELECT {COLUMNS} FROM chunks WHERE law = %s AND section = %s ORDER BY chunk_no",
                (law, section),
            )
            hits += [Hit(**r) for r in rows]
        for ref in old:
            rows = conn.execute(
                f"SELECT {COLUMNS} FROM chunks WHERE %s = ANY(old_sections) ORDER BY chunk_no",
                (ref,),
            )
            hits += [Hit(**r) for r in rows]
    for h in hits:
        h.found_by.append("direct")
    return hits


# ---- 2. vector search -----------------------------------------------------------
@lru_cache(maxsize=2048)
def query_vector(question: str) -> HalfVector:
    """Cached: a repeated question (or an eval re-run) costs no API call."""
    return HalfVector(nvidia.embed([question], input_type="query")[0])


def vector_search(qvec: HalfVector, limit: int, law: str | None = None) -> list[Hit]:
    with db.connection() as conn:
        rows = conn.execute(
            f"""SELECT {COLUMNS} FROM chunks
                WHERE %(law)s::text IS NULL OR law = %(law)s
                ORDER BY embedding <=> %(q)s   -- cosine distance: smaller = closer
                LIMIT %(limit)s""",
            {"q": qvec, "law": law, "limit": limit},
        )
        return [Hit(**r) for r in rows]


# ---- 3. keyword search ----------------------------------------------------------
# Words that appear in nearly every section or question. Left in, they let any
# section containing "punishment" or "person" outrank the one actually asked about.
LEGAL_STOPWORDS = {
    "punishment", "punished", "punishable", "person", "persons", "section", "sections",
    "shall", "whoever", "law", "laws", "act", "offence", "offences", "under", "india",
    "indian", "bns", "bnss", "bsa", "sanhita", "adhiniyam", "court", "case", "someone",
    "somebody", "happens", "happen", "mean", "means", "say", "says", "tell", "explain",
    "please", "legal", "provision", "provisions", "rule", "rules",
}  # fmt: skip
_WORD = re.compile(r"[a-z][a-z0-9]{2,}")


def keyword_query(question: str) -> str:
    """OR of the meaningful words: 'dowry | death'. Postgres stems each word and
    drops ordinary English stopwords; we drop the legal ones above."""
    words = [w for w in _WORD.findall(question.lower()) if w not in LEGAL_STOPWORDS]
    return " | ".join(dict.fromkeys(words))


def keyword_search(question: str, limit: int, law: str | None = None) -> list[Hit]:
    q = keyword_query(question)
    if not q:
        return []
    with db.connection() as conn:
        rows = conn.execute(
            f"""SELECT {COLUMNS} FROM chunks, to_tsquery('english', %(q)s) AS q
                WHERE tsv @@ q AND (%(law)s::text IS NULL OR law = %(law)s)
                ORDER BY ts_rank_cd(tsv, q, 1) DESC   -- 1 = normalise by length
                LIMIT %(limit)s""",
            {"q": q, "law": law, "limit": limit},
        )
        return [Hit(**r) for r in rows]


# ---- 4. fusion ------------------------------------------------------------------
def rrf(ranked: list[tuple[list[Hit], float]], k: int = 60) -> list[Hit]:
    """Weighted Reciprocal Rank Fusion.

    Each hit scores weight / (k + rank) in every list it appears in; scores add up.
    It uses positions only, so a cosine distance never has to be compared with a
    text-rank score. k = 60 (from the original paper) stops rank 1 dominating.
    """
    scores: dict[int, float] = {}
    by_id: dict[int, Hit] = {}
    for hits, weight in ranked:
        for rank, h in enumerate(hits, start=1):
            scores[h.id] = scores.get(h.id, 0.0) + weight / (k + rank)
            if h.id in by_id:
                by_id[h.id].found_by += h.found_by
            else:
                by_id[h.id] = h
    return [by_id[i] for i in sorted(scores, key=scores.__getitem__, reverse=True)]


def group_by_section(hits: list[Hit], top_k: int) -> list[Hit]:
    """top_k counts sections, not chunks: all chunks of one section stay together,
    in reading order, in the place of that section's best chunk."""
    order: list[str] = []
    chunks: dict[str, dict[int, Hit]] = {}
    for h in hits:
        if h.ref not in chunks:
            order.append(h.ref)
            chunks[h.ref] = {}
        chunks[h.ref].setdefault(h.id, h)
    return [
        c for ref in order[:top_k] for c in sorted(chunks[ref].values(), key=lambda c: c.chunk_no)
    ]


# ---- 5. the whole search ---------------------------------------------------------
def search(
    question: str,
    mode: Mode = "hybrid+rerank",
    top_k: int | None = None,
    law: str | None = None,
) -> SearchResult:
    top_k = top_k or settings.top_k
    n = settings.candidates
    timings: dict[str, float] = {}

    def timed(name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        timings[name] = round((time.perf_counter() - t) * 1000, 1)
        return out

    # Independent work in parallel: the embedding API call overlaps the DB queries.
    f_direct = _pool.submit(timed, "direct", direct_lookup, question)
    f_vec = _pool.submit(timed, "embed", query_vector, question) if mode != "keyword" else None
    f_kw = (
        _pool.submit(timed, "keyword", keyword_search, question, n, law)
        if mode != "vector"
        else None
    )

    direct = f_direct.result()
    if direct:
        # The user named the section(s): no need to search or rerank.
        return SearchResult(
            group_by_section(direct, max(top_k, len({h.ref for h in direct}))), True, None, timings
        )

    lists: list[tuple[list[Hit], float]] = []
    if f_vec:
        vec = timed("vector", vector_search, f_vec.result(), n, law)
        for h in vec:
            h.found_by.append("vector")
        lists.append((vec, settings.rrf_weight_vector))
    if f_kw:
        kw = f_kw.result()
        for h in kw:
            h.found_by.append("keyword")
        lists.append((kw, settings.rrf_weight_keyword if f_vec else 1.0))
    candidates = rrf(lists, settings.rrf_k)

    best = None
    if mode == "hybrid+rerank" and candidates:
        scores = timed("rerank", nvidia.rerank, question, [h.search_text for h in candidates])
        for h, s in zip(candidates, scores, strict=True):
            h.score = s
        candidates.sort(key=lambda h: h.score, reverse=True)
        best = candidates[0].score

    return SearchResult(group_by_section(candidates, top_k), False, best, timings)
