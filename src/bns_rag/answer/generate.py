"""Grounded answers with citations that are checked in code.

Hallucination is handled in layers:
  1. retrieval quality (search/retrieve.py)
  2. refuse before the LLM when the reranker's best score is too low
  3. a strict prompt: only the given sections, cite every claim, NOT_FOUND exit
  4. every [LAW n] citation is checked against the sections actually given
User text only ever goes in the user message, never in the system rules.
"""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from psycopg.types.json import Jsonb

from bns_rag import db, nvidia
from bns_rag.config import settings
from bns_rag.search.retrieve import Hit, Mode, SearchResult, search

PROMPT_VERSION = "v2.1"  # bump when the prompt changes: invalidates cached answers
NOT_FOUND = (
    "I couldn't find this in the BNS, BNSS or BSA. These laws may not cover your "
    "question. Try rephrasing it, or ask a lawyer."
)
DISCLAIMER = "This is legal information, not legal advice."

SYSTEM_PROMPT = """You answer questions about India's new criminal laws: the Bharatiya \
Nyaya Sanhita (BNS), the Bharatiya Nagarik Suraksha Sanhita (BNSS) and the Bharatiya \
Sakshya Adhiniyam (BSA), in force since 1 July 2024.

Rules:
1. Use ONLY the law sections in the user's message. No outside knowledge. Never use an \
old IPC, CrPC or Evidence Act number unless it appears in those sections.
2. Cite the section after every statement in square brackets: [BNS 103], or with the \
sub-section: [BNSS 35(1)(b)].
3. If the sections do not answer the question, reply with exactly: NOT_FOUND
4. Plain, simple English. Explain what the law says; do not advise on anyone's own case.
5. Be brief: the direct answer first, then the key details (punishment, conditions)."""

CITATION = re.compile(r"\b(BNSS|BNS|BSA)\s+(\d{1,3})(?!\d)")


@dataclass
class Source:
    ref: str
    title: str
    excerpt: str
    old_sections: list[str]
    score: float | None


@dataclass
class Answer:
    question: str
    answer: str
    found: bool
    sources: list[Source] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    bad_citations: list[str] = field(default_factory=list)  # cited but never given
    disclaimer: str = DISCLAIMER
    cached: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)


def merge_sections(hits: list[Hit]) -> list[Hit]:
    """Join a long section's chunks back together: one block per section."""
    merged: dict[str, Hit] = {}
    for h in hits:
        if h.ref not in merged:
            merged[h.ref] = Hit(**{**asdict(h), "found_by": list(h.found_by)})
        else:
            m = merged[h.ref]
            m.content += "\n" + h.content
            if h.score is not None and (m.score is None or h.score > m.score):
                m.score = h.score
    return list(merged.values())


def build_user_message(question: str, sections: list[Hit]) -> str:
    blocks = []
    for s in sections:
        old = f" (formerly {', '.join(s.old_sections)})" if s.old_sections else ""
        blocks.append(f"[{s.ref}] {s.title}{old}\n{s.content}")
    return "Sections:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def check_citations(text: str, given: set[str]) -> tuple[list[str], list[str]]:
    cited = list(dict.fromkeys(f"{law} {n}" for law, n in CITATION.findall(text)))
    return cited, [c for c in cited if c not in given]


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _sources(sections: list[Hit], cited: list[str]) -> list[Source]:
    used = [s for s in sections if s.ref in cited] or sections
    return [Source(s.ref, s.title, s.content[:300], s.old_sections, s.score) for s in used]


def should_refuse(result: SearchResult) -> bool:
    if not result.hits:
        return True
    if result.direct or result.best_score is None:  # named section, or no reranker
        return False
    return result.best_score < settings.refuse_below


def finish(question: str, text: str, sections: list[Hit], timings: dict) -> Answer:
    text = _strip_thinking(text)
    if not text or text.strip() == "NOT_FOUND":
        return Answer(question, NOT_FOUND, False, timings_ms=timings)
    cited, bad = check_citations(text, {s.ref for s in sections})
    if bad:
        text += (
            f"\n\nNote: this answer mentions {', '.join(bad)}, which was not among the "
            "sections retrieved. Check it separately."
        )
    return Answer(question, text, True, _sources(sections, cited), cited, bad, timings_ms=timings)


# ---- cache ---------------------------------------------------------------------
def cache_key(question: str, mode: str) -> str:
    norm = " ".join(question.lower().split()).rstrip("?.! ")
    raw = f"{norm}|{mode}|{settings.llm_model}|{PROMPT_VERSION}|{settings.refuse_below}"
    return hashlib.sha256(raw.encode()).hexdigest()


def cache_get(key: str) -> Answer | None:
    with db.connection() as conn:
        row = conn.execute(
            "UPDATE answer_cache SET hits = hits + 1 WHERE key = %s RETURNING response", (key,)
        ).fetchone()
    if not row:
        return None
    data = row["response"]
    data["sources"] = [Source(**s) for s in data["sources"]]
    return Answer(**{**data, "cached": True})


def cache_put(key: str, ans: Answer) -> None:
    with db.connection() as conn:
        conn.execute(
            """INSERT INTO answer_cache (key, question, response) VALUES (%s, %s, %s)
               ON CONFLICT (key) DO UPDATE SET response = EXCLUDED.response""",
            (key, ans.question, Jsonb(asdict(ans))),
        )


# ---- entry points ----------------------------------------------------------------
def _prepare(question: str, mode: Mode) -> tuple[SearchResult, list[Hit], list[dict]]:
    result = search(question, mode=mode)
    sections = merge_sections(result.hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, sections)},
    ]
    return result, sections, messages


def answer(question: str, mode: Mode = "hybrid+rerank", use_cache: bool = True) -> Answer:
    key = cache_key(question, mode)
    if use_cache and (hit := cache_get(key)):
        return hit
    result, sections, messages = _prepare(question, mode)
    if should_refuse(result):
        ans = Answer(question, NOT_FOUND, False, timings_ms=result.timings_ms)
    else:
        text = nvidia.chat(messages)
        ans = finish(question, text, sections, result.timings_ms)
    if use_cache:
        cache_put(key, ans)
    return ans


def answer_stream(question: str, mode: Mode = "hybrid+rerank") -> Iterator[dict]:
    """Events for a streaming UI: {"type": "token", "text": ...} while the model
    writes, then {"type": "done", "answer": {...}} with checked citations."""
    key = cache_key(question, mode)
    if hit := cache_get(key):
        yield {"type": "token", "text": hit.answer}
        yield {"type": "done", "answer": asdict(hit)}
        return
    result, sections, messages = _prepare(question, mode)
    if should_refuse(result):
        ans = Answer(question, NOT_FOUND, False, timings_ms=result.timings_ms)
        yield {"type": "token", "text": NOT_FOUND}
    else:
        parts = []
        for piece in nvidia.chat_stream(messages):
            parts.append(piece)
            yield {"type": "token", "text": piece}
        ans = finish(question, "".join(parts), sections, result.timings_ms)
    cache_put(key, ans)
    yield {"type": "done", "answer": json.loads(json.dumps(asdict(ans)))}
