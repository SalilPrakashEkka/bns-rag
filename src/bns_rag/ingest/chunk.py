"""Step 4: sections -> chunks ready to embed.

Most sections fit in one chunk. Long ones (Section 2's definitions, for example)
are split at paragraph boundaries, never mid-sentence. Every chunk's search text
starts with a contextual header ("BNS Section 2 - Definitions | Chapter I: ...")
so a piece cut from the middle of a section still says where it came from.
"""

import hashlib

from bns_rag.ingest.split import Section

MAX_WORDS = 350  # the embedder truncates around 512 tokens; this keeps us well under


def header(s: Section) -> str:
    parts = [f"{s.law} Section {s.section} - {s.title or 'Untitled'}"]
    if s.chapter:
        parts.append(f"Chapter {s.chapter}: {s.chapter_name}")
    if s.heading:
        parts.append(s.heading)
    if s.old_sections:
        parts.append("formerly " + ", ".join(s.old_sections))
    return " | ".join(parts)


def pieces(paragraphs: list[str], max_words: int = MAX_WORDS) -> list[str]:
    """Group whole paragraphs into pieces of at most max_words (a single longer
    paragraph stays whole rather than being cut)."""
    out, cur, count = [], [], 0
    for para in paragraphs:
        n = len(para.split())
        if cur and count + n > max_words:
            out.append("\n".join(cur))
            cur, count = [], 0
        cur.append(para)
        count += n
    if cur:
        out.append("\n".join(cur))
    return out


def make_chunks(sections: list[Section]) -> list[dict]:
    chunks = []
    for s in sections:
        head = header(s)
        for i, piece in enumerate(pieces(s.paragraphs)):
            search_text = f"{head}\n{piece}"
            chunks.append(
                {
                    "law": s.law,
                    "section": s.section,
                    "chunk_no": i,
                    "title": s.title,
                    "chapter": s.chapter,
                    "chapter_name": s.chapter_name,
                    "heading": s.heading,
                    "page": s.page,
                    "old_sections": s.old_sections,
                    "content": piece,  # shown to users and given to the LLM
                    "search_text": search_text,  # what we embed
                    # Re-runs only re-embed chunks whose hash changed.
                    "content_hash": hashlib.sha256(search_text.encode()).hexdigest(),
                }
            )
    return chunks
