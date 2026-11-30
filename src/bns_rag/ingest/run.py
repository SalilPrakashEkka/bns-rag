"""Ingestion pipeline, no API calls:  PDF -> lines -> sections -> checks -> chunks.

    uv run python -m bns_rag.ingest.run

Writes data/processed/{sections,chunks}.jsonl plus manifest.json (source PDF hashes,
counts, time). Any data-quality failure stops the run before anything is written,
so a broken parse can never reach the database.
"""

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from bns_rag.config import PROCESSED_DIR, RAW_DIR
from bns_rag.ingest.chunk import make_chunks
from bns_rag.ingest.extract import extract_lines
from bns_rag.ingest.mapping import attach_old_sections, load_mapping
from bns_rag.ingest.split import Section, split_sections, validate
from bns_rag.laws import LAWS

log = logging.getLogger("bns_rag.ingest")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_all(raw_dir: Path = RAW_DIR) -> list[Section]:
    sections: list[Section] = []
    for law in LAWS.values():
        t = time.perf_counter()
        parsed = split_sections(extract_lines(raw_dir / law.file), law.code)
        validate(parsed, law.code, law.sections)  # raises on any problem
        log.info("%s: %d sections OK (%.1fs)", law.code, len(parsed), time.perf_counter() - t)
        sections += parsed
    attach_old_sections(sections, load_mapping())  # raises on any bad mapping row
    return sections


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)  # atomic: readers never see a half-written file


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sections = parse_all()
    chunks = make_chunks(sections)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED_DIR / "sections.jsonl", [s.to_dict() for s in sections])
    write_jsonl(PROCESSED_DIR / "chunks.jsonl", chunks)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": {law.file: sha256(RAW_DIR / law.file) for law in LAWS.values()},
        "sections": {c: sum(s.law == c for s in sections) for c in LAWS},
        "chunks": len(chunks),
        "mapped_old_sections": sum(len(s.old_sections) for s in sections),
    }
    (PROCESSED_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("wrote %d sections, %d chunks -> %s", len(sections), len(chunks), PROCESSED_DIR)


if __name__ == "__main__":
    main()
