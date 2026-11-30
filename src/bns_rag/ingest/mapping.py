"""Step 3: tag sections with the old-law section they replaced (IPC 302 -> BNS 103).

There is no official machine-readable table and unofficial ones disagree, so we keep
a small hand-made CSV and check every row against the official text: the new
section's title or opening must contain the row's check_word.
"""

import csv
from pathlib import Path

from bns_rag.config import ROOT
from bns_rag.ingest.split import Section

MAPPING_FILE = ROOT / "data" / "reference" / "old_to_new.csv"


class MappingError(Exception):
    pass


def load_mapping(path: Path = MAPPING_FILE) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def attach_old_sections(sections: list[Section], rows: list[dict]) -> None:
    """Adds e.g. "IPC 302" to BNS 103.old_sections. Raises if any row fails its check."""
    index = {(s.law, s.section): s for s in sections}
    problems = []
    for row in rows:
        old = f"{row['old_law']} {row['old_section']}"
        target = index.get((row["new_law"], int(row["new_section"])))
        if target is None:
            problems.append(f"{old}: {row['new_law']} {row['new_section']} does not exist")
            continue
        haystack = f"{target.title} {target.text[:300]}".lower()
        if row["check_word"].lower() not in haystack:
            problems.append(
                f"{old} -> {target.law} {target.section} ('{target.title}') "
                f"does not mention '{row['check_word']}'"
            )
            continue
        target.old_sections.append(old)
    if problems:
        raise MappingError("; ".join(problems))
