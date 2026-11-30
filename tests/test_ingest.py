"""Parsing the real gazette PDFs: the data-quality checks the pipeline relies on.
No network, no database. ~4 seconds."""

import pytest

from bns_rag.ingest.chunk import header, make_chunks, pieces
from bns_rag.ingest.run import parse_all
from bns_rag.ingest.split import Section, ValidationError, clean_title, validate
from bns_rag.laws import LAWS


@pytest.fixture(scope="module")
def sections() -> dict[tuple[str, int], Section]:
    return {(s.law, s.section): s for s in parse_all()}


def test_every_act_has_exactly_its_sections(sections):
    for law in LAWS.values():
        nums = sorted(n for (code, n) in sections if code == law.code)
        assert nums == list(range(1, law.sections + 1)), law.code


def test_every_section_has_a_title_and_text(sections):
    assert all(s.title for s in sections.values())
    assert all(len(s.text) >= 20 for s in sections.values())


@pytest.mark.parametrize(
    "law, n, title, chapter",
    [
        ("BNS", 103, "Punishment for murder", "VI"),
        ("BNS", 304, "Snatching", "XVII"),
        ("BNSS", 35, "When police may arrest without warrant", "V"),
        ("BSA", 63, "Admissibility of electronic records", "V"),
        # titles that overhang the margin edge (regression: these were lost once)
        (
            "BNS",
            44,
            "Right of private defence against deadly assault when there is "
            "risk of harm to innocent person",
            "III",
        ),
        ("BSA", 170, "Repeal and savings", "XII"),
    ],
)
def test_known_sections(sections, law, n, title, chapter):
    s = sections[(law, n)]
    assert s.title == title
    assert s.chapter == chapter
    assert s.text.startswith(f"{n}.")


def test_old_law_mapping_attached(sections):
    assert "IPC 302" in sections[("BNS", 103)].old_sections
    assert "CrPC 438" in sections[("BNSS", 482)].old_sections
    assert "IEA 65B" in sections[("BSA", 63)].old_sections


def test_validate_rejects_gaps():
    secs = [Section("BNS", n, 1, title="t", paragraphs=["x" * 30]) for n in (1, 2, 4)]
    with pytest.raises(ValidationError, match="missing \\[3\\]"):
        validate(secs, "BNS", 4)


def test_clean_title():
    assert clean_title("Issue of search- warrant.") == "Issue of search-warrant"
    assert clean_title("Punishment o f murder.") == "Punishment of murder"


def test_pieces_split_on_paragraphs_only():
    paras = ["word " * 200, "word " * 200, "word " * 10]
    out = pieces(paras, max_words=350)
    assert len(out) == 2 and out[0].count("word") == 200


def test_every_chunk_carries_its_header(sections):
    s = sections[("BNS", 2)]  # the long definitions section
    chunks = make_chunks([s])
    assert len(chunks) > 1
    assert all(c["search_text"].startswith(header(s)) for c in chunks)
    assert [c["chunk_no"] for c in chunks] == list(range(len(chunks)))
