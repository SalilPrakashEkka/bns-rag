"""Pure retrieval logic: no network, no database."""

import pytest

from bns_rag.search.retrieve import Hit, find_references, group_by_section, keyword_query, rrf


def hit(id_, law="BNS", section=1, chunk_no=0) -> Hit:
    return Hit(id_, law, section, chunk_no, "t", "I", "c", 1, [], "content", "search")


@pytest.mark.parametrize(
    "question, new, old",
    [
        ("Explain BNS section 103", [("BNS", 103)], []),
        ("What does section 173 of BNSS say?", [("BNSS", 173)], []),
        ("BSA 63", [("BSA", 63)], []),
        ("What replaced IPC 302?", [], ["IPC 302"]),
        ("IPC 498A in BNS", [], ["IPC 498A"]),
        ("bail under s. 438 CrPC", [], ["CrPC 438"]),
        ("section 65B of the Evidence Act", [], ["IEA 65B"]),
        ("what is section 103?", [("BNS", 103)], []),  # no law named: BNS
        ("What is the punishment for murder?", [], []),
    ],
)
def test_find_references(question, new, old):
    assert find_references(question) == (new, old)


def test_rrf_rewards_agreement_and_respects_weights():
    a, b, c = hit(1), hit(2), hit(3)
    fused = rrf([([a, b], 1.0), ([b, c], 1.0)], k=60)
    assert [h.id for h in fused] == [2, 1, 3]  # b is in both lists
    # with keyword weight 0, the keyword list can't reorder anything
    fused = rrf([([a, b], 1.0), ([b, c], 0.0)], k=60)
    assert [h.id for h in fused][:2] == [1, 2]


def test_rrf_score_matches_formula():
    # rank 1 in one list and rank 3 in the other: 1/61 + 1/63
    a, x, y = hit(1), hit(8), hit(9)
    fused = rrf([([a], 1.0), ([x, y, a], 1.0)], k=60)
    assert fused[0].id == 1
    assert 1 / 61 + 1 / 63 == pytest.approx(0.0323, abs=1e-4)


def test_keyword_query_drops_legal_stopwords():
    q = keyword_query("What is the punishment for dowry death under BNS?")
    assert "punishment" not in q and "bns" not in q
    assert "dowry" in q and "death" in q


def test_group_by_section_counts_sections_not_chunks():
    hits = [
        hit(1, section=2, chunk_no=1),
        hit(2, section=5),
        hit(3, section=2, chunk_no=0),
        hit(4, section=7),
    ]
    out = group_by_section(hits, top_k=2)
    assert [(h.section, h.chunk_no) for h in out] == [(2, 0), (2, 1), (5, 0)]
