"""Step 2: turn lines into one record per section, then check them.

A section is the legal unit: it has its own number, lawyers cite it, and it keeps
an offence with its punishment. So we split on sections, never on word counts.
"""

import re
from dataclasses import dataclass, field

from bns_rag.ingest.extract import Line

SECTION_START = re.compile(r"^(\d{1,3})\.(?!\d)")  # "103. " (sometimes "192.Whoever")
CHAPTER = re.compile(r"^CHAPTER([IVXLC]+)$")  # matched with spaces removed
ILLUSTRATION = re.compile(r"^Illustrations?\.?$")
# Lines that open a new paragraph inside a section
NEW_PARAGRAPH = re.compile(r"^(\(\w{1,5}\)|Explanation|Exception|Provided|Illustration)")
ACT_CITATION = re.compile(r"^\d+ of \d{4}\.?$")  # margin notes like "4 of 1869."
PAGE_CENTRE = 297.5


@dataclass
class Section:
    law: str
    section: int
    page: int  # 1-based, as printed
    chapter: str = ""
    chapter_name: str = ""
    heading: str = ""  # group heading, e.g. "Of offences affecting life"
    title: str = ""  # margin title, e.g. "Punishment for murder"
    paragraphs: list[str] = field(default_factory=list)
    old_sections: list[str] = field(default_factory=list)  # e.g. ["IPC 302"]
    _anchor_y: float = 0.0
    _anchor_page: int = 0

    @property
    def text(self) -> str:
        return "\n".join(self.paragraphs)

    def to_dict(self) -> dict:
        return {
            "law": self.law,
            "section": self.section,
            "title": self.title,
            "chapter": self.chapter,
            "chapter_name": self.chapter_name,
            "heading": self.heading,
            "page": self.page,
            "old_sections": self.old_sections,
            "text": self.text,
        }


def _is_centred(ln: Line) -> bool:
    return ln.x0 > 150 and abs((ln.x0 + ln.x1) / 2 - PAGE_CENTRE) < 20


def clean_title(text: str) -> str:
    title = " ".join(text.split())
    title = re.sub(r"(\w)- (\w)", r"\1-\2", title)  # "search- warrant" broken over lines
    title = re.sub(r"\bo ([fn])\b", r"o\1", title)  # "o f" -> "of" (tiny-font spacing)
    return title.rstrip(".").strip()


def split_sections(lines: list[Line], law: str) -> list[Section]:
    sections: list[Section] = []
    chapter, chapter_name, heading = "", "", ""
    in_chapter_name = False
    current: Section | None = None

    for ln in (x for x in lines if x.kind == "body"):
        text, centred = ln.text, _is_centred(ln)

        if m := CHAPTER.match(text.replace(" ", "")):
            chapter, chapter_name, heading, in_chapter_name = m.group(1), "", "", True
            continue
        if in_chapter_name and centred and text.isupper():  # chapter name may wrap
            chapter_name = f"{chapter_name} {text}".strip()
            continue
        in_chapter_name = False

        # Only the NEXT number starts a section. A line inside a section that
        # happens to begin "2023." must not open a new one.
        expected = current.section + 1 if current else 1
        if (m := SECTION_START.match(text)) and int(m.group(1)) == expected:
            current = Section(
                law=law,
                section=expected,
                page=ln.page + 1,
                chapter=chapter,
                chapter_name=chapter_name.title(),
                heading=heading,
                paragraphs=[text],
                _anchor_y=ln.y0,
                _anchor_page=ln.page,
            )
            sections.append(current)
            continue

        # Short centred line (not "Illustration") = group heading for what follows.
        # One heading is printed in small capitals and extracts as "of abetment".
        if (
            centred
            and not ILLUSTRATION.match(text)
            and len(text) < 120
            and (text[:1].isupper() or text.startswith("of "))
        ):
            heading = text[:1].upper() + text[1:]
            continue
        if current is None:  # Act title and preamble
            continue
        if centred or NEW_PARAGRAPH.match(text):
            current.paragraphs.append(text)
        else:  # wrapped line: "twenty-" + "four" joins with no space
            sep = "" if current.paragraphs[-1].endswith("-") else " "
            current.paragraphs[-1] += sep + text

    _attach_titles(sections, [x for x in lines if x.kind == "margin"])
    return sections


def _margin_titles(margins: list[Line]) -> list[tuple[int, float, str]]:
    """Join margin lines into (page, top_y, title). A title ends with a full stop."""
    titles, parts = [], []
    page, top = 0, 0.0
    for m in margins:
        if ACT_CITATION.match(m.text):
            continue
        if not parts:
            page, top = m.page, m.y0
        parts.append(m.text)
        if m.text.endswith("."):
            titles.append((page, top, clean_title(" ".join(parts))))
            parts = []
    return titles


def _attach_titles(sections: list[Section], margins: list[Line]) -> None:
    """A margin title sits level with its section's first line (within 8pt)."""
    by_page: dict[int, list[Section]] = {}
    for s in sections:
        by_page.setdefault(s._anchor_page, []).append(s)

    for page, top, title in _margin_titles(margins):
        here = by_page.get(page, [])
        best = min(here, key=lambda s: abs(s._anchor_y - top), default=None)
        if best and abs(best._anchor_y - top) < 8 and not best.title:
            best.title = title
            continue
        # A section starting at the top of a page sometimes has its title printed
        # at the foot of the previous page.
        nxt = by_page.get(page + 1, [])
        if nxt and nxt[0]._anchor_y < 100 and not nxt[0].title:
            nxt[0].title = title


class ValidationError(Exception):
    """The parsed sections don't match what we know about the Act."""


def validate(sections: list[Section], law: str, expected: int) -> None:
    """Data-quality gate: fail the run rather than load a broken Act."""
    nums = [s.section for s in sections]
    problems = []
    if nums != list(range(1, expected + 1)):
        missing = sorted(set(range(1, expected + 1)) - set(nums))
        problems.append(f"found {len(nums)} sections, expected {expected}; missing {missing[:10]}")
    if untitled := [s.section for s in sections if not s.title]:
        problems.append(f"{len(untitled)} sections have no title: {untitled[:10]}")
    if empty := [s.section for s in sections if len(s.text) < 20]:
        problems.append(f"sections with almost no text: {empty[:10]}")
    if problems:
        raise ValidationError(f"{law}: " + "; ".join(problems))
