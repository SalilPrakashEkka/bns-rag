"""Step 1: read a gazette PDF and return its lines of text, in reading order.

Layout of the official gazette PDFs (measured, A4 = 595 x 842 points):
  - the law text is a centre column, roughly x = 112..482
  - each section's short title ("Punishment for murder.") is printed in the side
    margin, level with the section's first line
  - every page starts with a "THE GAZETTE OF INDIA" header; page 1 opens with a
    Hindi/English cover before the Act's title
  - the sections end where the Schedules or the signature block begin

We keep body lines and margin lines apart so the splitter can pin titles to sections.
Nothing here edits the PDF: data/raw is read-only.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

BODY_LEFT, BODY_RIGHT = 112, 482  # outside this band = margin title
MARGIN_OVERHANG = 8  # points a left-margin title may run past BODY_LEFT
HEADER_BOTTOM = 78  # lines starting above this are the running page header

# Some words are printed with no space character between them ("ThisAct maybe").
# Inside a word letters sit < ~0.6pt apart; between words the gap is >= 1pt.
SPACE_GAP = 0.08  # x font size
MIN_GAP = 0.8  # points

# Compared with spaces removed, because spacing in these headings is unreliable.
END_OF_SECTIONS = re.compile(r"^(THE(FIRST|SECOND)?SCHEDULE|DIWAKARSINGH)")


@dataclass(frozen=True)
class Line:
    page: int  # 0-based
    x0: float
    y0: float
    x1: float
    text: str
    kind: str  # "body" or "margin"


def _line_text(line: dict) -> str:
    """Rebuild a line from its characters, putting back spaces the PDF left out."""
    out: list[str] = []
    prev = None
    for span in line["spans"]:
        for ch in span["chars"]:
            c = ch["c"]
            if prev is not None and c != " " and prev["c"] != " ":
                gap = ch["bbox"][0] - prev["bbox"][2]
                if gap > max(SPACE_GAP * span["size"], MIN_GAP):
                    out.append(" ")
            out.append(c)
            prev = ch
    return " ".join("".join(out).split())


def _kind(x0: float, x1: float) -> str:
    """Per line, not per block. Left-margin titles can poke a few points past the
    column edge ("innocent person." ends at x=116), so allow a little overhang."""
    if (x0 < BODY_LEFT - 2 and x1 <= BODY_LEFT + MARGIN_OVERHANG) or x0 >= BODY_RIGHT:
        return "margin"
    return "body"


def _act_start_y(page: pymupdf.Page) -> float:
    """On page 1, skip the cover: the Act starts at the 'THE BHARATIYA ...' title."""
    for _x0, y0, _x1, _y1, text, *_ in page.get_text("blocks"):
        if text.strip().startswith("THE BHARATIYA"):
            return y0 - 1
    return 0.0


def extract_lines(pdf_path: Path) -> list[Line]:
    lines: list[Line] = []
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc):
            top = _act_start_y(page) if page_no == 0 else HEADER_BOTTOM
            page_lines: list[Line] = []
            for block in page.get_text("rawdict")["blocks"]:
                if block.get("type") != 0:  # 1 = image
                    continue
                if block["bbox"][1] < top:
                    continue
                # Line by line: one PDF block can hold a chapter heading plus the next
                # section, or a margin title merged with a margin note.
                for ln in block["lines"]:
                    if text := _line_text(ln):
                        x0, y0, x1, _ = ln["bbox"]
                        page_lines.append(Line(page_no, x0, y0, x1, text, _kind(x0, x1)))

            end_y = min(
                (
                    ln.y0
                    for ln in page_lines
                    if ln.kind == "body" and END_OF_SECTIONS.match(ln.text.replace(" ", ""))
                ),
                default=None,
            )
            if end_y is not None:
                page_lines = [ln for ln in page_lines if ln.y0 < end_y]
            lines.extend(sorted(page_lines, key=lambda ln: (ln.y0, ln.x0)))
            if end_y is not None:
                break
    return lines
