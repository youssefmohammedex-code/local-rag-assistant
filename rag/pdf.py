"""Recover document structure from PDFs.

PDF text extraction returns a flat stream of lines per page, so PDF passages had no headings and
none of the context that makes Markdown retrieval work. Real PDFs do carry structure, just not as
markup: headings are set in a larger or bold font. This module reads the font of every line,
learns the body size of each document, turns larger/bold short lines into headings, drops running
headers and footers, turns tables into Markdown (rag.pdf_tables), and returns sections that continue across page breaks (with page numbers
kept for citations).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace

from pypdf import PdfReader

from rag.pdf_tables import Cell, Table, as_row, cells_of, cut_short, find_tables

HEADING_SIZE_RATIO = 1.15  # a line this much larger than body text is a heading candidate
MAX_HEADING_CHARS = 120
MAX_HEADING_SHARE = 0.4  # if more lines than this look like headings, the "body" guess is wrong
MAX_RUNNING_HEADER_CHARS = 60
# Letters a PDF joins into one sign ("o\ufb03ce"): a search for "office" wouldn't find it.
_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"})
_ADDRESS = re.compile(r"(?:https?|file)://\S+(?: \d+/\d+)?$")  # a browser prints it below every page
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z]")


@dataclass
class Line:
    page: int
    text: str
    size: float
    bold: bool
    level: int = 0  # 0 = body text, 1..6 = heading level
    y: float = 0.0
    cells: list[Cell] = field(default_factory=list)
    table: Table | None = None  # set on the lines of a table


def _page_lines(page, number: int) -> list[Line]:
    """Group text runs into lines (same baseline), keeping the dominant font size and weight."""
    runs: list[tuple[float, float, str, float, bool]] = []

    def visit(text, cm, tm, font_dict, font_size):
        if not text:
            return
        scale = abs(tm[3] or 1) * abs(cm[3] or 1)
        y = tm[5] * (cm[3] or 1) + cm[5]
        font = str(font_dict.get("/BaseFont", "")) if font_dict else ""
        bold = any(w in font.lower() for w in ("bold", "black", "heavy", "semibold"))
        runs.append((tm[4] * (cm[0] or 1) + cm[4], y, text.translate(_LIGATURES), (font_size or 0) * scale, bold))

    page.extract_text(visitor_text=visit)
    lines: list[Line] = []
    current: list[tuple[str, float, bool]] = []
    pieces: list[tuple[float, str, float]] = []  # where the line's text stands
    last_y = None

    def flush():
        text = "".join(t for t, _, _ in current).strip()
        if text:
            weights: Counter = Counter()
            bold_chars = 0
            for t, s, b in current:
                weights[round(s * 2) / 2] += len(t.strip())
                bold_chars += len(t.strip()) if b else 0
            size = weights.most_common(1)[0][0] if weights else 0.0
            lines.append(Line(number, text, size, bold_chars > sum(weights.values()) / 2, y=last_y or 0.0, cells=cells_of(pieces)))
        current.clear()
        pieces.clear()

    for x, y, text, size, bold in runs:
        if last_y is not None and abs(y - last_y) > 2:
            flush()
        parts = text.split("\n")
        for i, part in enumerate(parts):
            if i > 0:
                flush()
            current.append((part, size, bold))
            if i == 0:  # where a later line of the same piece starts isn't known
                pieces.append((x, part, size))
            last_y = y
    flush()
    return lines


def with_tables(lines: list[Line], before: list[Line]) -> list[Line]:
    """A page's lines with those of a table replaced by its Markdown rows. `before`: the page before, done."""
    last = next((ln.table for ln in before[:-4:-1] if ln.table), None)  # a footer may follow it
    out: list[Line] = []
    done = 0
    placed = [(ln.y, ln.cells) for ln in lines]
    tables = find_tables(placed, [ln.bold for ln in lines], last)
    starts = {table.used[0] for table in tables}
    for table in tables:
        first = lines[table.used[0]]
        if out and out[-1].table and done == table.used[0]:  # two tables without a line between them stay two
            out.append(replace(first, text="", bold=False, cells=[]))
        out += lines[done:table.used[0]]
        out += [replace(first, text=row, bold=False, cells=[], table=table) for row in table.markdown()]
        done = table.used[-1] + 1
        if done not in starts and cut_short(placed, table):  # a row of one cell, so no table of whole rows
            out.append(replace(lines[done], text=as_row([lines[done].text]), bold=False, cells=[]))
            done += 1
    return out + lines[done:]


def join_tables(pages: list[list[Line]]) -> None:
    """Give the rest of a table on the next page the column names it started with."""
    for before, page in zip(pages, pages[1:], strict=False):
        if not before or not page or not (old := before[-1].table) or not (new := page[0].table) or not new.continues(old):
            continue
        if not old.names or new.names and new.head == old.head:
            continue
        rows = new.rows if new.names and new.head == old.head else [new.head, *new.rows]
        size = sum(ln.table is new for ln in page)
        new.head, new.rows, new.names = old.head, rows, True
        page[:size] = [replace(page[0], text=row) for row in new.markdown()]


def _normalize(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _running_keys(text: str, page: int) -> list[tuple[str, int, int]]:
    """What a line has in common with the same header or footer on other pages: its text, or, for each number in it, the
    text around the numbers and how far the number is from the page's."""
    text = text.strip().lower()
    if (len(text) > MAX_RUNNING_HEADER_CHARS or len(text.split()) > 10) and not _ADDRESS.match(text):
        return []
    return [(text, -1, 0)] + [(_normalize(text), i, int(n) - page) for i, n in enumerate(re.findall(r"\d{1,9}", text))]


def remove_running_headers(pages: list[list[Line]]) -> list[list[Line]]:
    """Drop lines that repeat at the top or bottom of most pages: the same text ("ACME Manual"), or text with a number that
    counts the pages ("Page 3 of 9"). Numbers that differ in another way are content: rows like "P-300 1234 5678" were
    once taken for page numbers, and whole tables were lost."""
    if len(pages) < 2:
        return pages
    if len(pages) == 2:  # little to go by, so only what also stands at the same height
        heights = [{key: line.y for line in lines[:2] + lines[-2:] if not line.table for key in _running_keys(line.text, number)}
                   for number, lines in enumerate(pages, 1)]
        both = {key for key, y in heights[0].items() if abs(y - heights[1].get(key, -1e9)) < 1}
        return [[line for line in lines if line.table or line not in lines[:2] + lines[-2:] or both.isdisjoint(_running_keys(line.text, number))]
                for number, lines in enumerate(pages, 1)]
    counts: Counter = Counter()
    for number, lines in enumerate(pages, 1):
        edge = {key for line in lines[:2] + lines[-2:] if not line.table for key in _running_keys(line.text, number)}
        counts.update(edge)
    # Only short lines: running headers/footers are short, while a body sentence that happens to
    # repeat near the edge of every short page must survive (an early version deleted it).
    repeated = {key for key, n in counts.items() if n >= max(3, len(pages) // 2)}
    return [[line for line in lines if line.table or repeated.isdisjoint(_running_keys(line.text, number))]
            for number, lines in enumerate(pages, 1)]


def _looks_like_heading(line: Line) -> bool:
    text = line.text
    return (2 <= len(text) <= MAX_HEADING_CHARS and any(c.isalpha() for c in text)
            and not text.endswith((".", ",", ";", ":")) and len(text.split()) <= 15)


def assign_heading_levels(lines: list[Line]) -> str | None:
    """Mark headings by font (larger or bold than the body text); fall back to numbered headings
    ("2.1 Setup") for single-font PDFs. Levels follow font size: the largest is level 1.
    Returns how headings were found: "font", "numbered" or None."""
    if not lines:
        return None
    by_size: Counter = Counter()
    for line in lines:
        by_size[line.size] += len(line.text)
    body = by_size.most_common(1)[0][0]
    larger = [ln for ln in lines if not ln.table and ln.size >= body * HEADING_SIZE_RATIO and _looks_like_heading(ln)]
    bold = [ln for ln in lines if ln.bold and abs(ln.size - body) < body * 0.1 and _looks_like_heading(ln)]
    candidates = larger + bold
    if candidates and len(candidates) <= MAX_HEADING_SHARE * len(lines):
        sizes = sorted({ln.size for ln in larger}, reverse=True)
        for ln in larger:
            ln.level = min(sizes.index(ln.size) + 1, 6)
        for ln in bold:
            ln.level = min(len(sizes) + 1, 6)
        return "font"
    numbered = [ln for ln in lines if _NUMBERED.match(ln.text) and _looks_like_heading(ln) and len(ln.text) <= 80]
    if 2 <= len(numbered) <= MAX_HEADING_SHARE * len(lines):
        for ln in numbered:
            if match := _NUMBERED.match(ln.text):
                ln.level = min(match.group(1).count(".") + 1, 6)
        return "numbered"
    return None


def sections(lines: list[Line], use_title: bool = True) -> list[tuple[int, str, str]]:
    """(page, heading path, body) pieces. A section continues across pages; each page of it is its
    own piece so citations keep page numbers. With font headings, the first level-1 heading is the
    document title; numbered headings ("1 Introduction") never are."""
    out: list[tuple[int, str, str]] = []
    title: str | None = None
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    path, page = "", lines[0].page if lines else 1

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            out.append((page, path, body))
        buffer.clear()

    for line in lines:
        if line.page != page:
            flush()
            page = line.page
        if not line.level:
            buffer.append(line.text)
            continue
        flush()
        if use_title and title is None and line.level == 1 and not out and not stack:
            title, path = line.text, line.text
            continue
        while stack and stack[-1][0] >= line.level:
            stack.pop()
        stack.append((line.level, line.text))
        path = " > ".join(([title] if title else []) + [h for _, h in stack])
    flush()
    return out


def scanned_pages(path, pages_with_text: set[int]) -> list[int]:
    """Pages that gave no text but draw an image: most likely scanned, so their words can't be
    searched without OCR. Blank pages (no text, no image) aren't counted."""
    reader = PdfReader(path)
    return [n for n, page in enumerate(reader.pages, start=1)
            if n not in pages_with_text and _draws_image(page.get("/Resources"))]


def scanned_note(pages: list[int]) -> str:
    """How the CLI and the app describe a PDF's scanned pages."""
    shown = ", ".join(map(str, pages[:8])) + (f", … ({len(pages)} pages)" if len(pages) > 8 else "")
    return (f"page{'s' if len(pages) > 1 else ''} {shown} {'have' if len(pages) > 1 else 'has'} no text, only an "
            "image (probably scanned), so the rest of the file was indexed without it (its text needs OCR)")


def _draws_image(resources, depth: int = 0) -> bool:
    """Whether a page's (or form's) resources hold an image, looking one or two forms deep: some
    scanners wrap each page image in a form."""
    if resources is None or depth > 2:
        return False
    xobjects = resources.get_object().get("/XObject")
    for ref in (xobjects.get_object().values() if xobjects else []):
        obj = ref.get_object()
        if obj.get("/Subtype") == "/Image":
            return True
        if obj.get("/Subtype") == "/Form" and _draws_image(obj.get("/Resources"), depth + 1):
            return True
    return False


def read_pdf(path) -> list[tuple[int, str, str]]:
    """Structured pieces of a PDF: (page number, heading path, text). Heading path is "" when the
    PDF has no detectable headings (then each page is one piece, as before)."""
    reader = PdfReader(path)
    pages: list[list[Line]] = []
    for n, page in enumerate(reader.pages, start=1):
        pages.append(with_tables(_page_lines(page, n), pages[-1] if pages else []))
    pages = remove_running_headers(pages)
    join_tables(pages)
    lines = [line for page_lines in pages for line in page_lines]
    found_by = assign_heading_levels(lines)
    return sections(lines, use_title=found_by == "font")
