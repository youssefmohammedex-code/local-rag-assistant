"""A PDF as it looks: pictures of its pages, and where on them a sentence stands.

The index keeps the text that pypdf reads (rag.pdf), with tables rebuilt and running headers left out. Here PDFium draws the page and
says where each letter is, so a sentence is found by its letters alone, without spaces, line ends and table lines."""

from __future__ import annotations

import ctypes
import io
import re
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw

WIDTHS = (700, 1000, 1400, 2000)  # pixels: a few sizes, so the browser can keep them
MAX_HEIGHT = 6000  # pixels, for pages like a receipt
MIN_PIECE = 8  # letters in a row, where a sentence isn't found as a whole
_GRID = 1_000_000  # PDFium gives places on the page in whole steps
_NO_LETTER = re.compile(r"[\s|*_`…\u200b\x00-\x1f\ufffe\uffff\-\u00ad\u2010\u2011]")  # with hyphens: they break words at a line's end

Box = tuple[float, float, float, float]  # left, top, width, height: in points in the PDF (up is negative), or as shares of the page
Turn = Callable[[Box], Box]  # from the first to the second


@dataclass(frozen=True)
class Place:
    page: int
    boxes: list[Box]  # one for each line


def version(path: Path) -> str:
    """Changes with the file. The time alone isn't enough: two files saved right after each other can have the same."""
    about = path.stat()
    return f"{about.st_mtime_ns}-{about.st_size}"


def _letters(text: str) -> str:
    return _NO_LETTER.sub("", unicodedata.normalize("NFKC", text))


class PdfPages:
    """PDFium isn't safe to use from several threads, so one thing is done at a time. The last document stays open, but not its file:
    Windows wouldn't let anyone replace it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[Path, str] | None = None
        self._pdf: pdfium.PdfDocument | None = None

    def _open(self, path: Path) -> pdfium.PdfDocument:
        key = (path, version(path))
        if self._pdf is None or self._key != key:
            fresh = pdfium.PdfDocument(path.read_bytes())
            if self._pdf is not None:
                self._pdf.close()
            self._key, self._pdf = key, fresh
        return self._pdf

    def sizes(self, path: Path) -> list[tuple[float, float]]:
        """Width and height of every page as it is shown, in points."""
        with self._lock:
            pdf = self._open(path)
            return [pdf.get_page_size(i) for i in range(len(pdf))]

    def picture(self, path: Path, number: int, width: int) -> bytes:
        """Page `number` (from 1) as a PNG, in the next larger of WIDTHS."""
        wanted = next((w for w in WIDTHS if w >= width), WIDTHS[-1])
        with self._lock:
            pdf = self._open(path)
            if not 1 <= number <= len(pdf):
                raise IndexError(number)
            page = pdf[number - 1]
            try:
                across, down = page.get_size()
                bitmap = page.render(scale=min(wanted / max(across, 1), MAX_HEIGHT / max(down, 1)))
                image = bitmap.to_pil().copy()
                bitmap.close()
            finally:
                page.close()
        out = io.BytesIO()
        image.save(out, "PNG", compress_level=3)
        return out.getvalue()

    def find(self, path: Path, number: int, sentences: list[str]) -> list[Place]:
        """Where the sentences stand: on page `number`, or on the next or the one before, as a passage can run over the end of its page."""
        found = []
        with self._lock:
            pdf = self._open(path)
            letters: dict[int, tuple[str, list[Box], Turn]] = {}
            for sentence in sentences:
                wanted = _letters(sentence)
                if place := next((p for look in (_locate, _locate_pieces) for n in (number, number + 1, number - 1)
                                  if (p := self._place(pdf, n, wanted, look, letters))), None):
                    found.append(place)
        return found

    def _place(self, pdf: pdfium.PdfDocument, n: int, wanted: str, look: Callable[[str, str, list[Box]], list[Box]],
               letters: dict[int, tuple[str, list[Box], Turn]]) -> Place | None:
        if not 1 <= n <= len(pdf):
            return None
        if n not in letters:
            letters[n] = _read(pdf, n)
        text, places, turn = letters[n]
        boxes = [turn(line) for line in look(wanted, text, places)]
        if not boxes or not all(0 <= x + w / 2 <= 1 and 0 <= y + h / 2 <= 1 for x, y, w, h in boxes):  # in a margin that was cut off
            return None
        return Place(n, boxes)


def _read(pdf: pdfium.PdfDocument, number: int) -> tuple[str, list[Box], Turn]:
    """The letters of a page, the box around each, and where such a box is on the page as it is shown."""
    page = pdf[number - 1]
    text = page.get_textpage()
    letters: list[str] = []
    boxes: list[Box] = []
    rect, x, y = raw.FS_RECTF(), ctypes.c_int(), ctypes.c_int()

    def shown(across: float, down: float) -> tuple[float, float]:  # this also turns rotated pages and cuts off margins
        raw.FPDF_PageToDevice(page, 0, 0, _GRID, _GRID, 0, across, down, ctypes.byref(x), ctypes.byref(y))
        return x.value / _GRID, y.value / _GRID
    try:
        for i in range(text.count_chars()):
            code = raw.FPDFText_GetUnicode(text, i)
            same = _letters(chr(code)) if code <= 0x10FFFF else ""  # one sign can be several letters: "ffi"
            if same and raw.FPDFText_GetLooseCharBox(text, i, ctypes.byref(rect)):
                letters.append(same)
                boxes += [(rect.left, -rect.top, rect.right - rect.left, rect.top - rect.bottom)] * len(same)
        (ox, oy), (ax, ay), (bx, by) = shown(0, 0), shown(1000, 0), shown(0, -1000)
    finally:
        text.close()
        page.close()

    def turn(box: Box) -> Box:
        left, top, width, height = box
        corners = [(ox + (ax - ox) * u / 1000 + (bx - ox) * v / 1000, oy + (ay - oy) * u / 1000 + (by - oy) * v / 1000)
                   for u, v in ((left, top), (left + width, top + height))]
        (x0, x1), (y0, y1) = (sorted(c) for c in zip(*corners, strict=True))
        return round(x0, 5), round(y0, 5), round(x1 - x0, 5), round(y1 - y0, 5)
    return "".join(letters), boxes, turn


def _locate(wanted: str, letters: str, boxes: list[Box]) -> list[Box]:
    """The lines of a sentence. Every letter has to be there: a mark on "45 euros" must never prove "46 euros"."""
    starts = _starts(wanted, letters, boxes)
    return _lines(boxes[starts[0]:starts[0] + len(wanted)]) if starts else []


def _locate_pieces(wanted: str, letters: str, boxes: list[Box]) -> list[Box]:
    """The same for a table's row that is drawn in another order than it is read: long pieces that stand next to each other."""
    out: list[Box] = []
    while wanted:
        size = next((n for n in range(len(wanted), MIN_PIECE - 1, -1) if wanted[:n] in letters and not wanted[n - 1:n + 1].isdigit()), 0)
        starts = _starts(wanted[:size], letters, boxes)
        if not starts:
            return []
        near = min(starts, key=lambda at: abs(boxes[at][1] - out[0][1]) if out else 0)
        if out and abs(boxes[near][1] - out[0][1]) > 3 * out[0][3]:
            return []
        out += _lines(boxes[near:near + size])
        wanted = wanted[size:]
    return out


def _starts(wanted: str, letters: str, boxes: list[Box]) -> list[int]:
    """Where `wanted` begins, unless that cuts a number: "Chapter 2" isn't in "Chapter 20"."""
    def one_number(i: int) -> bool:  # whether the signs before and at `i` belong together
        if not 0 < i < len(letters) or not (letters[i - 1].isdigit() and letters[i].isdigit()):
            return False
        (x, y, w, h), (next_x, next_y, _, _) = boxes[i - 1], boxes[i]
        return abs(next_y - y) < 0.5 * h and next_x - (x + w) < 0.12 * h
    found = [m.start() for m in re.finditer(f"(?={re.escape(wanted)})", letters)] if wanted else []
    return [i for i in found if not one_number(i) and not one_number(i + len(wanted))]


def _lines(boxes: list[Box]) -> list[Box]:
    """One box for each line of text instead of one for each letter."""
    out: list[Box] = []
    for left, top, width, height in boxes:
        if out:
            x, y, w, h = out[-1]
            if min(top + height, y + h) - max(top, y) > 0.5 * min(height, h) and left >= x - 5:
                right, bottom = max(x + w, left + width), max(y + h, top + height)
                out[-1] = (x, min(y, top), right - x, bottom - min(y, top))
                continue
        out.append((left, top, width, height))
    return out
