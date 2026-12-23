"""Single list entries, searched next to the passages.

A reference packs several settings into one passage ("* delay : ...", "* disable : ..."), so its embedding is about
none of them in particular, and a question about one setting misses it. The model then answers with whatever setting it
was shown. Each entry is therefore also embedded alone, under the name of its section or file, and the few closest to
a question are shown after the passages, from the same documents only (docs/EVALUATION.md, "Settings lost inside long lists")."""

from __future__ import annotations

import re
from pathlib import PurePath

from rag.chunking import Chunk, normalize
from rag.loaders import Page

ENTRIES_SHOWN = 8  # closest entries added to a question's passages, those already in them included
MIN_ENTRIES = 3  # a section with fewer is short enough to be found as a passage
MIN_CHARS = 30  # without its links: a table of contents says nothing
MAX_CHARS = 1000

_ITEM = re.compile(r"\s*(?:[*+-]|\d+[.)])\s+\S")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")


def list_entries(text: str) -> list[str]:
    """The list items of a text, each with the lines that continue it. Code blocks hold none."""
    out: list[str] = []
    current: list[str] = []
    code = False
    for line in [*text.split("\n"), ""]:
        if line.strip().startswith("```"):
            code = not code
        item = not code and _ITEM.match(line)
        if current and (item or code or not line.strip()):
            out.append("\n".join(current))
            current = []
        if item or (current and not line.strip().startswith("```")):
            current.append(line)
    return out


def entry_chunks(pages: list[Page]) -> list[Chunk]:
    """Every distinct entry of the sections that have at least MIN_ENTRIES of them."""
    chunks: list[Chunk] = []
    for page in pages:
        found = [e[:MAX_CHARS] for e in dict.fromkeys(list_entries(normalize(page.text)))
                 if len(_URL.sub("", _LINK.sub(r"\1", e))) >= MIN_CHARS]
        if len(found) >= MIN_ENTRIES:
            chunks += [Chunk(f"{page.source}::p{page.page}::s{page.part}::e{i}", e, page.source, page.page, page.section)
                       for i, e in enumerate(found)]
    return chunks


def embedded_text(entry: Chunk) -> str:
    """What is embedded for an entry: "initial : the initial counter value" is found only with "tqdm" next to it."""
    return f"{entry.section or PurePath(entry.source).stem}\n{entry.text}"
