"""Load PDF, Word, HTML, Markdown and plain-text files into page/section-level records. Word and
HTML files are converted to Markdown first (rag.convert), so their headings become sections."""

from __future__ import annotations

import codecs
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rag.convert import docx_to_markdown, html_to_markdown
from rag.pdf import read_pdf

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt", ".docx", ".html", ".htm"}
SUPPORTED_LABEL = ".pdf, .docx, .md, .txt, .html"  # for messages

_HEADING = re.compile(r"(#{1,6})\s+(\S.*)")
MAX_HEADING_CHARS = 200  # a longer "heading" is a paragraph in a heading style: it would be repeated in every passage
_NOTION_ID = re.compile(r"\s+[0-9a-f]{32}$")
_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(\r?\n|\Z)", re.DOTALL)
_SETEXT = re.compile(r" {0,3}(={2,}|-{3,})\s*")
_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?([A-Za-z0-9_.:-]+)""", re.IGNORECASE)


def is_ignored(path: Path, root: Path) -> bool:
    """Hidden files/folders (.obsidian, .git) and Office lock files (~$report.docx)."""
    return any(part.startswith((".", "~$")) for part in path.relative_to(root).parts)


@dataclass(frozen=True)
class Page:
    source: str  # path relative to the docs folder, e.g. "regulations/handbook.pdf"
    page: int  # 1-based page number (always 1 for text and Markdown files)
    text: str
    section: str = ""  # heading path for Markdown, Word and HTML, e.g. "Guide > 7. Modules > Module C"
    part: int = 0  # section index within the file, keeps chunk ids unique


def pretty_source(source: str) -> str:
    """'notes/Arch v2 421ffbd...e2.md' -> 'Arch v2' (drops folder, extension and Notion export ids)."""
    stem = Path(source).stem
    return _NOTION_ID.sub("", stem).strip() or stem


def _unmarked_utf16(data: bytes) -> str | None:
    """The codec of UTF-16 text saved without a byte-order mark: every other byte of Latin text is zero. As UTF-8
    it would decode without an error, to words with a zero byte between their letters that no search finds."""
    sample = data[:4096]
    half = len(sample) // 2
    even, odd = sample[0::2].count(0), sample[1::2].count(0)
    if max(even, odd) < half * 0.5 or min(even, odd) > half * 0.1:
        return None
    return "utf-16-le" if odd > even else "utf-16-be"


def read_text_file(path: Path, html: bool = False) -> str:
    """UTF-16 or UTF-32 when the file starts with their byte-order mark (Notepad's "Unicode") or looks
    like UTF-16 without one, otherwise UTF-8 (with or without BOM), falling back to the charset an HTML page declares and
    then to Windows-1252 instead of silently dropping bytes: legacy Windows files would otherwise
    lose every accented letter and smart quote."""
    data = path.read_bytes()
    text = None
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        text = data.decode("utf-32", errors="replace")
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        text = data.decode("utf-16", errors="replace")
    elif b"\0" in data and (codec := _unmarked_utf16(data)):
        text = data.decode(codec, errors="replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            if html and (match := _CHARSET.search(data[:4096])):
                try:
                    text = data.decode(match.group(1).decode("ascii"), errors="replace")
                except LookupError:  # an unknown charset name
                    pass
    if text is None:
        text = data.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_front_matter(text: str) -> str:
    """Remove a leading YAML front-matter block (Obsidian, Jekyll, Hugo) so metadata isn't indexed."""
    match = _FRONT_MATTER.match(text)
    return text[match.end():] if match else text


def setext_to_atx(lines: list[str]) -> list[str]:
    """Convert setext headings ("Title" underlined with === or ---) to "# Title" / "## Title".
    Only a single-line paragraph directly above the underline counts, so a "---" rule after a
    longer paragraph stays a rule."""
    out: list[str] = []
    in_code = False
    for line in lines:
        if line.lstrip().startswith("```"):
            in_code = not in_code
        prev = out[-1] if out else ""
        if (not in_code and _SETEXT.fullmatch(line) and prev.strip()
                and not prev.lstrip().startswith(("#", "|", "-", "*", ">", "```"))
                and (len(out) < 2 or not out[-2].strip())):
            out[-1] = ("# " if "=" in line else "## ") + prev.strip()
            continue
        out.append(line)
    return out


def _heading(line: str) -> tuple[int, str] | None:
    """(level, text) of a "## Heading" line. Closing marks go ("## Setup ##"), but not the mark of "## C#"."""
    match = _HEADING.match(line)
    if not match:
        return None
    text = match.group(2).rstrip()
    bare = text.rstrip("#")
    if bare != text and bare[-1:].isspace():
        text = bare.rstrip()
    return len(match.group(1)), text


def split_markdown(text: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading_path, body) sections. The first H1 is treated as the document
    title and prefixed to every path. Headings inside fenced code blocks are ignored, and a heading
    longer than MAX_HEADING_CHARS is read as a paragraph."""
    sections: list[tuple[str, str]] = []
    title: str | None = None
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    path, in_code = "", False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((path, body))
        buffer.clear()

    for line in setext_to_atx(strip_front_matter(text.lstrip("﻿")).splitlines()):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        found = None if in_code else _heading(line)
        if found is None or len(found[1]) > MAX_HEADING_CHARS:
            buffer.append(found[1] if found else line)
            continue
        flush()
        level, heading = found
        if title is None and level == 1 and not sections:
            title, path = heading, heading
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        path = " > ".join(([title] if title else []) + [h for _, h in stack])
    flush()
    return sections


def load_documents(docs_dir: Path, skipped: list[str] | None = None,
                   unsupported: list[str] | None = None) -> list[Page]:
    """Load every supported file. Files that yield no text (empty files, scanned PDFs without a
    text layer, unreadable PDFs) are appended to `skipped`, and files of other types (.pptx,
    .xlsx, ...) to `unsupported`, instead of disappearing silently."""
    pages: list[Page] = []
    for source, path in document_files(docs_dir, unsupported).items():
        file_pages = load_file(path, source)
        if not file_pages and skipped is not None:
            skipped.append(source)
        pages += file_pages
    return pages


def document_files(docs_dir: Path, unsupported: list[str] | None = None) -> dict[str, Path]:
    """{source: path} for every supported file, sorted by source. Other file types go to `unsupported`."""
    docs_dir = Path(docs_dir)
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs folder not found: {docs_dir}")
    files: dict[str, Path] = {}
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or is_ignored(path, docs_dir):
            continue
        source = path.relative_to(docs_dir).as_posix()
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            files[source] = path
        elif unsupported is not None:
            unsupported.append(source)
    return files


def save_document(docs_dir: Path, name: str, data: bytes | memoryview) -> bool:
    """Save an uploaded file in the docs folder under its own name, without any folder in it. True if it replaced a
    file. Written next to it first, so a failure (a full disk, a target open in Word) leaves the old file whole."""
    target = docs_dir / Path(name).name
    replaced = target.exists()
    partial = docs_dir / f".{target.name}.part"  # hidden: never indexed
    try:
        partial.write_bytes(data)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return replaced


def load_file(path: Path, source: str) -> list[Page]:
    """The pages of one file; empty if it has no extractable text. OSError if it can't be opened."""
    suffix = path.suffix.lower()
    pages: list[Page] = []
    if suffix == ".pdf":
        try:
            for part, (number, section, body) in enumerate(read_pdf(path), start=1):
                pages.append(Page(source, number, body, section=section, part=part))
        except PermissionError:
            raise
        except Exception:  # corrupt or encrypted PDF: skip it, report it
            return []
    elif suffix in (".md", ".docx", ".html", ".htm"):
        try:
            if suffix == ".docx":
                text = docx_to_markdown(path)
            elif suffix == ".md":
                text = read_text_file(path)
            else:
                text = html_to_markdown(read_text_file(path, html=True))
        except PermissionError:
            raise
        except Exception:  # corrupt or password-protected .docx: skip it, report it
            return []
        for part, (section, body) in enumerate(split_markdown(text), start=1):
            pages.append(Page(source, 1, body, section=section, part=part))
    else:
        text = read_text_file(path)
        if text.strip():
            pages.append(Page(source, 1, text))
    return pages


# Added to the fingerprint of these files, so that a better reader indexes them again, and only them.
READER_VERSIONS = {".pdf": "-3"}  # 2: tables (rag.pdf_tables); 3: two columns, and headings between tables


def file_hash(path: Path) -> str:
    """Fingerprint of a file's bytes: an edit changes it, a touch or copy doesn't."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] + READER_VERSIONS.get(Path(path).suffix.lower(), "")
