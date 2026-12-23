"""Broken files, or files made to do harm, are read quickly and in little memory."""

import time
import zipfile

import pytest

from rag.convert import docx_to_markdown, html_to_markdown
from rag.loaders import MAX_HEADING_CHARS, load_file, split_markdown

SECONDS = 5  # each of these files took far longer, or gigabytes, before; now a fraction of a second


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
def test_utf16_without_a_byte_order_mark(tmp_path, codec):
    (tmp_path / "a.txt").write_bytes("Parking costs 300 EGP.".encode(codec))
    assert load_file(tmp_path / "a.txt", "a.txt")[0].text == "Parking costs 300 EGP."


def test_a_stray_zero_byte_does_not_make_a_file_utf16(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"Parking costs\x00 300 EGP.")
    assert load_file(tmp_path / "a.txt", "a.txt")[0].text.startswith("Parking costs")


@pytest.mark.parametrize("line,heading", [
    ("## Setup", "Setup"), ("## Setup ##", "Setup"), ("##   Setup   ", "Setup"),
    ("## C#", "C#"), ("## C# ##", "C#"), ("## Issue #5", "Issue #5"),
])
def test_closing_marks_of_a_heading(line, heading):
    assert split_markdown(f"{line}\n\ntext") == [(heading, "text")]


def test_a_paragraph_in_a_heading_style_is_text():
    long = "word " * MAX_HEADING_CHARS
    assert split_markdown(f"## Setup\n\n# {long}\n\nmore") == [("Setup", f"{long.strip()}\n\nmore")]


@pytest.mark.parametrize("read,text", [
    (split_markdown, "# a" + " " * 4000 + "b\n\ntext"),
    (html_to_markdown, "<h1>a" + " #" * 20000 + " b</h1><p>text"),
    (html_to_markdown, "<p>text " + "<a b='" * 6000),
    (html_to_markdown, "<p>text " + "<!--" * 40000),
    (html_to_markdown, "<table>" + "<tr><td>a" * 6000 + "<tr>" + "<td>b" * 6000 + "</table>"),
    (html_to_markdown, "<ul><li>a" * 10000),
], ids=["spaces in a heading", "heading marks", "open tags", "open comments", "wide table", "deep list"])
def test_files_that_took_minutes_or_gigabytes(read, text):
    start = time.perf_counter()
    assert read(text)
    assert time.perf_counter() - start < SECONDS


def test_an_absurd_list_level_in_word(tmp_path):
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    item = ('<w:p><w:pPr><w:numPr><w:ilvl w:val="1000000000000"/><w:numId w:val="1"/></w:numPr></w:pPr>'
            "<w:r><w:t>item</w:t></w:r></w:p>")
    with zipfile.ZipFile(tmp_path / "a.docx", "w") as archive:
        archive.writestr("word/document.xml", f"<w:document {ns}><w:body>{item}</w:body></w:document>")
    assert docx_to_markdown(tmp_path / "a.docx").strip() == "- item"


def test_a_page_with_many_ordinary_tags_is_unchanged():
    page = "".join(f'<p>Row {i}: <a href="x">a</a> &lt; b</p>' for i in range(400))
    assert html_to_markdown(page).startswith("Row 0: a < b\n\nRow 1: a < b")
