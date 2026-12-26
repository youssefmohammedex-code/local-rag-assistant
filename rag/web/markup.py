"""Markdown to HTML for the web app. Answers are written by a model that has read your documents, and documents can hold instructions
meant for it, so neither may bring HTML, images or odd links onto the page (see rag.display)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from rag import citations
from rag.citations import CitationCheck
from rag.display import shown

_CITATION_LINK = re.compile(r"#t\d+-\d+")
_WEB_LINK = re.compile(r"(?:https?://|mailto:)", re.IGNORECASE)


def _open_link(tokens: Sequence[Token], i: int, options: Any, env: Any) -> str:
    href = str(tokens[i].attrs.get("href", ""))
    if _CITATION_LINK.fullmatch(href):
        return f'<a class="cite" href="{href}">'
    if _WEB_LINK.match(href):
        return f'<a href="{_attribute(href)}" target="_blank" rel="noopener noreferrer">'
    return "<a>"  # a file next to the document, or an anchor in it: leads nowhere here


def _attribute(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


_MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": False}).enable(["table", "strikethrough"]).disable("image")
_MARKDOWN.renderer.rules["link_open"] = _open_link  # type: ignore[attr-defined]


_DOUBT = "\ue000"  # stands after a citation that didn't check out, while the Markdown is turned into HTML
_DOUBTED = re.compile(rf'((?:<a class="cite" href="[^"]*">\d+</a>[ ,]*)+){_DOUBT}')


def answer_html(answer: str, turn: str, checks: Sequence[CitationCheck] = ()) -> str:
    """An answer, each citation a link to `#<turn>-<passage>`. Those of sentences that didn't check out get the class `doubt`."""
    lines = answer.replace(_DOUBT, "").split("\n")
    for line, column, _ in sorted(citations.places(answer, list(checks)), key=lambda p: p[:2], reverse=True):
        lines[line] = lines[line][:column] + _DOUBT + lines[line][column:]
    page = _MARKDOWN.render(shown("\n".join(lines), turn))
    page = _DOUBTED.sub(lambda m: m.group(1).replace('class="cite"', 'class="cite doubt"'), page).replace(_DOUBT, "")
    return page.replace(' <a class="cite', '&nbsp;<a class="cite')  # a number never starts a line on its own


def document_html(text: str, markdown: bool) -> str:
    """A section of a document. Text from a PDF or a plain text file isn't Markdown: it keeps its lines."""
    if markdown or "\n|" in f"\n{text}":  # tables in PDFs are kept as Markdown tables
        return _MARKDOWN.render(text)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return "".join(f'<p class="plain">{_attribute(p.strip())}</p>' for p in paragraphs)
