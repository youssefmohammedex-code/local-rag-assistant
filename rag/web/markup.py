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
from rag.unsourced import uncited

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
_LOOSE = "\ue001"  # and after one whose passage doesn't clearly say the sentence
_JUDGED = re.compile(rf'((?:<a class="cite" href="[^"]*">\d+</a>[ ,]*)+)([{_DOUBT}{_LOOSE}])')
# Around a sentence without a source, meanwhile. Punctuation, so that "**" next to it still starts and ends bold text
_FROM, _TO = "\u2e22", "\u2e23"
_UNSOURCED = re.compile(f"{_FROM}([^{_FROM}{_TO}]*){_TO}")


def _underlined(match: re.Match[str]) -> str:
    """The sentence in a span, unless it starts or ends in the middle of bold text, code or a link."""
    opened: list[str] = []
    for closing, tag in re.findall(r"<(/?)(\w+)[^>]*>", match.group(1)):
        if not closing:
            opened.append(tag)
        elif not opened or opened.pop() != tag:
            return match.group(1)
    return match.group(1) if opened else f'<span class="unsourced">{match.group(1)}</span>'


def answer_html(answer: str, turn: str, checks: Sequence[CitationCheck] = (), unsourced: Sequence[str] = ()) -> str:
    """An answer, each citation a link to `#<turn>-<passage>`. Those of sentences that didn't check out get the class `doubt`, those
    only loosely backed `open`, and the sentences `unsourced` (rag.unsourced) a span with that class."""
    answer = re.sub(f"[{_DOUBT}{_LOOSE}{_FROM}{_TO}]", "", answer)
    marks = [(line, column, _LOOSE if c.loose else _DOUBT) for line, column, c in citations.places(answer, list(checks))]
    marks += [(s.line, *mark) for s in uncited(answer) if s.text in unsourced for mark in ((s.start, _FROM), (s.end, _TO))]
    lines = answer.split("\n")
    for line, column, mark in sorted(marks, reverse=True):
        lines[line] = lines[line][:column] + mark + lines[line][column:]
    page = _UNSOURCED.sub(_underlined, _MARKDOWN.render(shown("\n".join(lines), turn)))
    page = re.sub(f"[{_FROM}{_TO}]", "", page)
    page = _JUDGED.sub(lambda m: m.group(1).replace('class="cite"', f'class="cite {"doubt" if m.group(2) == _DOUBT else "open"}"'), page)
    page = page.replace(_DOUBT, "").replace(_LOOSE, "")
    return page.replace(' <a class="cite', '&nbsp;<a class="cite')  # a number never starts a line on its own


def document_html(text: str, markdown: bool) -> str:
    """A section of a document. Text from a PDF or a plain text file isn't Markdown: it keeps its lines."""
    if markdown or "\n|" in f"\n{text}":  # tables in PDFs are kept as Markdown tables
        return _MARKDOWN.render(text)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    return "".join(f'<p class="plain">{_attribute(p.strip())}</p>' for p in paragraphs)
