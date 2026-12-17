"""Turn Word (.docx) and HTML files into Markdown, so they go through the same heading-aware
splitting as .md files: headings become the section path, list items stay list items and
tables stay tables. Standard library only (zipfile, ElementTree, html.parser)."""

from __future__ import annotations

import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_SPACES = re.compile(r"\s+")
_HEADING_NAME = re.compile(r"heading\s*([1-9])$")
_MAX_XML = 100 * 1024 * 1024  # refuse a document.xml that unpacks to more than this (zip bomb)


def _clean(text: str) -> str:
    return _SPACES.sub(" ", text).strip()


_ANCHOR = re.compile(r"(?:\s+#|\s*[¶§🔗])+$")  # heading link marks ("Usage ¶", "Usage #"), not "C#"


def _heading(text: str) -> str:
    return _ANCHOR.sub("", text) or text


def _table(rows: list[list[str]]) -> list[str]:
    """Rows of cell texts as a Markdown table; the first row is the header."""
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    lines = []
    for i, row in enumerate(rows):
        cells = [c.replace("|", "\\|") for c in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
        if i == 0:
            lines.append("|" + " --- |" * width)
    return ["", *lines, ""]


# ---------------------------------------------------------------- Word

def _read_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element | None:
    try:
        info = archive.getinfo(name)
    except KeyError:
        return None
    if info.file_size > _MAX_XML:
        raise ValueError(f"{name} is too large to read")
    return ElementTree.fromstring(archive.read(name))


def _attr(element: ElementTree.Element | None, tag: str) -> str | None:
    """The w:val of a child element, e.g. _attr(pPr, "pStyle") -> "Heading1"."""
    if element is None:
        return None
    child = element.find(_W + tag)
    return None if child is None else child.get(_W + "val")


class _Styles:
    """Which paragraph styles are headings (and at what level) and which are lists."""

    def __init__(self, root: ElementTree.Element | None):
        self.level: dict[str, int] = {}
        self.numbered: dict[str, tuple[str, int]] = {}  # style id -> (numId, ilvl) for list styles
        if root is None:
            return
        for style in root.iter(_W + "style"):
            if style.get(_W + "type") != "paragraph":
                continue
            sid = style.get(_W + "styleId") or ""
            name = (_attr(style, "name") or "").strip().lower()
            ppr = style.find(_W + "pPr")
            if name == "title":
                self.level[sid] = 1
            elif match := _HEADING_NAME.match(name):
                self.level[sid] = int(match.group(1))
            elif (outline := _attr(ppr, "outlineLvl")) is not None and outline.isdigit() and int(outline) < 9:
                self.level[sid] = int(outline) + 1
            num = ppr.find(_W + "numPr") if ppr is not None else None
            if num is not None and (num_id := _attr(num, "numId")):
                self.numbered[sid] = (num_id, int(_attr(num, "ilvl") or 0))


class _Numbering:
    """Whether a list (numId, level) is bulleted or numbered, from word/numbering.xml."""

    def __init__(self, root: ElementTree.Element | None):
        self.formats: dict[tuple[str, int], str] = {}
        if root is None:
            return
        abstract: dict[str, dict[int, str]] = {}
        for item in root.iter(_W + "abstractNum"):
            levels = {}
            for lvl in item.iter(_W + "lvl"):
                levels[int(lvl.get(_W + "ilvl") or 0)] = _attr(lvl, "numFmt") or "bullet"
            abstract[item.get(_W + "abstractNumId") or ""] = levels
        for num in root.iter(_W + "num"):
            levels = abstract.get(_attr(num, "abstractNumId") or "", {})
            for level, fmt in levels.items():
                self.formats[(num.get(_W + "numId") or "", level)] = fmt

    def bulleted(self, num_id: str, level: int) -> bool:
        return self.formats.get((num_id, level), "bullet") in ("bullet", "none")


def _paragraph_text(p: ElementTree.Element) -> str:
    """Visible text of a paragraph: runs, tabs and line breaks (deleted text and field codes are
    in other elements, w:delText and w:instrText, so they are left out)."""
    parts = []
    for node in p.iter():
        if node.tag == _W + "t" and node.text:
            parts.append(node.text)
        elif node.tag in (_W + "tab", _W + "br", _W + "cr"):
            parts.append(" ")
    return _clean("".join(parts))


def docx_to_markdown(path: Path) -> str:
    """The body of a .docx as Markdown. Headers, footers, comments and footnotes are left out."""
    with zipfile.ZipFile(path) as archive:
        document = _read_xml(archive, "word/document.xml")
        styles = _Styles(_read_xml(archive, "word/styles.xml"))
        numbering = _Numbering(_read_xml(archive, "word/numbering.xml"))
    if document is None:
        raise ValueError("not a Word document (no word/document.xml)")
    body = document.find(_W + "body")
    lines: list[str] = []
    counters: dict[tuple[str, int], int] = {}

    def paragraph(p: ElementTree.Element) -> None:
        text = _paragraph_text(p)
        if not text:
            return
        ppr = p.find(_W + "pPr")
        style = _attr(ppr, "pStyle") or ""
        outline = _attr(ppr, "outlineLvl")
        level = styles.level.get(style)
        if level is None and outline is not None and outline.isdigit() and int(outline) < 9:
            level = int(outline) + 1
        if level is not None:
            lines.extend(["", "#" * min(level, 6) + " " + _heading(text), ""])
            return
        num = ppr.find(_W + "numPr") if ppr is not None else None
        num_id, ilvl = styles.numbered.get(style, ("", 0))
        if num is not None:
            num_id = _attr(num, "numId") or num_id
            ilvl = int(_attr(num, "ilvl") or ilvl)
        if num_id and num_id != "0":
            indent = "  " * ilvl
            if numbering.bulleted(num_id, ilvl):
                lines.append(f"{indent}- {text}")
            else:
                key = (num_id, ilvl)
                counters[key] = counters.get(key, 0) + 1
                for deeper in [k for k in counters if k[0] == num_id and k[1] > ilvl]:
                    del counters[deeper]  # a new parent item restarts its sub-list
                lines.append(f"{indent}{counters[key]}. {text}")
            return
        lines.extend([text, ""])

    def table(tbl: ElementTree.Element) -> None:
        rows = []
        for tr in tbl.findall(_W + "tr"):
            cells = []
            for tc in tr.findall(_W + "tc"):
                cells.append(_clean(" ".join(_paragraph_text(p) for p in tc.iter(_W + "p"))))
            rows.append(cells)
        lines.extend(_table(rows))

    def walk(parent: ElementTree.Element) -> None:
        for child in parent:
            if child.tag == _W + "p":
                paragraph(child)
            elif child.tag == _W + "tbl":
                table(child)
            elif child.tag in (_W + "sdt", _W + "sdtContent", _W + "customXml"):
                walk(child)  # content controls (e.g. a table of contents) wrap ordinary paragraphs

    if body is not None:
        walk(body)
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------- HTML

_SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer", "head", "button", "select",
         "iframe", "object", "title"}
_BLOCK = {"p", "div", "section", "article", "main", "header", "aside", "blockquote", "figure",
          "figcaption", "dl", "dt", "dd", "address", "form", "fieldset", "details", "summary", "hr",
          "caption"}
_SKIP_ROLES = {"navigation", "search", "banner", "contentinfo"}  # menus, search boxes, site header/footer
_HEADING_LINK = "headerlink"  # Sphinx's "¶" link after each heading
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _HtmlToMarkdown(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.inline: list[str] = []
        self.prefix = ""  # "## " for a heading, "- " or "2. " for a list item
        self.item = False  # the prefix is a list item: no blank line after it
        self.skip_tag = ""  # inside <script>, <nav>, a hidden element, ...: count of open skip_tag
        self.skip = 0
        self.pre = 0
        self.lists: list[list] = []  # [tag, counter] for each open <ul>/<ol>
        self.tables = 0  # depth of open tables; nested tables become text of the outer cell
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None
        self.title: list[str] = []
        self.in_title = False
        self.has_h1 = False
        self.main_tag = ""  # inside <main>, <article> or role="main": the page's own content
        self.main = 0
        self.main_start = 0
        self.main_spans: list[tuple[int, int]] = []  # line ranges of that content

    def flush(self) -> None:
        text = _clean("".join(self.inline))
        self.inline = []
        if not text:
            return  # keep the prefix: <li><p>text</p></li> still gets its bullet
        if self.prefix.startswith("#"):
            text = _heading(text)
        self.lines.append(self.prefix + text)
        if not self.item:
            self.lines.append("")
        self.prefix, self.item = "", False

    def end_cell(self) -> None:
        if self.cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append(_clean("".join(self.cell)))
            self.cell = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag == "title":
            self.in_title = True
        if self.skip:
            self.skip += tag == self.skip_tag
            return
        attr = {name: value or "" for name, value in attrs}
        hidden = "hidden" in attr or attr.get("aria-hidden") == "true" or attr.get("role") in _SKIP_ROLES
        if tag in _SKIP or (hidden and tag not in _VOID) or _HEADING_LINK in attr.get("class", "").split():
            self.skip_tag, self.skip = tag, 1
            return
        if self.main:
            self.main += tag == self.main_tag
        elif tag in ("main", "article") or attr.get("role") == "main":
            self.flush()
            self.main_tag, self.main, self.main_start = tag, 1, len(self.lines)
        if self.tables:
            if tag == "table":
                self.tables += 1
            elif self.tables == 1 and tag == "tr":
                self.end_cell()
                self.rows.append([])
            elif self.tables == 1 and tag in ("td", "th"):
                self.end_cell()
                self.cell = []
            elif self.cell is not None and tag in _BLOCK | _HEADINGS | {"br", "li"}:
                self.cell.append(" ")
            return  # inside a table only the cells' text is kept
        if tag == "table":
            self.flush()
            self.tables, self.rows = 1, []
        elif tag in _HEADINGS:
            self.flush()
            self.lines.append("")
            self.prefix, self.item = "#" * int(tag[1]) + " ", False
            self.has_h1 |= tag == "h1"
        elif tag in ("ul", "ol"):
            self.flush()
            self.lists.append([tag, 0])
        elif tag == "li":
            self.flush()
            indent = "  " * max(len(self.lists) - 1, 0)
            if self.lists and self.lists[-1][0] == "ol":
                self.lists[-1][1] += 1
                self.prefix = f"{indent}{self.lists[-1][1]}. "
            else:
                self.prefix = f"{indent}- "
            self.item = True
        elif tag == "pre":
            self.flush()
            self.pre += 1
        elif tag == "br":
            if self.pre:
                self.inline.append("\n")
            else:
                self.flush()
        elif tag in _BLOCK and not self.pre:
            self.flush()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        if self.skip:
            self.skip -= tag == self.skip_tag
            return
        if self.main and tag == self.main_tag:
            self.main -= 1
            if not self.main:
                self.flush()
                self.main_spans.append((self.main_start, len(self.lines)))
        if self.tables:
            if tag == "table":
                self.tables -= 1
                if not self.tables:
                    self.end_cell()
                    self.lines.extend(_table(self.rows))
                    self.rows = []
            elif self.tables == 1 and tag in ("td", "th"):
                self.end_cell()
            return
        if tag == "pre" and self.pre:
            self.pre -= 1
            if not self.pre:
                code = "".join(self.inline).strip("\n")
                self.inline = []
                if code.strip():
                    self.lines.extend(["```", *code.splitlines(), "```", ""])
        elif tag in ("ul", "ol"):
            self.flush()
            if self.lists:
                self.lists.pop()
            if not self.lists:
                self.lines.append("")
            self.prefix, self.item = "", False
        elif (tag in _HEADINGS or tag == "li" or tag in _BLOCK) and not self.pre:
            self.flush()
            self.prefix, self.item = ("", False) if tag in _HEADINGS else (self.prefix, self.item)

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title.append(data)
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif not self.tables:
            self.inline.append(data)

    def markdown(self) -> str:
        if self.tables:  # unclosed table at the end of the file
            self.end_cell()
            self.lines.extend(_table(self.rows))
        self.flush()
        if self.main:  # unclosed <main>
            self.main_spans.append((self.main_start, len(self.lines)))
        lines = self.lines
        if any(start < end for start, end in self.main_spans):  # the page marks its content: keep only that
            lines = [line for start, end in self.main_spans for line in [*self.lines[start:end], ""]]
            self.has_h1 = any(line.startswith("# ") for line in lines)
        title = _clean("".join(self.title))
        if title and not self.has_h1:
            lines = [f"# {title}", "", *lines]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"


def html_to_markdown(html: str) -> str:
    """The visible text of an HTML page as Markdown. When the page marks its own content (<main>,
    <article>, role="main"), only that is kept; otherwise scripts, styles, menus, search boxes,
    footers and hidden elements are left out. The <title> becomes the top heading when the kept
    text has no <h1>."""
    parser = _HtmlToMarkdown()
    parser.feed(html)
    parser.close()
    return parser.markdown()
