"""The parts of the app's page that Streamlit has no widget for: the shelf of documents, the passages next to an answer and the note
below it. Every function returns HTML with the text of documents escaped; the styles are in ui.css."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import NamedTuple

from rag.citations import CitationCheck, _units, proof
from rag.display import CITATION
from rag.loaders import pretty_source
from rag.store import Hit, VectorStore

STYLES = Path(__file__).with_name("ui.css")
ICON = Path(__file__).with_name("icon.svg")
MAX_SPINES = 16  # documents on the shelf before "and 12 more"
MAX_SHOWN = 420  # characters of a passage, unless the marked part is longer
SPINE_COLOURS = 6  # .c0 to .c5 in ui.css

_LINE_START = re.compile(r"^(?:#+|[-*+]|\d+\.)\s+")
_QUOTED = re.compile(r"^(?:>\s*)+")
_EMPHASIS = re.compile(r"\*\*|__|`")
_HEADING = re.compile(r"^.{1,60}(?<![.!?:;,…])$")  # a short line without an end: a heading the passage runs on into
_NUMBERED = re.compile(r"^\d+\. [^.|*`]{1,60}$")  # "6. Examinations" keeps its number
_TABLE_LINE = re.compile(r"^[\s|:-]+$")
# Sections that make a poor example question: "What does the guide say about contents?"
_DULL = re.compile(r"\d|https?:|contents|introduction|overview|summary|about|license|references|appendix|changelog|index|notes?$|purpose|scope",
                   re.IGNORECASE)
_VIA = {"keyword": "found by its words", "both": "found by words and meaning", "entry": "an entry of a list",
        "section": "an item of the list", "table": "worked out from the whole table"}


def cited_ids(text: str) -> list[int]:
    """The passages an answer cites, in the order it does."""
    return list(dict.fromkeys(int(n) for m in CITATION.finditer(text) for n in re.findall(r"\d+", m.group(1))))


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# ---------- the passages next to an answer ----------

def _clean(unit: str) -> str:
    """A line or sentence of a passage without its Markdown."""
    return " ".join(_EMPHASIS.sub("", _LINE_START.sub("", _QUOTED.sub("", unit.strip()))).replace("|", " ").split())


def _title_and_place(hit: Hit) -> tuple[str, str]:
    path = hit.section.split(" > ") if hit.section else []
    title = path[0] if path else pretty_source(hit.source)  # the real title: file names are often cut short
    place = ", ".join(path[1:]) or ("Beginning" if path else "")
    if hit.source.lower().endswith(".pdf") or not path:
        place += f"{', page' if place else 'Page'} {hit.page}"
    if hit.edition:  # two versions of one document look the same otherwise
        place += f" ({pretty_source(hit.source)}" + (f", {hit.edition} version)" if hit.edition in ("newest", "older") else ")")
    return title, place


def _passage(hit: Hit, claims: list[str], room: int = MAX_SHOWN) -> str:
    """The passage's text around what backs `claims`, with that part marked: about `room` characters, or MAX_SHOWN where nothing backs them.
    Long stretches between two marked parts are left out."""
    body = hit.text.split("\n\n", 1)[1] if hit.section and "\n\n" in hit.text else hit.text
    units: list[str] = []
    for unit in _units(body):
        if units and re.fullmatch(r"\d+\.", units[-1]):  # "6. Examinations" is split after its number
            units[-1] += f" {unit}"
        elif not _TABLE_LINE.match(unit):
            units.append(unit)
    backing = {_clean(u) for claim in claims for u in proof(claim, body)}
    marked = {i for i, u in enumerate(units) if _clean(u) in backing}
    room = room if marked else MAX_SHOWN
    first, last = (min(marked), max(marked)) if marked else (0, 0)
    skipped: set[int] = set()
    for a, b in zip(sorted(marked), sorted(marked)[1:], strict=False):
        if sum(len(u) for u in units[a + 1:b]) > room:
            skipped.update(range(a + 1, b))
    size = sum(len(u) for u in units[first:last + 1])
    while size < room and (first > 0 or last < len(units) - 1):  # what stands around it, as far as there is room
        if last < len(units) - 1:
            last += 1
            size += len(units[last])
        if first > 0 and size < room:
            first -= 1
            size += len(units[first])
    while last > first and last not in marked and _HEADING.match(_clean(units[last])):  # a heading without its text
        last -= 1
    lines: list[list[tuple[bool, str]]] = [[]]  # of (marked, text)
    for i in range(first, min(last + 1, len(units))):
        if i in skipped:
            if i - 1 not in skipped:
                lines += [[(False, "…")], []]
            continue
        text = units[i] if _NUMBERED.match(units[i]) else _clean(units[i])
        if i not in marked and len(text) > room:
            text = text[:room].rsplit(" ", 1)[0] + " …"
        if own_line := bool(_LINE_START.match(units[i]) or "|" in units[i] or _HEADING.match(text)):
            lines.append([])
        if lines[-1] and lines[-1][-1][0] == (i in marked):  # sentences marked one after another get one mark
            lines[-1][-1] = (i in marked, f"{lines[-1][-1][1]} {text}")
        else:
            lines[-1].append((i in marked, text))
        if own_line:
            lines.append([])
    shown = [" ".join(f"<mark>{html.escape(t)}</mark>" if m else html.escape(t) for m, t in line) for line in lines if line]
    if first and shown:
        shown[0] = f"… {shown[0]}"
    if last < len(units) - 1:
        shown[-1] += " …"
    return "".join(f'<span class="line">{line}</span>' for line in shown)


def evidence(hits: list[Hit], answer: str, checks: list[CitationCheck], turn: str) -> str:
    """The passages an answer cites, each with the part that backs it marked, and the others it was given folded away."""
    cited = [n for n in cited_ids(answer) if 1 <= n <= len(hits)]
    out = []
    for n in cited:
        title, place = _title_and_place(hits[n - 1])
        claims = [c.claim for c in checks if n in c.cited and c.status == "supported" and not c.loose]
        out.append(f'<article class="proof" id="{turn}-{n}"><header><span class="tab">{n}</span><span><b>{html.escape(title)}</b>'
                   f'<small>{html.escape(place)}</small></span></header><p>{_passage(hits[n - 1], claims)}</p></article>')
    others = [n for n in range(1, len(hits) + 1) if n not in cited]
    if others:
        rows = []
        for n in others:
            title, place = _title_and_place(hits[n - 1])
            rows.append(f'<li><span class="tab">{n}</span><span><b>{html.escape(title)}</b><small>{html.escape(place)}</small>'
                        f'<small>{hits[n - 1].score:.0%} match, {_VIA.get(hits[n - 1].via, "found by its meaning")}</small></span></li>')
        label = f"{plural(len(others), 'other passage' if cited else 'passage')} it read"
        out.append(f'<details class="others"><summary>{label}</summary><ul>{"".join(rows)}</ul></details>')
    return f'<div class="evidence">{"".join(out)}</div>'


def reading(hits: list[Hit]) -> str:
    """What the model is reading, shown while it writes: on a laptop that takes a while."""
    places: dict[str, list[str]] = {}
    for hit in hits:
        title, place = _title_and_place(hit)
        if place not in places.setdefault(title, []):
            places[title].append(place)
    rows = "".join(f"<li><b>{html.escape(title)}</b><small>{html.escape('; '.join(where[:4]))}{' and more' if len(where) > 4 else ''}</small></li>"
                   for title, where in places.items())
    return f'<div class="evidence reading"><p>Reading {plural(len(hits), "passage")}</p><ul>{rows}</ul></div>'


# ---------- below an answer ----------

def verdict(checks: list[CitationCheck]) -> str:
    """The citation check in one sentence."""
    wrong = sum(c.status != "supported" for c in checks)
    if len(checks) == wrong == 1:
        return "Check the cited sentence yourself"
    if wrong:
        return f"Check {wrong} of {plural(len(checks), 'cited sentence')} yourself"
    if loose := sum(c.loose for c in checks):
        if loose == len(checks):
            return f"Compare the cited sentence{'' if loose == 1 else 's'} with the passage{'' if loose == 1 else 's'} yourself"
        return f"{len(checks) - loose} of {len(checks)} cited sentences match their passages, compare the other{'' if loose == 1 else f' {loose}'} yourself"
    if len(checks) == 1:
        return "The cited sentence matches its passage"
    return f"{'Both' if len(checks) == 2 else f'All {len(checks)}'} cited sentences match their passages"


def footnote(took: str, details: list[str], checks: list[CitationCheck]) -> str:
    good = all(c.status == "supported" and not c.loose for c in checks)
    check = f'<span class="{"good" if good else "check"}">{verdict(checks)}</span>' if checks else ""
    items = "".join(f"<li>{html.escape(d)}</li>" for d in details)
    return f'<div class="footnote">{check}<details><summary>{html.escape(took)}</summary><ul>{items}</ul></details></div>'


def rules_note(rules: list[tuple[int, str]]) -> str:
    quotes = "".join(f'<blockquote>{html.escape(rule)} <span class="tab">{i}</span></blockquote>' for i, rule in rules)
    return ('<div class="rules"><b>This rule has a condition or an exception, so check it yourself</b>'
            f"<p>The model often draws the wrong conclusion from one.</p>{quotes}</div>")


# ---------- the start page ----------

def shelf(passages: dict[str, int]) -> str:
    """The library as binders on a shelf, thicker for longer documents."""
    names = sorted(passages, key=lambda s: pretty_source(s).lower())
    spines = []
    for i, source in enumerate(names[:MAX_SPINES]):
        name = pretty_source(source)
        width = min(84, 44 + round(passages[source] ** 0.5 * 3))
        height = 206 + sum(map(ord, name)) % 5 * 9  # binders differ a little; the same one always looks the same
        spines.append(f'<div class="spine c{i % SPINE_COLOURS}" style="width:{width}px;height:{height}px" '
                      f'title="{html.escape(source)}, {plural(passages[source], "passage")}"><span>{html.escape(name)}</span></div>')
    more = f'<p>and {plural(len(names) - MAX_SPINES, "more document")}</p>' if len(names) > MAX_SPINES else ""
    return f'<div class="shelf">{"".join(spines)}{more}</div>'


class Starter(NamedTuple):
    question: str
    topic: str  # the section it asks about
    title: str  # the document's
    source: str


def starters(store: VectorStore, sources: list[str], n: int = 3) -> list[Starter]:
    """Example questions about sections the documents really have, from as many documents as there are."""
    found: list[list[Starter]] = []
    apart = max(1, len(sources) // n)  # neighbours are often alike: "Brio 2" and "Brio 5"
    for source in [s for start in range(apart) for s in sources[start::apart]][:12]:
        names: dict[str, str] = {}
        for _, section in store.outline(source):
            path = section.split(" > ")
            if len(path) == 2 and 3 < len(path[1]) <= 40 and not _DULL.search(path[1]) and len(path[0].split()) <= 7:
                names.setdefault(path[1], path[0])
        if names:
            middle = list(names.items())
            middle = middle[len(middle) // 2:] + middle[:len(middle) // 2]  # the first sections are often about the document itself
            found.append([Starter(f"What does “{title}” say about {_in_a_sentence(name)}?", name, title, source) for name, title in middle])
    picked: dict[str, Starter] = {}  # by section, so that three manuals don't give the same question three times
    for i in range(n):
        for questions in found:
            if i < len(questions):
                picked.setdefault(_in_a_sentence(questions[i].topic), questions[i])
    return list(picked.values())[:n]


def _in_a_sentence(heading: str) -> str:
    first, _, rest = heading.partition(" ")
    return f"{first.lower()} {rest}".strip() if first[1:].islower() and rest == rest.lower() else heading
