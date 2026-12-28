"""Other wordings of questions that rag.totals and rag.extremes can answer.

"Show all grades and the number of students in each", "Which grades have 4 or more students?" and "the grade with the fewest students" count the
rows for each entry of a column. "The horsepower of the car with the highest weight" asks for one column and compares another. The patterns match whole
questions, so that no word is passed over, and each part has to name something of the table."""

from __future__ import annotations

import re

from rag.citations import content_words, word_forms
from rag.extremes import EXTREME, FILLER, MIN_ROWS, FullTable, match_words, place, without_summaries
from rag.ranks import _NUMBERS, _number

MAX_GROUPS = 25

_LEAD = r"(?:(?:please\s+)?(?:show|list|find|give|return|display|tell)(?:\s+me)?|what\s+(?:are|is|was|were)|which|what)\s+(?:(?:all|the|of|different|distinct)\s+)*"
_X = r"(?P<x>[^\W\d][\w' -]*?)"
_Y = r"(?P<y>[^\W\d][\w' -]*?)"
_N = rf"(?:\d{{1,4}}|a\s+single|one|{'|'.join(_NUMBERS)})"
_LIMIT = (rf"(?:(?P<ge>at\s+least|no\s+less\s+than)|(?P<gt>more\s+than)|(?P<le>at\s+most|no\s+more\s+than|up\s+to)|(?P<lt>(?:less|fewer)\s+than)|"
          rf"(?P<range>between))\s+(?P<n>{_N})(?:\s+and\s+(?P<m>{_N}))?|(?P<n2>{_N})\s+(?:or\s+(?P<more>more)|or\s+(?P<less>fewer|less))")
_HAVE = r"(?:with|having|(?:that|which|who)\s+(?:have|has|had)|have|has|had|(?:that\s+(?:are|is|were)\s+)?(?:shared|used)\s+(?:by|in))"
_EACH = r"(?:(?:for|in|from|of|with|using|per|(?:that\s+)?(?:corresponds?|corresponding|belongs?|belonging)\s+to)\s+(?:each|every)(?:\s+one)?(?:\s+(?P<again>[^\W\d][\w' -]*?))?)"
_COUNTS = [re.compile(rf"^\W*{p}[\s?.!]*$", re.I) for p in (
    rf"{_LEAD}{_X},?\s+(?:and|along\s+with|with)\s+(?:the\s+)?(?:corresponding\s+)?(?:numbers?|counts?)\s+of\s+{_Y}(?:\s+{_EACH})?",
    rf"{_LEAD}{_X},?\s+and\s+how\s+many\s+{_Y}(?:\s+(?:are|were)(?:\s+there)?)?\s+{_EACH}",
    rf"how\s+many\s+{_Y}\s+(?:(?:are|were)(?:\s+there)?\s+)?(?:for|in|from|of|(?:corresponds?|belongs?)\s+to)\s+(?:each|every)\s+{_X}",
    rf"how\s+many\s+{_Y}\s+(?:do|does|did)\s+(?:each|every)\s+{_X}\s+(?:have|contain|include)",
    rf"for\s+(?:each|every)\s+{_X},\s+how\s+many\s+{_Y}\s+(?:are|were)\s+there",
)]
_LIMITED = re.compile(rf"^\W*{_LEAD}{_X}\s+{_HAVE}\s+(?:{_LIMIT})\s+{_Y}[\s?.!]*$", re.I)
_BEST = re.compile(rf"^\W*{_LEAD}{_X}\s+{_HAVE}\s+(?:the\s+)?(?:(?P<most>most|greatest|largest|highest)|(?P<least>least|fewest|smallest|lowest))"
                   rf"(?P<number>\s+(?:number|amount)\s+of)?\s+{_Y}[\s?.!]*$", re.I)
_OF_THE_ONE = re.compile(rf"^\W*{_LEAD}(?P<columns>[^\W\d][\w' ,-]*?)\s+(?:of|for)\s+(?:the\s+)?(?P<row>[^\W\d][\w' -]*?)\s+(?:with|having|(?:that|which|who)\s+(?:has|had))"
                         rf"\s+(?=(?:the\s+)?(?:{EXTREME.pattern}))", re.I)
_SMALL = re.compile(r"\b(?:of|for|all|the|different|distinct|any|and|each|every|its|their)\b", re.I)
_AMOUNT = re.compile(r"\b(?:stock|quantity|qty|units?|pieces|amount|on hand|available|inventory|count|total)\b|^\W*number\b|\bnumber of\b", re.I)


def may_reword(question: str) -> bool:
    return any(p.match(question) for p in (*_COUNTS, _LIMITED, _BEST, _OF_THE_ONE))


def joined_words(question: str, table: FullTable) -> str:
    """The question with "high schoolers" as "highschoolers" when the table is called "Highschooler"."""
    held = {w for w in content_words(" ".join([table.section, *table.names])) if len(w) > 7}
    words = re.findall(r"[^\W\d]+", question)
    for a, b in zip(words, words[1:], strict=False):
        if len(a) > 2 and len(b) > 2 and match_words(held, a + b) and not match_words(held, f"{a} {b}"):
            question = re.sub(rf"\b{a}\s+{b}\b", a + b, question)
    return question


def one_compared(question: str, table: FullTable) -> str | None:
    """"Which car has the highest weight?" for "What is the horsepower of the car with the highest weight?": the whole row is shown."""
    if (match := _OF_THE_ONE.match(question)) is None or not match_words(content_words(match["row"]), table.section.rpartition(" > ")[2]):
        return None
    asked = {w for w in content_words(_SMALL.sub(" ", match["columns"])) if not word_forms(w) & {"name", "names"}}
    if match_words(asked, " ".join(table.names)) != asked:
        return None
    return f"Which {match['row']} has {question[match.end():]}"


def code_for_name(question: str, note: str) -> bool:
    """Does a result give codes ("BUL") to a question for names ("the breed name")? Another table may have the names."""
    of = re.search(r"entries under ([^\W\d][\w ]*?) (?:code|id)s?\b", note, re.I)
    return bool(of and re.search(rf"\b{re.escape(of[1])}\s+names?\b|\bnames?\s+of\s+(?:the\s+|all\s+)*{re.escape(of[1])}s?\b", question, re.I))


def _column(phrase: str, table: FullTable) -> int | None:
    """The column that a phrase names: "template ids", "ids of the templates", "citizenship of singers"."""
    def plain(text: str) -> set[str]:
        return content_words(re.sub(r"\bids\b", "id", _SMALL.sub(" ", text), flags=re.I))
    said = plain(phrase)
    heading = content_words(table.section.rpartition(" > ")[2])
    fits = []
    for i, name in enumerate(table.names):
        own = plain(name)
        if own and match_words(own, " ".join(said)) == own and match_words(said, f"{name} {' '.join(heading)}") == said:
            fits.append((len(own), i))
    fits.sort(reverse=True)
    if fits and (len(fits) == 1 or fits[0][0] > fits[1][0]):
        return fits[0][1]
    # "hometowns" for "Home town of birth": a part of only one name
    part = [i for i, name in enumerate(table.names) if said and match_words(said, name) == said]
    return part[0] if len(part) == 1 and not fits else None


def _are_rows(phrase: str, table: FullTable) -> bool:
    """Is each row one of the things that are counted? Only the table's own heading says so, with every word of the phrase."""
    said = {w for w in content_words(_SMALL.sub(" ", phrase)) if w not in FILLER}
    heading = content_words(table.section.rpartition(" > ")[2])
    own = {w for w in heading if w not in FILLER}
    return bool(said) and match_words(own, " ".join(said)) == own and match_words(said, " ".join(own)) == said


def _value(word: str) -> int:
    word = word.lower()
    return 1 if word == "one" or word.endswith("single") else int(word) if word.isdigit() else _number(word)


def counts_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)]: the number of rows for each entry of a column, all of them, those within a limit, or the first."""
    question = joined_words(question, table)
    match = next((m for p in (_LIMITED, _BEST, *_COUNTS) if (m := p.match(question))), None)
    whole = without_summaries(table) if match else None
    if match is None or whole is None or len(whole.rows) < MIN_ROWS or not _are_rows(match["y"], whole):
        return []
    table = whole
    column = _column(match["x"], table)
    groups = match.groupdict()
    if column is None or groups.get("again") and _column(groups["again"], table) != column or any(_AMOUNT.search(n) for n in table.names):
        return []
    entries: dict[str, list[str]] = {}
    for row in table.rows:
        if not (cell := re.sub(r"[*_`]", "", row[column]).strip()):
            return []
        entries.setdefault(cell.casefold(), []).append(cell)
    if len(entries) < 2 or len(entries) == len(table.rows):
        return []  # one row each: the list of the entries themselves
    counted = {of[0]: len(of) for of in entries.values()}
    name, over = table.names[column], f"over all {len(table.rows)} rows of the table{place(table)}"
    if match.re is _BEST:
        end = (max if groups["most"] else min)(counted.values())
        top = [g for g, c in counted.items() if c == end]
        if len(top) > 3:
            return []
        note = (f"The answer is: {' and '.join(top)}. Of the {len(counted)} entries under {name}, {'it has' if len(top) == 1 else 'they have'} the "
                f"{'highest' if groups['most'] else 'lowest'} number of rows: {end}, {over}.")
        return [(note, note)]
    if match.re is _LIMITED:
        n = _value(groups["n"] or groups["n2"])
        kind = next(k for k in ("ge", "gt", "le", "lt", "range", "more", "less") if groups[k])
        if (kind == "range") != bool(groups["m"]):
            return []
        highest = _value(groups["m"]) if groups["m"] else 0
        keep, said = {"ge": (lambda c: c >= n, f"at least {n}"), "more": (lambda c: c >= n, f"at least {n}"), "gt": (lambda c: c > n, f"more than {n}"),
                      "le": (lambda c: c <= n, f"at most {n}"), "less": (lambda c: c <= n, f"at most {n}"), "lt": (lambda c: c < n, f"less than {n}"),
                      "range": (lambda c: n <= c <= highest, f"{n} to {highest}")}[kind]
        some = {g: c for g, c in counted.items() if keep(c)}
        if len(some) > MAX_GROUPS:
            return []
        if some:
            note = f"The answer is this list: of the {len(counted)} entries under {name}, {'this one has' if len(some) == 1 else f'these {len(some)} have'} {said} rows, {over}:"
        else:
            note = f"The answer is: none. Not one of the {len(counted)} entries under {name} has {said} rows, {over}."
        counted = some
    elif len(counted) > MAX_GROUPS:
        return []
    else:
        note = f"The answer is this list: the number of rows for each {name}, {over}:"
    note = "\n".join([note, *(f"{g}: {c}" for g, c in counted.items())])
    return [(note, note)]
