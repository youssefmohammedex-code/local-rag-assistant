"""Shares of a table: "What percentage of the trips were by train?", "What is Oslo's share of the total cost?"

Such a question is two that rag.conditions can answer, one for the part and one for the whole: "How many trips were by train?" and "How many
trips are there?". Both have to be clear by the rules there, and both have to count the same things; then code divides one by the other."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_UP, Decimal

from rag.citations import content_words
from rag.conditions import worked_out
from rag.extremes import FullTable, called, match_words, number_columns
from rag.totals import _YEAR, has_stock

_SHARE = r"(?:percentage|percent|per\s+cent|share|proportion|fraction|%)"
_BE = r"(?:is|was|are|were)"
_SHARE_OF = re.compile(rf"^\W*(?:what|which|how\s+(?:many|much|big|large|high))\s+(?:{_BE}\s+the\s+)?{_SHARE}\s+of\s+(?P<body>.+?)[\s?.!]*$", re.I)
_OWN_SHARE = re.compile(rf"^\W*(?:what|how\s+(?:big|large|high))\s+{_BE}\s+(?P<part>.+?)(?:['’]s?)\s+{_SHARE}\s+(?:of|in)\s+(?P<whole>.+?)[\s?.!]*$", re.I)
_SHARE_IN = re.compile(rf"^\W*(?:what|how\s+(?:big|large|high))\s+{_BE}\s+the\s+{_SHARE}\s+of\s+(?P<part>.+?)\s+(?:in|among|out\s+of)\s+(?P<whole>(?:the|all|our)\s+.+?)[\s?.!]*$", re.I)
# Where the whole ends: "the trips to Lima | were by plane", but not in "the trips that were by plane".
_VERB = re.compile(r"(?<!\bthat)(?<!\bwhich)(?<!\bwho)(?<!\bwhose)\s+(?P<verb>is|are|was|were|has|have|had|does|do|did|(?:took|takes?)\s+place|took|takes?|lasts?|went|go|goes|came|comes?|belongs?|"
                   r"works?|lives?|(?!need\b)\w{3,}ed|costs?(?=\s+(?:more|less|over|under|between|at|above|below|up|exactly|[$€£¥\d])))\s+", re.I)
_SMALL_PLACE = re.compile(r"\s+(?=(?:in|from|to|by|with|at|on|per|for\s+(?:each|every))\s)", re.I)
_LEAD = re.compile(r"^(?:(?:the|all|our|total|overall)\s+|(?:total\s+)?number\s+of\s+)+", re.I)
_ENDS = re.compile(r"\s+(?:have|has|make\s+up|account\s+for|contribute|bring\s+in|represent|get|receive|take)$", re.I)  # "did operas make up"
_LINKS = re.compile(r"^(?:(?:for|from|to|by|in|at|on|with|of|due\s+to|made|spent|the)\s+)+", re.I)
_PLACE_VERB = re.compile(r"(?:(?:took|takes?)\s+place|works?|lives?|goes|comes|belongs?)$", re.I)  # says no more than "in the studio" does
_EACH = re.compile(r"\b(?:each|every|per)\b", re.I)
_NUMBER = r"-?[$€£¥]?-?\d[\d,]*(?:\.\d+)?"
_TOTAL_IS = re.compile(rf"^The total .* is ((?:{_NUMBER}).*?)\.$", re.S)
_COUNT_IS = re.compile(r"^The answer is: (\d+)\.\s+(?:That is )?(.*)$", re.S)
_THINGS = re.compile(r"\bdifferent entries under (.+?) (?:in|for) ")


def may_share(question: str) -> bool:
    return any(p.match(question) for p in (_SHARE_OF, _OWN_SHARE, _SHARE_IN))


def _ways(question: str) -> list[tuple[str, str, str]]:
    """(the whole, the verb, the part) for each way to read a question."""
    if own := _OWN_SHARE.match(question):
        return [(own["whole"], "", re.sub(r"^the\s+", "", own["part"], flags=re.I))]
    if (match := _SHARE_OF.match(question)) is None:
        return []
    body = match["body"]
    if verb := _VERB.search(body):
        rest = body[verb.end():]
        if verb["verb"].lower() in ("do", "does", "did"):
            return [(body[:verb.start()], "", _ENDS.sub("", rest))]
        return [(body[:verb.start()], verb["verb"], rest)]
    if inside := _SHARE_IN.match(question):  # "the share of support in the vacation days"
        return [(inside["whole"], "", inside["part"])]
    places = list(_SMALL_PLACE.finditer(body))  # "the percentage of trips by train"
    return [(body[:places[0].start()], "", body[places[0].end():])] if len(places) == 1 else []


def _is_total(whole: str, table: FullTable) -> bool:
    """Is it a column to add up ("the cost of trips to Oslo"), or are the rows counted ("the trips to Oslo")?"""
    head = content_words(re.split(r"\b(?:of|in|from|to|by|with|at|on|for|that|which|who|since|after|before)\b", whole, maxsplit=1, flags=re.I)[0])
    return bool(head) and any(match_words(head, called(table, i)) == head and not all(_YEAR.fullmatch(r[i].strip()) for r in table.rows) for i in number_columns(table))


def _decimal(text: str) -> Decimal | None:
    found = re.search(_NUMBER, text)
    return Decimal(re.sub(r"[^\d.-]", "", found.group())) if found else None


def _percent(part: Decimal, whole: Decimal) -> str:
    exact = 100 * part / whole
    shown = exact.quantize(Decimal("0.1") if exact >= 1 or not exact else Decimal("0.01"), ROUND_HALF_UP)
    return f"{shown.normalize():f}%{'' if shown == exact else ' (rounded)'}"


def share_shown(table: FullTable, question: str) -> list[tuple[str, str]]:
    """[(what the prompt says, the passage)] for a table that answers the question."""
    if any(re.search(rf"\b{_SHARE}\b|%", name, re.I) for name in table.names):
        return []  # the table may say it itself
    for whole, verb, part in _ways(question):
        whole = _LEAD.sub("", whole).strip()
        if not whole or not part:
            continue
        if _is_total(whole, table):
            if any((n := _decimal(r[i])) is not None and n < 0 for i in number_columns(table) for r in table.rows):
                return []
            each = _EACH.search(part)
            rest = _LINKS.sub("", part)
            asked = f"What is the total {whole} {'' if each and rest.lower().startswith('per ') else 'for '}{rest}?", f"What is the total {whole}?"
        else:
            verb = "" if _PLACE_VERB.match(verb) else verb
            rows = " in the table" if has_stock(table, number_columns(table)) else ""  # not what is in stock
            asked = f"How many {whole}{rows} {verb} {part}?".replace("  ", " "), f"How many {whole}{rows} are there?"
        parts, all_of = (worked_out(table, q) for q in asked)
        if len(parts) == len(all_of) == 1 and (note := _divided(parts[0][0], all_of[0][0])):
            return [(note, note)]
    return []


def _divided(part: str, whole: str) -> str:
    """The share, with both results it comes from; "" when they don't belong together."""
    total = _TOTAL_IS.match(whole)
    if (of := total or _COUNT_IS.match(whole)) is None or not (all_of := _decimal(of[1])) or all_of < 0:
        return ""
    base = whole if total else _counted(of)
    if part == whole:
        return ""  # the words of the part chose no rows: "the trips that have a cost"
    first, *lines = part.split("\n")
    if lines:  # one for each group
        if "the answer is this list" not in first.lower() or (" the total " in first) != bool(total):
            return ""
        groups = [line.rpartition(": ") for line in lines]
        values = [_decimal(value) for _, _, value in groups]
        if None in values or sum(v for v in values if v is not None) != all_of:
            return ""  # something is in no group, or in two
        each = re.search(r" for each (.+?), over ", first)
        said = [f"{name}: {_percent(v, all_of)}, {value} of {of[1]}" for (name, _, value), v in zip(groups, values, strict=True) if v is not None]
        return "\n".join([f"The answer is this list: the percentage for each {each[1] if each else 'entry'}. {base}", *said])
    one = (_TOTAL_IS if total else _COUNT_IS).match(part)
    if one is None or (n := _decimal(one[1])) is None or not 0 <= n <= all_of or not total and _THINGS.findall(f"{part} ") != _THINGS.findall(f"{whole} ") and n:
        return ""
    return f"The answer is: {_percent(n, all_of)}. That is {one[1]} of {of[1]}. {part if total else _counted(one)} {base}"


def _counted(count: re.Match[str]) -> str:
    """"32 is the number of rows where ...", for the two ways in which rag.totals says it."""
    rows = re.match(r"The (table.*) has \d+ rows, and this counts (?:the \d+ )?(rows .*)\.$", count[2], re.S)
    return f"{count[1]} is the number of {rows[2]} of the {rows[1]}." if rows else f"{count[1]} is {count[2]}"
