"""Which places of an order a question asks for: "the second highest price", "the three cheapest parts", "the top 5 trips by cost".

The question is put into the plain form that rag.extremes and rag.totals read ("the highest price"), with the places beside it.
Anything unclear is given back as it was, and then its "second" or "top 3" keeps those modules from working out something else."""

from __future__ import annotations

import re

EXTREME = re.compile(r"\b(?:(?P<dear>most expensive|priciest|dearest)|(?P<cheap>cheapest|least expensive)|"
                     r"(?P<much>oldest|heaviest|tallest|longest|fastest)|(?P<little>youngest|lightest|slowest)|"
                     r"(?P<max>highest|largest|biggest|greatest|most|maximum|maximal|max|top)|"
                     r"(?P<min>lowest|smallest|least|fewest|minimum|minimal|min))\b", re.I)
MAX_PLACES = 15

_ORDINALS = "second third fourth fifth sixth seventh eighth ninth tenth".split()
_NUMBERS = "two three four five six seven eight nine ten".split()
_NTH = rf"(?P<nth>{'|'.join(_ORDINALS)}|\d{{1,2}}(?:nd|rd|th))"
_N = rf"(?P<n>{'|'.join(_NUMBERS)}|\d{{1,2}})"
_BEFORE = r"^\s*(?:(?:which|what|who|name|list|show|give)\b(?:\s+me)?(?:\s+(?:is|are|was|were))?(?:\s+the)?\s+)?"
_SUPERLATIVE = EXTREME.pattern.replace("|top)", ")").replace("?P<", "?P<s_")

_TOP_BY = re.compile(rf"{_BEFORE}(?P<end>top|bottom)\s+{_N}\s+(?P<things>(?:[^\W\d][\w'-]*\s+){{1,5}}?)by\s+(?P<what>\S.*)$", re.I | re.S)
_NTH_BEST = re.compile(rf"\b{_NTH}[\s-]+(?={_SUPERLATIVE})", re.I)
_N_BEST = re.compile(rf"\b(?P<lead>top|bottom|the|which|what|are|were|name|list|show|give me)\s+{_N}\s+(?={_SUPERLATIVE})", re.I)
_TOP = re.compile(rf"\b(?P<end>top|bottom)[\s-]+{_N}\b(?!\s*%)", re.I)
_N_THINGS = re.compile(rf"(?P<before>{_BEFORE}){_N}\s+(?=(?P<next>(?:[^\W\d][\w'-]*\s+){{1,3}}))", re.I)
_VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|with|cost|costs|of|in)\b", re.I)
# The "top 3" of these are the lowest: the fastest times, the best places.
_LOW_IS_GOOD = re.compile(r"\b(?:times?|durations?|ranks?|rankings?|positions?|places?|seconds|minutes)\b", re.I)


def _number(word: str) -> int:
    word = word.lower()
    if word in _ORDINALS:
        return _ORDINALS.index(word) + 2
    return _NUMBERS.index(word) + 2 if word in _NUMBERS else int(re.sub(r"\D", "", word))


def nth(n: int) -> str:
    """2 as "second"."""
    return _ORDINALS[n - 2] if n <= 10 else f"{n}th"


def ranked(question: str) -> tuple[str, tuple[int, int] | None]:
    """(the question without its places, the first and the last place asked for); (the question, None) when it asks for no places, or
    not clearly."""
    plain, places = _ranked(question)
    if places is None or not 2 <= places[1] <= MAX_PLACES or len(EXTREME.findall(plain)) != 1:
        return question, None
    return plain, places


def _ranked(question: str) -> tuple[str, tuple[int, int] | None]:
    if (found := _NTH_BEST.search(question)) and not _TOP.search(question):
        n = _number(found["nth"])
        return question[:found.start()] + question[found.end():], (n, n)
    if found := _N_BEST.search(question):  # "the three cheapest", "the top 3 cheapest"
        lead = "" if found["lead"].lower() in ("top", "bottom") else f"{found['lead']} "
        return question[:found.start()] + lead + question[found.end():], (1, _number(found["n"]))
    if found := _TOP.search(question):
        if _LOW_IS_GOOD.search(question):
            return question, None
        end = "highest" if found["end"].lower() == "top" else "lowest"
        places = 1, _number(found["n"])
        if whole := _TOP_BY.search(question):  # "the top 3 cities by total cost"
            return f"Which {whole['things']}have the {end} {whole['what']}", places
        return f"{question[:found.start()]}{end}{question[found.end():]}", places
    if found := _N_THINGS.match(question):  # "Which 3 parts have the lowest stock?"
        things = _VERB.split(found["next"])[0].split()
        if any(len(w) > 3 and w.lower().endswith("s") for w in things):
            return found["before"] + question[found.end():], (1, _number(found["n"]))
    return question, None


def places_taken(values: dict, places: tuple[int, int] | None, best) -> list | None:
    """The keys whose numbers take the places (the best one when None), the best first. Equal numbers share a place, and the ones
    equal to the last of "the top 3" are in it too. None when there are not that many."""
    first, last = places or (1, 1)
    order = sorted(values, key=values.__getitem__, reverse=best is max)
    if first == last:
        different = sorted(set(values.values()), reverse=best is max)
        return [k for k in order if values[k] == different[first - 1]] if len(different) >= first else None
    if len(order) < last:
        return None
    end = values[order[last - 1]]
    return order[:last] + [k for k in order[last:] if values[k] == end]
