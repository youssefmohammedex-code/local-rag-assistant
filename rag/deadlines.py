"""Dates that the passages don't state but that follow from them: "By when do I have to register?", ten days before an evening on 8 September.

Asked for a deadline, the answer model repeated the rule ("10 days before the first evening") or counted wrong. As with amounts (rag.formula), it is
asked first which date and which period are meant ("8 September 2026 - 10 days"), code counts, and the answer is written with the result in view.

Only dates and periods that stand in the passages or the question are used. Working days are not counted: nobody says which days are holidays."""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from itertools import permutations

from rag.citations import all_forms, content_words, word_forms
from rag.dates import day
from rag.prompts import CITATION_RULE, MODES
from rag.store import Hit

MAX_TOKENS = 80
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_FULL = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\.? (?:of )?{_MONTH}\.?,? \d{{4}}|{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}|\d{{4}}-\d\d-\d\d|\d{{1,2}}\.\d{{1,2}}\.\d{{4}})"
_DATE = re.compile(rf"\b{_FULL}\b")
_NO_YEAR = re.compile(rf"\b(?:(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\.? (?:of )?(?P<m1>{_MONTH})|(?P<m2>{_MONTH}) (?P<d2>\d{{1,2}})(?:st|nd|rd|th)?)\b(?!,? \d{{4}})")
_COUNTS = "one two three four five six seven eight nine ten eleven twelve".split()
_PERIOD = re.compile(rf"\b(?P<n>\d{{1,4}}|an?|{'|'.join(_COUNTS)})(?:\s+|-)(?:calendar\s+)?(?P<unit>day|week|fortnight|month|year)(?:s\b|\b)", re.I)
_ONCE = re.compile(r"\b(?:(?:every|each|per|once an?|next)\s+(day|week|month|year)|(week|month|year)ly)\b", re.I)
_NOTE = re.compile(r"\s*\([^()=]*\)")  # "8 September 2026 (first evening)"
_STEP = re.compile(rf"(?P<sign>[-+−–])\s*{_PERIOD.pattern}", re.I)
_ONE_STEP = re.sub(r"\?P<\w+>", "?:", _STEP.pattern)
_COUNTED = re.compile(rf"\b(?P<start>{_FULL})(?:{_NOTE.pattern})?(?P<steps>(?:\s*{_ONE_STEP}(?:{_NOTE.pattern})?)+)\s*=\s*(?:(?:{'|'.join(calendar.day_name)}),?\s+)?(?P<end>{_FULL})\b", re.I)

_ASKED = re.compile(r"\b(?:when|weekday|deadline|(?:by|until|on|from)\s+(?:what|which)\s+(?:date|day)|(?:what|which)\s+(?:date|day)|day\s+of\s+the\s+week|"
                    r"(?:last|latest|first|earliest)\s+(?:day|date)|in\s+time|too\s+late|(?:still|already)\b.*\d)\b", re.I)
_BEFORE_OR_AFTER = r"(?:'|’)?\s+(?:\w+\s+)?(?P<way>before|prior(?:\s+to)?|ahead(?:\s+of)?|in\s+advance(?:\s+of)?|after|later|from|following)\b"
_WAY = re.compile(_BEFORE_OR_AFTER, re.I)
_EVENT = re.compile(rf"{_BEFORE_OR_AFTER}\s+(?P<event>[^.,;:()\n]+)", re.I)
_LAST = re.compile(r"\b(?:still|in\s+time|too\s+late)\b", re.I)
_YES_NO = re.compile(r"(?:can|could|is|are|am|was|were|may|do|does|did|will|would|has|have|should|must)\b", re.I)
_WEEKDAY = re.compile(r"\bweekday|\b(?:what|which)\s+day\b|\bday\s+of\s+the\s+week\b", re.I)
_BETWEEN = re.compile(r"\bhow\s+(?:many\s+(?:days|weeks)|long|much\s+time)\b.*\b(?:between|from|until|till|before|after)\b", re.I)

PROMPT = """Do not answer the question yet. Write how the date that it asks for is worked out, as one line: the date that the passages count from, \
then + or - the period, with what each one is in brackets. For example 3 May 2024 (start) + 6 weeks (duration), or 3 May 2024 (party) - 5 days \
(notice). Take the period of what the question asks about, not another one. If the date to count from has to be worked out first, write both \
periods: 3 May 2024 (order) + 2 weeks (delivery) + 1 year (guarantee). If the passages state the date itself, write only that date.

What is asked: {question}"""
WEEKDAY_PROMPT = """Do not answer the question yet. Write only the date of the day that it asks about, as the passages state it, for example 3 May 2024. \
If they don't state it, write how it is worked out: 3 May 2024 (start) + 6 weeks (duration)."""
BETWEEN_PROMPT = """Do not answer the question yet. Write only the two dates that it asks about, as the passages state them, for example 3 May 2024 to \
9 June 2024."""
# At the very end of the request: before the question, 5 of 22 answers repeated the rule and left out the date.
NOTE = """A program counted this for the question: {counted} If this is what the question asks for, give it as the answer in the first sentence, \
then say which date and period it is counted from."""


def may_count(question: str, hits: list[Hit]) -> bool:
    """Could the question ask for a date to be worked out? Not if code read one from a table already."""
    if not (_ASKED.search(question) or _BETWEEN.search(question)) or any(h.note for h in hits):
        return False
    text = "\n".join(h.text for h in hits)
    dated = known_dates(f"{text}\n{question}") or without_year(f"{text}\n{question}")
    if _BETWEEN.search(question):
        return len(dated) > 1
    return bool(dated) and bool(_WEEKDAY.search(question) or known_periods(f"{text}\n{question}"))


def date_prompt(prompt: str, mode: str, question: str) -> str:
    """The prompt of an answer, asking for the date and the period instead."""
    ask = BETWEEN_PROMPT if _BETWEEN.search(question) else WEEKDAY_PROMPT if _WEEKDAY.search(question) else PROMPT.format(question=question)
    if ask not in (BETWEEN_PROMPT, WEEKDAY_PROMPT) and (given := _given(question)):
        ask += f"\n\nCount from {given[1]}, the date in the question."
    return prompt.removesuffix(f"{MODES[mode].instructions} {CITATION_RULE}") + ask


def _read(text: str) -> date | None:
    found = day(re.sub(r"\bSept\b", "Sep", text))
    return date(*found[:3]) if found and found[2] else None


def known_dates(text: str) -> set[date]:
    return {d for m in _DATE.finditer(text) if (d := _read(m.group()))}


def without_year(text: str) -> set[tuple[int, int]]:
    """The (month, day) of the dates in a text that name no year: "from 1 September"."""
    return {(d.month, d.day) for m in _NO_YEAR.finditer(text) if (d := _read(f"{m['d1'] or m['d2']} {m['m1'] or m['m2']} 2004"))}


def _given(question: str) -> tuple[tuple[int, int], str] | None:
    """The one date that a question gives to count from, as (month, day) and in its words: "I arrive on 10 March. Until when can I cancel?" Not that of
    "Can I still cancel on 10 March?", which is compared with the result."""
    asked = re.split(r"(?<=[.!?])\s+", question.strip())[-1]
    found = [((d.month, d.day), m.group()) for m in _DATE.finditer(question) if (d := _read(m.group()))]
    found += [(when, m.group()) for m in _NO_YEAR.finditer(question) for when in without_year(m.group())]
    return found[0] if len(found) == 1 and not _LAST.search(question) and not _YES_NO.match(asked) else None


def _period(m: re.Match) -> tuple[int, str]:
    n, unit = m["n"].lower(), m["unit"].lower()
    count = int(n) if n.isdigit() else _COUNTS.index(n) + 1 if n in _COUNTS else 1
    return (count * 2, "week") if unit == "fortnight" else (count, unit)


def known_periods(text: str) -> set[tuple[int, str]]:
    """The periods in a text, "10 days" as (10, "day"). "Once a week" is one of a week, and 8 weeks are 56 days."""
    found = {_period(m) for m in _PERIOD.finditer(text)} | {(1, (m[1] or m[2]).lower()) for m in _ONCE.finditer(text)}
    return found | {(n * 7, "day") for n, unit in found if unit == "week"}


def moved(start: date, n: int, unit: str) -> date | None:
    """`start` and n days, weeks, months or years. A month after 31 January is the last of February."""
    try:
        if unit in ("day", "week"):
            return start + timedelta(days=n * (7 if unit == "week" else 1))
        months = start.year * 12 + start.month - 1 + n * (12 if unit == "year" else 1)
        year, month = divmod(months, 12)
        return date(year, month + 1, min(start.day, calendar.monthrange(year, month + 1)[1]))
    except (OverflowError, ValueError):
        return None


def said(when: date) -> str:
    return f"{when.day} {calendar.month_name[when.month]} {when.year}"


def _with_weekday(when: date) -> str:
    return f"{calendar.day_name[when.weekday()]}, {said(when)}"


def _compared(question: str, result: date) -> str:
    """How a date of the question lies to the one worked out: "20 August 2026 is 5 days before that." """
    asked = [d for m in _DATE.finditer(question) if (d := _read(m.group()))]
    for m in _NO_YEAR.finditer(question):  # the year in which it lies closest
        around = [d for y in (-1, 0, 1) if (d := _read(f"{m['d1'] or m['d2']} {m['m1'] or m['m2']} {result.year + y}"))]
        asked += [min(around, key=lambda d: abs(d - result))] if around else []
    if len(asked) != 1:
        return ""
    apart = abs((asked[0] - result).days)
    how = f"{apart} day{'s' if apart > 1 else ''} {'before' if asked[0] < result else 'after'} that" if apart else "that day"
    last = f", so {'too late' if asked[0] > result else 'still in time'} if that is the last day" if _LAST.search(question) else ""
    return f" {said(asked[0])} is {how}{last}."


def _direction(period: re.Match, text: str) -> int:
    """-1 when the passages only say "10 days before ...", 1 when they only say "10 days after ...", else 0. The model mixes up + and -."""
    ways = {-1 if m["way"].lower().startswith(("before", "prior", "ahead", "in")) else 1 for p in _PERIOD.finditer(text) if _period(p) == _period(period)
            for m in [_WAY.match(text, p.end())] if m}
    return ways.pop() if len(ways) == 1 else 0


def _event_day(period: re.Match, texts: list[str]) -> tuple[date, str] | None:
    """The date to count "3 weeks before the exhibition closes" from, and that event: the one day that the same passage gives for it. The model may take
    another date of the document. None when no date goes with these words, or more than one."""
    found: dict[date, str] = {}
    for text in texts:
        events = [e["event"].strip() for p in _PERIOD.finditer(text) if _period(p) == _period(period) and (e := _EVENT.match(text, p.end()))]
        for event in events:
            words = content_words(event)
            for sentence in re.split(r"(?<=[a-z0-9]\.)\s+(?=[A-Z])|\n", text) if words else []:
                clauses = re.split(r"(,\s+|;\s+|\s+(?:and|but)\s+)", sentence)
                for n in range(0, len(clauses), 2):  # "The exhibition opens on ... and closes on ...": what stands before belongs to it
                    forms = all_forms(content_words(_DATE.sub(" ", "".join(clauses[:n + 1]))))
                    if all(word_forms(w) & forms for w in words):
                        if len(when := known_dates(clauses[n])) == 1:
                            found[when.pop()] = event
                        break
    return found.popitem() if len(found) == 1 else None


def _turned(line: str, period: str) -> str:
    """The line with the other sign before a period."""
    return re.sub(rf"([-+−–])(\s*{re.escape(period)})", lambda m: ("-" if m[1] == "+" else "+") + m[2], line, count=1)


def _stepped(start: date, rest: str, line: str, periods: set[tuple[int, str]], text: str) -> tuple[date | None, str]:
    """The day that "+ 10 weeks - 14 days" (`rest`) leads to, and the line with its signs put right. None when a period isn't known."""
    result: date | None = start
    ways, unsure = set(), False
    while rest:
        step = re.match(r"([-+−–])\s*", rest)
        period = step and _PERIOD.match(rest, step.end())
        if not step or not period or _period(period) not in periods or result is None:
            return None, line
        n, unit = _period(period)
        way = _direction(period, text) or (1 if step[1] == "+" else -1)
        ways.add(way)
        unsure = unsure or not _direction(period, text)
        if way != (1 if step[1] == "+" else -1):
            line = _turned(line, period.group())
        result = moved(result, n * way, unit)
        rest = rest[period.end():].strip()
    if len(ways) > 1 and unsure:
        return None, line  # "+ 12 months - 3 months (notice)": forward and back again was wrong whenever the passages didn't say "before" and "after"
    return result, line


def _yearless_note(line: str, plain: str, question: str, text: str) -> str:
    """The note for a date without a year: "1 September - 3 months = 1 June". The model may have added a year. Nothing when a leap year would matter."""
    first = _DATE.search(plain) or _NO_YEAR.search(plain)
    when = without_year(re.sub(r",? \d{4}$", "", first.group())) if first else set()
    given = _given(question)
    if not first or not when & without_year(text) or given and {given[0]} != when or not (rest := plain[first.end():].strip()):
        return ""
    [(month, day_)] = when
    ends = set()
    for year in (2004, 2002):  # with a 29 February in it, and without
        if (month, day_) == (2, 29):
            return ""
        end, shown = _stepped(date(year, month, day_), rest, line[line.find(first.group()) + len(first.group()):], known_periods(text), text)
        if not end:
            return ""
        ends.add((end.month, end.day))
    if len(ends) > 1:
        return ""
    [(end_month, end_day)] = ends
    return NOTE.format(counted=f"{day_} {calendar.month_name[month]}{shown} = {end_day} {calendar.month_name[end_month]}.")


def counted_note(reply: str, question: str, hits: list[Hit]) -> str:
    """What the answer prompt says about the date in the model's reply, or ""."""
    line = next((x for x in reply.strip().splitlines() if x.strip()), "").strip("`*$ ").partition("=")[0].strip(" .")
    text = "\n".join([question, *(h.text for h in hits)])
    dates, periods = known_dates(text), known_periods(text)
    plain = re.sub(r"\([^()]*\)", " ", line)
    found = [(m, d) for m in _DATE.finditer(plain) if (d := _read(m.group()))]
    given = _given(question)
    if given and found and (found[0][1].month, found[0][1].day) != given[0]:
        return ""
    if len(found) < 2 and not (found and found[0][1] in dates):
        return _yearless_note(line, plain, question, text)
    if any(d not in dates for _, d in found):
        return ""
    line = line[line.find(found[0][0].group()):]  # "10 days before 8 September 2026 - 10 days"
    first, start = found[0]
    if len(found) == 2:
        (second, end), between = found[1], plain[first.end():found[1][0].start()]
        if not _BETWEEN.search(question) or not re.fullmatch(r"\s*(?:to|until|and|-|–)\s*", between) or plain[second.end():].strip():
            return ""
        days = abs((end - start).days)
        weeks = f", which is {days // 7} weeks{f' and {days % 7} days' if days % 7 else ''}" if days > 13 else ""
        return NOTE.format(counted=f"from {said(start)} to {said(end)} it is {days} days{weeks}.")
    if len(found) > 2:
        return ""
    rest = plain[first.end():].strip()
    if not rest:
        return NOTE.format(counted=f"{said(start)} is a {calendar.day_name[start.weekday()]}.") if _WEEKDAY.search(question) else ""
    step = _STEP.fullmatch(rest)
    if step and start not in known_dates(question) and (event := _event_day(step, [h.text for h in hits])) and event[0] != start:
        start, line = event[0], f"{said(event[0])} ({event[1]}) {rest}"
    result, line = _stepped(start, rest, line, periods, text)
    return NOTE.format(counted=f"{line} = {_with_weekday(result)}.{'' if given else _compared(question, result)}") if result else ""


def miscounted(line: str) -> list[str]:
    """What is wrong in "14 September 2026 + 10 weeks = 28 November 2026", with the right date."""
    found = []
    for m in _COUNTED.finditer(line):
        end, right = _read(m["end"]), _read(m["start"])
        for step in _STEP.finditer(m["steps"]):
            n, unit = _period(step)
            right = moved(right, n if step["sign"] == "+" else -n, unit) if right else None
        if right and end and right != end:
            found.append(f"{said(_read(m['start']) or right)} {_NOTE.sub('', m['steps']).strip()} = {said(right)}, not {said(end)}")
    return found


def without_dates(line: str) -> str:
    """The line without its dates, and without what is counted from them: no numbers for a calculation."""
    return _DATE.sub("…", _COUNTED.sub("…", line))


def counted(answer: str, source: str, question: str = "") -> set[str]:
    """The words of the dates and weekdays in an answer that no passage (`source`) states, but that are counted right from a date and one or two
    periods which the answer names and the passages or the question hold. Also the days between two such dates."""
    known = known_dates(f"{source}\n{question}")
    named = known_dates(answer)
    periods = known_periods(answer) & known_periods(f"{source}\n{question}")
    ways = [p for size in (1, 2) for p in permutations([(n * sign, unit) for n, unit in periods for sign in (1, -1)], size)] if len(periods) < 6 else []
    reached = set()
    for start in named & known:
        for way in ways:
            end: date | None = start
            for step in way:
                end = moved(end, *step) if end else None
            reached |= {end} if end else set()
    out: set[str] = set()
    apart = {abs((a - b).days) for a in named & known for b in named & known if a != b}
    for m in re.finditer(r"\b(\d+) (?:days|weeks(?: and (\d) days)?)\b", answer):
        if (int(m[1]) if " weeks" not in m.group() else int(m[1]) * 7 + int(m[2] or 0)) in apart:
            out |= {n for n in m.groups() if n}
    for m in _DATE.finditer(answer):
        if _read(m.group()) in reached - known:
            out |= content_words(m.group())
    bare, stated = without_year(answer), without_year(f"{source}\n{question}")  # "1 September" and "3 months ahead": 1 June
    ends = {(end.month, end.day) for month, day_ in bare & stated if (month, day_) != (2, 29) for step in ways if len(step) == 1
            if (end := moved(date(2002, month, day_), *step[0]))}
    for m in _NO_YEAR.finditer(answer):
        if without_year(m.group()) & (ends - stated):
            out |= content_words(m.group())
    right = {calendar.day_name[d.weekday()] for d in named & (known | reached)}
    wrong = {w for w in calendar.day_name if re.search(rf"\b{w}\b", answer)} - right
    return out | (set() if wrong else {w for name in right if re.search(rf"\b{name}\b", answer) for w in content_words(name)})
