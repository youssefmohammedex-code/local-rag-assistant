"""Dates that the passages don't state but that follow from them: "By when do I have to register?", ten days before an evening on 8 September.

Asked for a deadline, the answer model repeated the rule ("10 days before the first evening") or counted wrong. As with amounts (rag.formula), it is
asked first which date and which period are meant ("8 September 2026 - 10 days"), code counts, and the answer is written with the result in view.

Only dates and periods that stand in the passages or the question are used. Working days are not counted: nobody says which days are holidays."""

from __future__ import annotations

import calendar
import re
from collections.abc import Callable
from datetime import date, timedelta
from itertools import permutations, product

from rag.citations import all_forms, content_words, word_forms
from rag.dates import day
from rag.prompts import CITATION_RULE, MODES
from rag.store import Hit

MAX_TOKENS = 80
CASE_TOKENS = 40
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_FULL = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\.? (?:of )?{_MONTH}\.?,? \d{{4}}|{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}|\d{{4}}-\d\d-\d\d|\d{{1,2}}\.\d{{1,2}}\.\d{{4}})"
_DATE = re.compile(rf"\b{_FULL}\b")
_NO_YEAR = re.compile(rf"\b(?:(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\.? (?:of )?(?P<m1>{_MONTH})|(?P<m2>{_MONTH}) (?P<d2>\d{{1,2}})(?:st|nd|rd|th)?)\b(?!,? \d{{4}})")
_COUNTS = "one two three four five six seven eight nine ten eleven twelve".split()
_PERIOD = re.compile(rf"\b(?P<n>\d{{1,4}}|an?|{'|'.join(_COUNTS)})(?:\s+|-)(?:calendar\s+)?(?P<unit>day|week|fortnight|month|year)(?:s\b|\b)", re.I)
_ONCE = re.compile(r"\b(?:(?:every|each|per|once an?|next)\s+(day|week|month|year)|(week|month|year)ly)\b", re.I)
_NOTE = re.compile(r"\s*\([^()=]*\)")  # "8 September 2026 (first evening)"
_STEP = re.compile(rf"(?P<sign>[-+−–])\s*{_PERIOD.pattern}", re.I)
_ALTERNATIVE = re.compile(rf",?\s+or\s+(?:{_FULL}\s*(?:{_NOTE.pattern})?\s*)?{re.sub(r'[?]P<[a-z]+>', '?:', _STEP.pattern)}.*", re.I)  # "+ 2 months (no damage) or + 6 months (damage)"
_ONE_STEP = re.sub(r"\?P<\w+>", "?:", _STEP.pattern)
_COUNTED = re.compile(rf"\b(?P<start>{_FULL})(?:{_NOTE.pattern})?(?P<steps>(?:\s*{_ONE_STEP}(?:{_NOTE.pattern})?)+)\s*=\s*(?:(?:{'|'.join(calendar.day_name)}),?\s+)?(?P<end>{_FULL})\b", re.I)

_ASKED = re.compile(r"\b(?:when|weekday|deadline|(?:by|until|on|from)\s+(?:what|which)\s+(?:date|day)|(?:what|which)\s+(?:date|day)|day\s+of\s+the\s+week|"
                    r"(?:last|latest|first|earliest)\s+(?:day|date)|in\s+time|too\s+late|(?:still|already)\b.*\d)\b", re.I)
_BEFORE_OR_AFTER = r"(?:'|’)?\s+(?:\w+\s+)?(?P<way>before|prior(?:\s+to)?|ahead(?:\s+of)?|in\s+advance(?:\s+of)?|after|later|from|following)\b"
_WAY = re.compile(_BEFORE_OR_AFTER, re.I)
_TIMED = re.compile(_PERIOD.pattern + re.sub(r"\?P<\w+>", "?:", _BEFORE_OR_AFTER), re.I)
_EVENT = re.compile(rf"{_BEFORE_OR_AFTER}\s+(?P<event>[^.,;:()\n]+)", re.I)
_SENTENCE = re.compile(r"(?<=[a-z0-9]\.)\s+(?=[A-Z])|\n")
_LIMIT = re.compile(r"\b(?:more|less|fewer|longer|shorter|older|younger|over|under|above|below|exceed\w*|first|after|an?|per|every|each)(?:\s+than)?\s+$", re.I)  # "more than two weeks" is a case
_CASE = re.compile(r"\b(?:if|unless|otherwise|others?|those|who|whose|(?:after|before) that|then|longer|shorter|larger|smaller|bigger|older|newer|later|earlier|"
                   r"(?:more|less|fewer) than|during|in the first|in case|in all other|without|instead|only)\b", re.I)
_JOINT = re.compile(r";\s+|,\s+(?:(?:or|but|and)\s+)?|\s+(?:or|but|and)\s+", re.I)
_LONGER = re.compile(r"\b(?:more|longer|over|above|after|at least)(?:\s+than)?\s+$", re.I)
_SHORTER = re.compile(r"\b(?:less|fewer|shorter|under|below|up to|within the first|in the first|during the first)(?:\s+than)?\s+$", re.I)
_FIRST = re.compile(r"\b(?:in|during|within)\s+the\s+first\s+(day|week|month|year)\b", re.I)
_NOTICE_ON = re.compile(rf"\bnotice\s+(?:(?:[^.?!]{{0,40}}\s)?given\s+)?on\s+(?:the\s+)?(?:{_FULL}|{re.sub(r'[?]P<[a-z0-9]+>', '?:', _NO_YEAR.pattern)})", re.I)
_LAST = re.compile(r"\b(?:still|in\s+time|too\s+late)\b", re.I)
_YES_NO = re.compile(r"(?:can|could|is|are|am|was|were|may|do|does|did|will|would|has|have|should|must)\b", re.I)
_WEEKDAY = re.compile(r"\bweekday|\b(?:what|which)\s+day\b|\bday\s+of\s+the\s+week\b", re.I)
_BETWEEN = re.compile(r"\bhow\s+(?:many\s+(?:days|weeks)|long|much\s+time)\b.*\b(?:between|from|until|till|before|after)\b", re.I)

# What a sentence says about the counting itself: "This is calculated by subtracting 2 days from the pick-up date of 14 August."
_COUNTING = frozenset("""date dates day days period deadline calculated calculation counted counting adding added subtracting subtracted plus minus
result resulting results means mean therefore thus since case specified latest start""".split())
_HOW = re.compile(r"\b(?:calculat|count|add|subtract)(?:ed|ing)\b", re.I)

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

# "Longer holidays 3 months ahead, shorter ones 2 weeks ahead": the model often counted with the wrong one. It is asked which case the question is about.
# With these examples as turns, 21 of 24 were right; asked for a number alone 16, and with the examples in one message 11.
CASE_SYSTEM = ("Each rule is for another case. Say what the question tells about the case, then => and the number of the rule for that case, "
               "or => 0 if the question does not tell the case.")
_BOOKS = "1. Books of less than 200 pages can be kept 10 days.\n2. longer ones 30 days.\nQuestion: "
_BILLS = "1. The bill is due 10 days after the repair.\n2. For company cars, it is due 40 days after the repair.\nQuestion: "
CASE_EXAMPLES = (
    (_BOOKS + "I borrow a book of 350 pages on 2 May. When is it due?", "350 pages is more than 200, a longer one => 2"),
    ("1. Residents can book from 5 days before the visit.\n2. visitors from 1 day before it.\nQuestion: From when can I book the pool for 9 June?",
     "resident or visitor: not said => 0"),
    (_BILLS + "My company car was repaired on 3 April. When is the bill due?", "a company car => 2"),
    (_BILLS + "When is the bill due after a repair on 3 April?", "company car or not: not said => 0"),
    (_BOOKS + "How long can I keep a book that I borrow on 2 May?", "number of pages: not said => 0"),
    ("1. Whoever returns the ticket up to 8 days before the concert gets the price back.\n2. Whoever returns it up to 2 days before the concert gets a "
     "voucher.\nQuestion: Until when can I return the ticket for a voucher?", "a voucher => 2"),
)
# The model knows that the choir's "departure" is the day it "leaves", but asked for the calculation it sometimes names no day, or another event's. Asked
# for the day alone, it is right for 28 of 32 rules. The period is hidden from it: with "5 days before the handover" in view, it calculated, and 4 were right.
DAY_SYSTEM = ("A rule names an event. Say which event it is, maybe in other words in the list, then => and the date in the list on which it happens, or => none "
              "if it is not in the list. Do not calculate.")
DAY_EXAMPLES = (
    ("Rule: The keys are returned some time after moving out.\n- The flat is viewed on 4 May 2024.\n- The tenants leave the flat on 30 June 2024.",
     "moving out, the tenants leave the flat => 30 June 2024"),
    ("Rule: The bill is payable within some time after it is issued.\n- The chairs were ordered on 2 February 2024.", "the bill is issued => none"),
    ("Rule: The rooms are cleaned some time after checkout.\n- The guests arrive on 8 July 2024 and go home on 12 July 2024.",
     "checkout, the guests go home => 12 July 2024"),
    ("Rule: Breakfast has to be ordered some time before the meeting.\n- The hall is painted on 5 March 2024.\n- The doors are repaired on 9 March 2024.",
     "the meeting => none"),
)
LEFT_OUT = "*(Counted from the passages: "
RULES_NOTE = """A program counted this for the question. The passages have a rule for each case, and the question does not say clearly which case it is:
{rules}
Give the date of every rule and say for which case it is."""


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


def _way(period: re.Match, text: str) -> int:
    """-1 for a period with "before" behind it, 1 with "after", else 0."""
    m = _WAY.match(text, period.end())
    return 0 if not m else -1 if m["way"].lower().startswith(("before", "prior", "ahead", "in")) else 1


def _direction(period: re.Match, text: str) -> int:
    """-1 when the passages only say "10 days before ...", 1 when they only say "10 days after ...", else 0. The model mixes up + and -."""
    ways = {way for p in _PERIOD.finditer(text) if _period(p) == _period(period) and (way := _way(p, text))}
    return ways.pop() if len(ways) == 1 else 0


def _says(n: int, unit: str, text: str) -> int:
    """The same for a period as (10, "day")."""
    m = _PERIOD.search(f"{n} {unit}s")
    return _direction(m, text) if m else 0


def _event_day(period: re.Match, texts: list[str]) -> tuple[date, str] | None:
    """The date to count "3 weeks before the exhibition closes" from, and that event: the one day that the same passage gives for it. The model may take
    another date of the document. None when no date goes with these words, or more than one."""
    found: dict[date, str] = {}
    for text in texts:
        events = [e["event"].strip() for p in _PERIOD.finditer(text) if _period(p) == _period(period) and (e := _EVENT.match(text, p.end()))]
        for event in events:
            words = content_words(event)
            for sentence in _SENTENCE.split(text) if words else []:
                clauses = re.split(r"(,\s+|;\s+|\s+(?:and|but)\s+)", sentence)
                for n in range(0, len(clauses), 2):  # "The exhibition opens on ... and closes on ...": what stands before belongs to it
                    forms = all_forms(content_words(_DATE.sub(" ", "".join(clauses[:n + 1]))))
                    if all(word_forms(w) & forms for w in words):
                        if len(when := known_dates(clauses[n])) == 1:
                            found[when.pop()] = event
                        break
    return found.popitem() if len(found) == 1 else None


def _rules(period: tuple[int, str], text: str, about: set[str]) -> list[tuple[str, tuple[int, str]]]:
    """The rule that gives this period and the ones for other cases beside it, each in its words: "Members can register until 10 days before the
    tournament" and "guests until 4 weeks before it". Empty when there is no other. Where a period stands in more than one place, the one that shares
    most words with `about` counts."""
    best: tuple[int, list[tuple[str, tuple[int, str]]]] = (-1, [])
    for block in re.split(r"\n\s*\n", text):
        groups: list[list[tuple[str, tuple[int, str]]]] = []
        last, ways = -2, 0
        before: re.Match | None = None
        for n, sentence in enumerate(x for x in _SENTENCE.split(block) if x.strip()):
            found = [m for m in _PERIOD.finditer(sentence) if _WAY.match(sentence, m.end())
                     or not _LIMIT.search(sentence[:m.start()]) and m["n"].lower() not in ("a", "an")]  # "3 months a year"
            start = 0
            for i, m in enumerate(found):
                joint = _JOINT.search(sentence, m.end(), found[i + 1].start()) if i + 1 < len(found) else None
                words = sentence[start:joint.start() if joint else len(sentence)].strip(" .-*")
                start = joint.end() if joint else start
                rule = (words, _period(m))
                way = _way(m, sentence)
                case = bool(_CASE.search(_PERIOD.sub(" ", _TIMED.sub(" ", words))))  # not the "later" of "three weeks later"
                if i:  # "is sent 10 days after the return and is payable within 14 days" are two steps, not two cases
                    joined = before is not None and ("and" not in before[0].lower() or case) and (not way or way == ways or not ways) \
                        and (case or bool(way or ways)) and not re.match(r"(?:which|that|where|when)\b", words, re.I)
                else:
                    joined = last == n - 1 and case and way == ways
                if joined:
                    groups[-1].append(rule)
                else:
                    groups.append([rule])
                before, last, ways = joint, n, way
        for group in groups:
            shared = len(all_forms(content_words(" ".join(words for words, _ in group))) & about)
            if any(p == period for _, p in group) and shared > best[0]:
                best = shared, group
    different = list({p: (words, p) for words, p in reversed(best[1])}.values())[::-1]
    return different if 1 < len(different) < 6 else []


def _turned(line: str, period: str) -> str:
    """The line with the other sign before a period."""
    return re.sub(rf"([-+−–])(\s*{re.escape(period)})", lambda m: ("-" if m[1] == "+" else "+") + m[2], line, count=1)


def _stepped(start: date, rest: str, line: str, periods: set[tuple[int, str]], text: str, notice: bool = False) -> tuple[date | None, str]:
    """The day that "+ 10 weeks - 14 days" (`rest`) leads to, and the line with its signs put right. None when a period isn't known. What follows a
    `notice` given on a date comes after it."""
    result: date | None = start
    ways, unsure = set(), False
    while rest:
        step = re.match(r"([-+−–])\s*", rest)
        period = step and _PERIOD.match(rest, step.end())
        if not step or not period or _period(period) not in periods or result is None:
            return None, line
        n, unit = _period(period)
        way = 1 if notice else _direction(period, text) or (1 if step[1] == "+" else -1)
        ways.add(way)
        unsure = unsure or not _direction(period, text)
        if way != (1 if step[1] == "+" else -1):
            line = _turned(line, period.group())
        result = moved(result, n * way, unit)
        rest = rest[period.end():].strip()
    if len(ways) > 1 and unsure:
        return None, line  # "+ 12 months - 3 months (notice)": forward and back again was wrong whenever the passages didn't say "before" and "after"
    return result, line


def _days(period: tuple[int, str]) -> float:
    return period[0] * {"day": 1, "week": 7, "month": 30.4, "year": 365.2}[period[1]]


def _by_length(rules: list[tuple[str, tuple[int, str]]], question: str) -> int:
    """The number of the rule that a length in the question decides: "three weeks off" and "holidays of more than two weeks". 0 when none does. The model
    took a month for less than two weeks."""
    lengths = {_period(m) for m in _PERIOD.finditer(question) if not _WAY.match(question, m.end())}
    if len(lengths) != 1:
        return 0
    asked = _days(lengths.pop())
    fits: list[int] = []
    fails: list[int] = []
    for n, (words, _) in enumerate(rules, 1):
        limits = [(_days(_period(m)), bool(_LONGER.search(words[:m.start()]))) for m in _PERIOD.finditer(words)
                  if not _WAY.match(words, m.end()) and (_LONGER.search(words[:m.start()]) or _SHORTER.search(words[:m.start()]))]
        limits += [(_days((1, m[1].lower())), False) for m in _FIRST.finditer(words)]
        if len(limits) == 1 and limits[0][0] != asked:
            (fits if (asked > limits[0][0]) == limits[0][1] else fails).append(n)
    others = [n for n in range(1, len(rules) + 1) if n not in fails]
    return fits[0] if len(fits) == 1 else others[0] if fails and not fits and len(others) == 1 else 0


def _rule_of(period: re.Match, way: int, question: str, texts: list[str]) -> tuple[str, str] | None:
    """(the sentence, the event) of the rule "The deposit is due 5 days before the handover" that gives a period; of several, the one that shares most
    words with the question. None when it names no event, or has a date of its own."""
    about = all_forms(content_words(question))
    found = [(len(all_forms(content_words(sentence)) & about), " ".join(sentence.split()).strip("-* "), e["event"].strip())
             for text in texts for sentence in _SENTENCE.split(text) for p in _PERIOD.finditer(sentence)
             if _period(p) == _period(period) and (e := _EVENT.match(sentence, p.end())) and (not way or _way(p, sentence) in (0, way))]
    best = max(found, key=lambda rule: rule[0], default=None)
    return best[1:] if best and not _DATE.search(best[1]) else None


def _names(sentence: str, event: str) -> bool:
    """Does a sentence name an event in the same or a related word? "Handed over" for "the handover", "arrives" for "the arrival"."""
    own, words = all_forms(content_words(sentence)), content_words(event)
    return any(word_forms(w) & own or any(len(f) > 3 and w.startswith(f) for f in own) for w in words)


def _event_asked(rule: str, texts: list[str], ask: Callable[[list[dict]], str]) -> date | None:
    """The day of the passages on which the event of a rule happens, as the model reads it."""
    stated = list(dict.fromkeys(" ".join(s.split()).strip("-* ") for text in texts for s in _SENTENCE.split(text) if _DATE.search(s)))
    if not stated:
        return None
    turns = [{"role": role, "content": text} for example in DAY_EXAMPLES for role, text in zip(("user", "assistant"), example, strict=True)]
    asked = f"Rule: {_PERIOD.sub('some time', rule)}\n" + "\n".join(f"- {s}" for s in stated[:12])
    reply = ask([{"role": "system", "content": DAY_SYSTEM}, *turns, {"role": "user", "content": asked}]).strip().partition("\n")[0]
    days = known_dates(reply.rpartition("=>")[2])
    return days.pop() if len(days) == 1 and days <= known_dates("\n".join(stated)) else None


def _started(line: str, question: str, texts: list[str], ask: Callable[[list[dict]], str]) -> str:
    """The model's line, counted from the day of the event that the rule names. Asked only when the line has no known date or a doubtful one: another day's
    sentence names the event, or what the model calls its date, "9 June 2027 (departure)", doesn't stand in the sentence of that date. Asked about every
    date, it overruled right ones: the move is on "26 April 2027 (van comes)"."""
    plain = re.sub(r"\([^()]*\)", " ", line)
    steps = list(_STEP.finditer(plain))
    period = steps[0] if steps else next((p for p in _PERIOD.finditer(plain) if _way(p, plain)), None)
    dates = known_dates(plain) & known_dates("\n".join(texts))  # "29 June 2027" may be made up
    if len(steps) > 1 or len(known_dates(plain)) > 1 or not period or not (rule := _rule_of(period, 0 if steps else _way(period, plain), question, texts)):
        return line
    stated = [(known_dates(s), s) for text in texts for s in _SENTENCE.split(text) if _DATE.search(s)]
    near = {d for days, s in stated for d in days if _names(s, rule[1])}
    label = re.search(r"\(([^()]*)\)", line)
    if dates and (dates & near or not near and (not label or any(dates & days and _names(s, label[1]) for days, s in stated))):
        return line
    start = _event_asked(rule[0], texts, ask)
    if not start or start in dates or near and start not in near:
        return line
    sign = steps[0]["sign"] if steps else "-" if _way(period, plain) < 0 else "+"
    return f"{said(start)} ({rule[1]}) {sign} {period['n']} {period['unit']}{'' if period['n'].lower() in ('1', 'one', 'a', 'an') else 's'}"


def case_messages(rules: list[str], question: str) -> list[dict]:
    """The request that asks which rule's case the question is about."""
    turns = [{"role": role, "content": text} for example in CASE_EXAMPLES for role, text in zip(("user", "assistant"), example, strict=True)]
    listed = "\n".join(f"{n}. {words}." for n, words in enumerate(rules, 1))
    return [{"role": "system", "content": CASE_SYSTEM}, *turns, {"role": "user", "content": f"{listed}\nQuestion: {question}"}]


def _case(rules: list[tuple[str, tuple[int, str]]], question: str, ask: Callable[[list[dict]], str] | None) -> int:
    """The number of the rule for the case in the question, 0 when the question doesn't say which it is. The model's reason has to share a word with the
    question: "after probation period" was made up. That gives up a right choice now and then ("it is furniture", for a wardrobe), and all dates are shown."""
    if (n := _by_length(rules, question)) or not ask:
        return n
    found = re.match(r"(.*?)=>\s*(\d)\b", ask(case_messages([words for words, _ in rules], question)).strip())
    told = found and all_forms(content_words(found[1])) & all_forms(content_words(question))
    return int(found[2]) if found and told and int(found[2]) <= len(rules) else 0


def _rules_note(start: tuple[int, int], year: int | None, rest: str, question: str, text: str, ask: Callable[[list[dict]], str] | None) -> str:
    """The note with the date by each rule, when the passages have one for each case, or "". `rest` is the step that the model named: "- 2 weeks"."""
    step = _STEP.fullmatch(rest)
    if not step:
        return ""
    rules = _rules(_period(step), text, all_forms(content_words(question)))
    said_by = {way for words, (n, unit) in rules if (m := _PERIOD.search(f"{n} {unit}s")) and (way := _direction(m, words))}
    way = said_by.pop() if len(said_by) == 1 else 1 if step["sign"] == "+" or _NOTICE_ON.search(question) else -1  # not "3 months ahead" of another rule
    lines, results = [], []
    for words, (n, unit) in rules:
        m = _PERIOD.search(f"{n} {unit}s")
        sign = m and _direction(m, words) or way
        ends = [moved(date(y, *start), n * sign, unit) for y in ([year] if year else [2004, 2002])]
        if None in ends or len({(e.month, e.day) for e in ends if e}) > 1 or not (end := ends[0]):
            return ""
        first = f"{start[1]} {calendar.month_name[start[0]]}"
        shown = f"{first} {year}" if year else first
        result = _with_weekday(end) if year else f"{end.day} {calendar.month_name[end.month]}"
        compared = _compared(question, end) if year and not _given(question) else ""
        results.append(f"{shown} {'+' if sign > 0 else '-'} {n} {unit}{'s' if n > 1 else ''} = {result}.{compared}")
        lines.append(f'- "{words}": {results[-1]}')
    if not lines:
        return ""
    if n := _case(rules, question, ask):
        return NOTE.format(counted=results[n - 1])  # with the words of the rule, an answer repeated them and left out the date
    return RULES_NOTE.format(rules="\n".join(lines))


def _yearless_note(line: str, plain: str, question: str, text: str, ask: Callable[[list[dict]], str] | None) -> str:
    """The note for a date without a year: "1 September - 3 months = 1 June". The model may have added a year. Nothing when a leap year would matter."""
    first = _DATE.search(plain) or _NO_YEAR.search(plain)
    when = without_year(re.sub(r",? \d{4}$", "", first.group())) if first else set()
    given = _given(question)
    if not first or not when & without_year(text) or given and {given[0]} != when or not (rest := plain[first.end():].strip(" ,")):
        return ""
    [(month, day_)] = when
    ends = set()
    for year in (2004, 2002):  # with a 29 February in it, and without
        if (month, day_) == (2, 29):
            return ""
        end, shown = _stepped(date(year, month, day_), rest, line[line.find(first.group()) + len(first.group()):], known_periods(text), text, bool(_NOTICE_ON.search(question)))
        if not end:
            return ""
        ends.add((end.month, end.day))
    if len(ends) > 1:
        return ""
    if rules := _rules_note((month, day_), None, rest, question, text, ask):
        return rules
    [(end_month, end_day)] = ends
    return NOTE.format(counted=f"{day_} {calendar.month_name[month]}{shown} = {end_day} {calendar.month_name[end_month]}.")


def _meant(m: re.Match, dates: set[date], periods: set[tuple[int, str]]) -> str:
    """The date that the model read as another month: "3 March 2027 (departure)", when the choir leaves on 3 June 2027. Only when one date of the passages
    has that day and year, and no period of months leads to the one written: that may be counted already."""
    wrote = _read(m.group())
    if not wrote or wrote in dates:
        return m.group()
    same = [d for d in dates if (d.day, d.year) == (wrote.day, wrote.year)]
    counted_from = [d for d in dates for n, unit in periods if unit in ("month", "year") and wrote in (moved(d, n, unit), moved(d, -n, unit))]
    return said(same[0]) if len(same) == 1 and not counted_from else m.group()


def counted_note(reply: str, question: str, hits: list[Hit], ask: Callable[[list[dict]], str] | None = None) -> str:
    """What the answer prompt says about the date in the model's reply, or "". `ask` sends messages to the model, for the case that the question is about."""
    line = next((x for x in reply.strip().splitlines() if x.strip()), "").strip("`*$ ").partition("=")[0].strip(" .")
    text = "\n\n".join([question, *(h.text for h in hits)])
    dates, periods = known_dates(text), known_periods(text)
    line = _ALTERNATIVE.sub("", line)  # both rules are looked up below
    if ask and not _given(question) and not _BETWEEN.search(question) and not _WEEKDAY.search(question):
        line = _started(line, question, [h.text for h in hits], ask)
    line = _DATE.sub(lambda m: _meant(m, dates, periods), line)  # only now: "2 April 2027 (arrival)" was no misread 2 February, the day of birth
    plain = re.sub(r"\([^()]*\)", " ", line)
    found = [(m, d) for m in _DATE.finditer(plain) if (d := _read(m.group()))]
    given = _given(question)
    if given and found and (found[0][1].month, found[0][1].day) != given[0]:
        return ""
    if len(found) < 2 and not (found and found[0][1] in dates):
        return _yearless_note(line, plain, question, text, ask)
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
    rest = plain[first.end():].strip(" ,")  # "Count from 8 September 2026, - 10 days"
    if not rest:
        return NOTE.format(counted=f"{said(start)} is a {calendar.day_name[start.weekday()]}.") if _WEEKDAY.search(question) else ""
    step = _STEP.fullmatch(rest)
    if step and start not in known_dates(question) and (event := _event_day(step, [h.text for h in hits])) and event[0] != start:
        start, line = event[0], f"{said(event[0])} ({event[1]}) {rest}"
    if rules := _rules_note((start.month, start.day), start.year, rest, question, "\n\n".join(h.text for h in hits), ask):
        return rules
    result, line = _stepped(start, rest, line, periods, text, bool(_NOTICE_ON.search(question)))
    return NOTE.format(counted=f"{line} = {_with_weekday(result)}.{'' if given else _compared(question, result)}") if result else ""


def left_out(answer: str, note: str) -> str:
    """What to add to an answer that doesn't give the one date counted for it: "takes place 3 days before departure, which is 3 June 2027"."""
    found = re.match(r"A program counted this for the question: (.* = (?:\w+, )?(\d+ \w+(?: \d{4})?)\..*) If this is what", note)
    if not found:
        return ""
    end = without_year(re.sub(r" \d{4}$", "", found[2]))
    given = without_year(answer) | {(d.month, d.day) for d in known_dates(answer)}
    return "" if end <= given else f"\n\n{LEFT_OUT}{found[1]})*"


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


def _ways(answer: str, source: str, question: str) -> list[tuple[tuple[int, str], ...]]:
    """One or two of the periods that the answer names and the passages or the question hold, forward and back."""
    periods = known_periods(answer) & known_periods(f"{source}\n{question}")
    return [p for size in (1, 2) for p in permutations([(n * sign, unit) for n, unit in periods for sign in (1, -1)], size)] if len(periods) < 6 else []


def _reached(answer: str, source: str, question: str) -> set[date]:
    """The days that these periods lead to from a known date in the answer."""
    reached = set()
    for start in known_dates(answer) & known_dates(f"{source}\n{question}"):
        for way in _ways(answer, source, question):
            end: date | None = start
            for step in way:
                end = moved(end, *step) if end else None
            reached |= {end} if end else set()
    return reached


def counted(answer: str, source: str, question: str = "") -> set[str]:
    """The words of the dates and weekdays in an answer that no passage (`source`) states, but that are counted right from a date and one or two
    periods which the answer names and the passages or the question hold. Also the days between two such dates."""
    known = known_dates(f"{source}\n{question}")
    named, reached, ways = known_dates(answer), _reached(answer, source, question), _ways(answer, source, question)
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


def _leads_to(sentence: str, named: set[date], bare: set[tuple[int, int]]) -> bool:
    """Does "subtracting 2 days from the pick-up date of 14 August" come to one of the dates in the answer?"""
    ways = [(n * sign, unit) for m in _PERIOD.finditer(sentence) for n, unit in [_period(m)] for sign in (1, -1)]
    starts = known_dates(sentence)
    ends = {moved(start, *way) for start in starts for way in ways} | {moved(date(2002, *when), *way) for when in without_year(sentence) - {(2, 29)} for way in ways}
    return any(end in named - starts if starts else (end.month, end.day) in bare for end in ends if end)


def counted_words(answer: str, source: str, question: str = "") -> Callable[[str], set[str]]:
    """For a sentence of the answer: its words that no single passage has to hold, because its dates are counted right. "You can cancel until 25 August
    2026, 14 days before the first evening on 8 September 2026": the rule and the first evening may stand in different places, and the 25th in none.
    Only the dates themselves (see counted) when the sentence has a date, a weekday or a period that is neither known nor right."""
    known, stated, given = known_dates(source), without_year(source), _given(question)
    told = {d for d in known_dates(question) if given and (d.month, d.day) == given[0]}
    told_bare = {given[0]} if given and not told else set()
    named, periods = known_dates(answer), known_periods(f"{source}\n{question}")
    starts = told or named & known or (set() if told_bare else known)  # an answer that says what it counts from has to be right from there

    def steps(sentence: str) -> list[tuple[int, str]]:
        own = {_period(m) for m in _PERIOD.finditer(sentence) if _WAY.match(sentence, m.end())} & periods  # not "your one-week holiday"
        return [(n * sign, unit) for n, unit in own or periods for sign in (1, -1) if _says(n, unit, source) in (0, sign)]

    def words(sentence: str) -> set[str]:
        return anywhere | in_sentence(sentence)

    def in_sentence(sentence: str) -> set[str]:
        ways = steps(sentence)
        reached = {end for start, step in product(starts, ways) if (end := moved(start, *step))} | (counted_dates & named)
        ends = {(end.month, end.day) for (month, day_), step in product(told_bare, ways) if (month, day_) != (2, 29)
                and (end := moved(date(2002, month, day_), *step))}
        dates, bare = known_dates(sentence), without_year(sentence)
        apart = {abs((a - b).days) for a in dates | named for b in dates if a != b}
        lengths = [_period(m) for m in _PERIOD.finditer(sentence)]
        between = [p for p in lengths if p[1] in ("day", "week") and p[0] * (7 if p[1] == "week" else 1) in apart]
        asked = {d for d in known_dates(answer) if (d.month, d.day) in without_year(question) | {(q.month, q.day) for q in known_dates(question)}}
        fine = known | told | reached - asked | (asked if between else set())  # not "No, it is not too late on 5 June 2027"
        days = {calendar.day_name[d.weekday()] for d in dates or named & fine}
        if not dates <= fine or not bare <= stated | told_bare | ends or any(p not in periods and p not in between for p in lengths):
            return set()
        if any(re.search(rf"\b{name}\b", sentence) and name not in days for name in calendar.day_name):
            return set()
        new, how = dates - known or bare - stated, _HOW.search(sentence)
        if not (dates - known - told or bare - stated - told_bare) and (how or not new) and not (how and _leads_to(sentence, named, without_year(answer))):
            return set()  # nothing is counted here: the usual check
        shown = [m.group() for m in _PERIOD.finditer(sentence)]
        # "from the handover date of 23 October 2026": that this is the handover is for a passage to say
        shown += [m.group() for m in _DATE.finditer(sentence) if new or _read(m.group()) not in known]
        shown += [m.group() for m in _NO_YEAR.finditer(sentence) if new or not without_year(m.group()) <= stated]
        found = content_words(" ".join(shown)) | {n.lower() for n in days}
        return found | {w for w in content_words(sentence) if w in _COUNTING or new and word_forms(w) & asked_for}

    counted_dates, asked_for = _reached(answer, source, question), all_forms(content_words(question))
    anywhere = counted(answer, source, question)
    return words
