"""Conditions of a price that the model's calculation leaves out: "children between 4 and 15 pay 5 euros a night, younger children are free".

Asked for the calculation (rag.formula), qwen2.5:7b names the right prices and often overlooks what stands next to them: that the second
child pays half, that groups get 10% off, that nothing is charged in July and August. Asked about these sentences alone, without the
passages, it says well which of them concern the question. So the sentences with such a condition are looked up near the numbers of the
calculation, the model is asked which apply, and if one does, it writes the calculation again with that sentence in view.

Code decides what it can: months without a fee are taken off a year, a discount for students needs students in the question, and with "from the fourth
day on, skis cost 16 euros a day", five days are three at the first price and two at the other."""

from __future__ import annotations

import re
from collections.abc import Callable

from rag.citations import all_forms, content_words, word_forms
from rag.store import Hit
from rag.sums import _ANY_SENTENCE, _MONTH, _NAME, months_charged

MAX_RULES = 4
TOKENS = 100
_TIME = r"(?:hours?|nights?|days?|weeks?|months?|years?)"
_CONDITION = re.compile(
    r"\b(?:free|half|discount|nothing|only|except|unless|instead|at\s+most|younger|older|less|no\s+more|no\s+(?:\w+\s+)?(?:fee|charge|rent|cost)s?|not\s+charged|\d+\s*%\s+off|\w+\s+off"
    rf"|from\s+the\s+\w+\s+(?:{_TIME}|child|person|guest|copy|item)\b.*\bon|after\s+(?:the\s+)?(?:first\s+)?\w+\s+{_TIME}|first\s+\w+\s+{_TIME})\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_YEAR = re.compile(r"\b(?:whole|full|entire|per|a|one)\s+(?:\w+\s+)?year\b|\b(?:12|twelve)\s+months\b", re.I)
_TWELVE = re.compile(r"(?<![\d.])12(?![\d.])(?=\s*(?:\(\s*months?\b|[*/+)-]|$))")
_WHO = re.compile(r"^(?:the\s+)?(\w+s)\s+(?:get|gets|pay|pays|receive|have)\b", re.I)  # "Students get 9 euros off"
_PERIODS = frozenset("hour hours night nights day days week weeks month months year years".split())
_COUNT = {word: n for n, word in enumerate("one two three four five six seven eight nine ten eleven twelve".split(), 1)}
_ORDINAL = {word: n for n, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), 1)}
_FROM_ON = re.compile(r"\bfrom\s+the\s+(?P<n>\w+)\s+(?P<unit>[a-z]+)\s+on(?:wards?)?\b", re.I)  # "From the fourth day on"
_AGE = re.compile(r"\b(\d+)[\s-]years?[\s-]old\b|\b(?:is|aged?)\s+(\d+)(?=\s*(?:[,.?]|and\b|years\b))", re.I)
_FREE_UNDER = re.compile(r"\b(?:children|kids)\s+(?:under|younger\s+than|below)\s+(\d+)\b[^.]*\bfree\b|\bfree\s+for\s+(?:children|kids)\s+(?:under|younger\s+than|below)\s+(\d+)\b", re.I)
_CHILD = re.compile(r"\b(?:child(?:ren)?|kids?|daughter|son|year[\s-]old)\b", re.I)
_ADULT = re.compile(r"\badults?\b", re.I)
_MORE = re.compile(r"\b(?:and|with|without|plus|including|each|together|discount|members?|students?|child(?:ren)?|second|people|persons?)\b", re.I)
_GROUP = re.compile(r"^groups?\s+of\s+(?:at\s+least\s+)?(\w+)\b", re.I)
_ALL = frozenset("cost costs price prices pay pays paid euro euros dollars fee fees charge charged total altogether together much many free per one two three four five six seven eight nine ten eleven twelve first second".split())

SYSTEM = """You check which price rules concern a question. For each rule, write its number, then "yes" if the question's own words show that \
the rule's case is given, or "no", and the reason in a few words. "No" when the question says nothing of the case."""
EXAMPLES = (
    ("What does a room cost for six nights for two people?", ["From the fifth night on, a room costs 40 euros a night.", "Students get 10% off.", "In January, no cleaning fee is charged."],
     "1: yes, six nights are more than five\n2: no, no students named\n3: no, January not named"),
    ("What does my daughter, who is 3, pay for a whole year of lessons?", ["In May, no fee is charged.", "Children under 5 pay half.", "Adults over 65 get 5 euros off.", "A pause costs 3 euros a month."],
     "1: yes, a whole year includes May\n2: yes, 3 is under 5\n3: no, a child of 3\n4: no, no pause named"),
)
APPLIES = "This applies to the question, so take it into account: {rules}"
FREE = " Whoever or whatever is free costs 0."  # otherwise it is taken by half now and then
OTHER = "This does not apply to the question, so leave it out: {rule}"

Ask = Callable[[list[dict]], str]


def _words(text: str) -> set[str]:
    """The words of a text that say what it is about. A 3-year-old is a child."""
    words = {"child" if w in ("children", "kid", "kids", "daughter", "son") else w for w in content_words(text)}
    if (age := _AGE.search(text)) and int(next(filter(None, age.groups()))) < 18:
        words.add("child")
    return {w for w in words - _ALL if not w[0].isdigit()}


def _numbers(text: str) -> set[float]:
    return {float(n) for n in _NUMBER.findall(text.replace(",", ""))}


def _parts(rule: str, question: str) -> tuple[int, int, str] | None:
    """(3, 2, "day") for "From the fourth day on, skis cost 16 euros a day" and a question about five days: three days before, two from then on.
    None if the rule or the question names no such number."""
    if not (start := _FROM_ON.search(rule)):
        return None
    said, unit = start["n"].lower(), start["unit"].lower().rstrip("s")
    first = _ORDINAL.get(said) or int(re.sub(r"\D", "", said) or 0)
    asked = {_COUNT.get(n.lower()) or int(n) for n in re.findall(rf"\b(\d+|{'|'.join(_COUNT)})[\s-]+{re.escape(unit)}s?\b", question, re.I)}
    return (first - 1, max(asked) - first + 1, unit) if first > 1 and len(asked) == 1 else None


def _later_price(rule: str) -> float | None:
    """20 for "32 euros a day, from the fourth day on 20 euros a day" and for "20 euros a day from the fourth day on"."""
    if not (start := _FROM_ON.search(rule)):
        return None
    found = _NUMBER.findall(rule[start.end():]) or _NUMBER.findall(rule[:start.start()])[-1:]
    return float(found[0]) if found else None


def _products(calculation: str) -> list[set[float]]:
    return [_numbers(part) for part in _NAME.sub(" ", calculation.split("=")[0]).split("+")]


def _has_parts(calculation: str, rule: str, before: int, after: int) -> bool:
    """Whether a calculation has the days of both prices, each in its own product, and the second price: "24 * 3 + 16 * 2"."""
    products, price = _products(calculation), _later_price(rule)
    if price is None:  # from then on it is free
        return any(before in product for product in products)
    later = {float(after)} if "%" in rule else {float(after), price} if after > 1 else {price}
    return any(later <= product and any(before in other or before == 1 for other in products[:n] + products[n + 1:]) for n, product in enumerate(products))


def _subject(sentence: str) -> set[str]:
    """{"small", "room"} for "From the seventh month on, a small room costs 45 euros a month"."""
    return _words(_FROM_ON.sub("", sentence)) - _PERIODS


def _first_price(rule: str, sentences: list[str]) -> float | None:
    """What the same thing costs before the price changes: 24 for "Skis cost 24 euros a day, boots cost 11 euros a day"."""
    start = _FROM_ON.search(rule)
    if start and len(found := _NUMBER.findall(rule[:start.start()])) == 1 and _NUMBER.search(rule[start.end():]):
        return float(found[0])
    subject = all_forms(_subject(rule))
    clauses = [c for s in sentences if s != rule and not _FROM_ON.search(s) for c in re.split(r",\s+|;\s+|\s+and\s+", s)]
    prices = set()
    for clause in clauses:
        own, found = _subject(clause), _NUMBER.findall(clause)
        # "Skis cost 28 euros a day in winter" makes the price unclear
        if own and len(found) == 1 and (all(word_forms(w) & subject for w in own) or all(word_forms(w) & all_forms(own) for w in _subject(rule))):
            prices.add(float(found[0]))
    return prices.pop() if len(prices) == 1 else None


def _only_this(question: str) -> bool:
    """Whether a question is about one thing for one period: not "a boat and two life jackets", not "for two people for six nights"."""
    return not _MORE.search(question) and len(re.findall(rf"\b(?:\d+|{'|'.join(_COUNT)})\b", question, re.I)) == 1


def _written(rule: str, question: str, sentences: list[str]) -> str:
    """The calculation by code, if the question asks for nothing else: "24 (euros a day) * 3 (days) + 16 (euros a day) * 2 (days)"."""
    parts, first, later = _parts(rule, question), _first_price(rule, sentences), _later_price(rule)
    if not parts or first is None or "%" in rule or not _only_this(question) or (later is None and not re.search(r"\bfree\b", rule, re.I)):
        return ""
    before, after, unit = parts
    if after < 1:
        return f"{first:g} (per {unit}) * {before + after} ({unit}s)"
    line = f"{first:g} (per {unit} at first) * {before} ({unit}s)"
    return line if later is None else f"{line} + {later:g} (per {unit} from then on) * {after} ({unit}s)"


def _divided(calculation: str, question: str, hits: list[Hit]) -> tuple[str, Callable[[str], bool], str] | None:
    """What to say about a price that changes from some day on, if the calculation divides the days wrongly or uses that price for something else,
    a check for the next calculation, and the right one if code can write it."""
    sentences = list(dict.fromkeys(s.strip("-* ") for h in _same_document(calculation, hits) for s in _ANY_SENTENCE.split(h.text)))
    asked = all_forms(_words(question))

    def named(sentence: str) -> bool:
        return bool(subject := _subject(sentence)) and all(word_forms(word) & asked for word in subject)

    for rule in sentences:
        if not (parts := _parts(rule, question)):
            continue
        before, after, unit = parts
        price = _later_price(rule)
        about = named(rule)
        if about and after > 0:
            if not _has_parts(calculation, rule, before, after):
                text = f"{rule} So of the {before + after} {unit}s, {before} {'has' if before == 1 else 'have'} the first price and {after} {'has' if after == 1 else 'have'} the price of this rule."
                return APPLIES.format(rules=text), lambda new, rule=rule, before=before, after=after: _has_parts(new, rule, before, after), _written(rule, question, sentences)
            continue
        others = [s for s in sentences if s != rule and _NUMBER.search(s) and not _FROM_ON.search(s)]
        if price is None or not any(price in product for product in _products(calculation)) or any(price in _numbers(s) for s in others if named(s)):
            continue
        if about or any(named(s) for s in others):  # the price of a small room, and the question is about a large one
            return OTHER.format(rule=rule), lambda new, price=price: bool(_numbers(new)) and not any(price in product for product in _products(new)), _written(rule, question, sentences) if about else ""
    return None


def _enough(size: str, question: str) -> bool:
    """Whether a question may be about a group of that size: it names so many, or a group."""
    least = _COUNT.get(size.lower()) or (int(size) if size.isdigit() else 0)
    named = [_COUNT.get(n.lower()) or int(n) for n in re.findall(rf"\b(?:\d+|{'|'.join(_COUNT)})\b", question, re.I)]
    return not least or sum(named) >= least or bool(re.search(r"\b(?:groups?|class|team|club|all|everyone|guests)\b", question, re.I))


def _same_document(calculation: str, hits: list[Hit]) -> list[Hit]:
    """The passages of the document that the numbers of the calculation are from, the one with most of them first."""
    used = _numbers(calculation)
    best = max(hits, key=lambda h: len(used & _numbers(h.text)), default=None)
    if best is None or not used & _numbers(best.text):
        return []
    return [best, *(h for h in hits if h.source == best.source and h is not best)]


def conditions(calculation: str, question: str, hits: list[Hit]) -> list[str]:
    """The sentences with a condition that could change the calculation: from the document that its numbers are from, about the same things, and
    with something in them that the calculation doesn't have yet."""
    used = _numbers(calculation)
    taken_off = {n for n in used if n < 1} | {float(n) for n in re.findall(r"[-−–]\s*(\d+(?:\.\d+)?)", calculation)}
    asked = all_forms(_words(question))
    about = all_forms(_words(question) | _words(calculation))
    found: list[str] = []
    for hit in _same_document(calculation, hits):
        for sentence in _ANY_SENTENCE.split(hit.text):
            rule = sentence.strip("-* ")
            if not _CONDITION.search(rule) or rule in found or len(content_words(rule)) < 3:
                continue
            numbers = _numbers(rule)
            who = _WHO.match(rule)
            if who and who[1].lower() != "groups" and not all_forms(_words(who[1])) & asked:
                continue
            # The 2 of "Students get 2 euros off" may be used for two days, so there it has to be taken off
            here = taken_off if who else used
            if numbers and all({n, n / 100, 1 - n / 100} & here for n in numbers):
                continue  # "From the 8th night on, the pitch costs 12 euros", and both are in it
            if _parts(rule, question):
                continue  # see _divided
            if (group := _GROUP.match(rule)) and not _enough(group[1], question):
                continue
            if _MONTH.search(rule) and not _MONTH.search(question):
                continue  # see without_free_months
            if any(word_forms(w) & about for w in _words(rule)):
                found.append(rule)
    return found[:MAX_RULES]


def without_free_months(calculation: str, question: str, hits: list[Hit]) -> str:
    """"230 * 10 (months)" for "230 * 12 (months)" when the question is about a whole year and no fee is charged in July and August."""
    if not _YEAR.search(question) or _MONTH.search(question) or len(_TWELVE.findall(calculation)) != 1:
        return calculation
    about = all_forms(_words(question) | _words(calculation))
    sentences = [s for h in _same_document(_TWELVE.sub("", calculation), hits) for s in _ANY_SENTENCE.split(h.text) if _MONTH.search(s)]
    # "Towels are free in May" says nothing of the course
    months = months_charged("\n".join(s for s in sentences if not (named := _words(_MONTH.sub("", s)) - {"monthly"}) or all_forms(named) & about))
    return _TWELVE.sub(f"{next(iter(months)):g}", calculation) if len(months) == 1 else calculation


def applying(question: str, rules: list[str], ask: Ask) -> list[str]:
    """Those of the rules that the model says concern the question."""
    def listed(some: list[str]) -> str:
        return "\n".join(f"{n}. {rule}" for n, rule in enumerate(some, 1))

    messages = [{"role": "system", "content": SYSTEM}]
    for asked, some, reply in EXAMPLES:
        messages += [{"role": "user", "content": f"Question: {asked}\n{listed(some)}"}, {"role": "assistant", "content": reply}]
    said = ask([*messages, {"role": "user", "content": f"Question: {question}\n{listed(rules)}"}])
    yes = {int(n) for n in re.findall(r"^\s*(\d)\W+yes\b", said, re.M | re.I)}
    return [rule for n, rule in enumerate(rules, 1) if n in yes]


def by_period(calculation: str, question: str, hits: list[Hit], again: Callable[[str], str]) -> str:
    """The calculation with the days of a price that changes from some day on, if the model's next try has them."""
    if not (divided := _divided(calculation, question, hits)):
        return calculation
    say, fits, written = divided
    return written or (new if fits(new := again(f"\n\n{say}")) else calculation)


def without_free_child(calculation: str, question: str, rules: list[str]) -> str:
    """"14 * 2 (adults) + 0 (child)" for "14 * 2 (adults) + 9 (child)" if children of that age are free."""
    ages = [int(next(filter(None, age))) for age in _AGE.findall(question)]
    if len(ages) != 1 or not any((free := _FREE_UNDER.search(rule)) and ages[0] < int(free[1] or free[2]) for rule in rules):
        return calculation
    parts = re.split(r"\s\+\s(?![^()]*\))", calculation.split(" = ")[0])
    child = [n for n, part in enumerate(parts) if _CHILD.search(part) and not _ADULT.search(part)]
    if len(child) != 1 or len(parts) < 2:
        return calculation
    return " + ".join("0 (child, free)" if n == child[0] else part for n, part in enumerate(parts))


def minded(calculation: str, question: str, hits: list[Hit], ask: Ask, again: Callable[[str], str]) -> str:
    """The model's calculation with the conditions that apply. `again` asks for the calculation once more, with a text behind the request."""
    rules = conditions(calculation, question, hits)
    if rules and (apply := applying(question, rules, ask)):
        more = "\n\n" + APPLIES.format(rules=" ".join(apply)) + (FREE if any(re.search(r"\bfree\b", rule, re.I) for rule in apply) else "")
        calculation = without_free_child(again(more) or calculation, question, apply)
    return without_free_months(by_period(calculation, question, hits, again), question, hits)
