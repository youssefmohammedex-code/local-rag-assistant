"""Limits that don't name their column: "nurses over 50", "aged 20 to 30", "films that earned more than €15,000".

The name is written into the question ("nurses with a Age over 50"), and rag.conditions then reads it like any other limit. It is only done when one
column can be meant: the one with the ages, for people or where the question says that it is an age, or the only one with that currency whose
name fits the verb. "Films that cost more than €15,000" is not about their earnings."""

from __future__ import annotations

import re

from rag.citations import content_words
from rag.extremes import FullTable, match_words, number_columns
from rag.totals import _unit

_N = r"\d{1,3}"
_END = r"(?![\w%€$£]|[.,/-]\d)"
_LIMIT = r"(?:(?:more|less|fewer|higher|lower)\s+than|(?:no|not)\s+(?:more|less)\s+than|at\s+least|at\s+most|over|above|under|below|up\s+to)"
_OLD = r"\s+(?:years?\s+old|years?\s+of\s+age)"
_AGED = r"(?:aged|ages|between\s+the\s+ages\s+of|at\s+the\s+age\s+of)"
# Said to be an age, whatever the table is about: (pattern, how the limit is written)
_SURE = [(re.compile(p, re.I), said) for p, said in (
    (rf"\b(?:{_AGED}\s+(?:between\s+|from\s+)?)(?P<a>{_N})\s*(?:-|–|to|and)\s*(?P<b>{_N})(?:{_OLD})?{_END}", "between {a} and {b}"),
    (rf"\bbetween\s+(?P<a>{_N})\s+and\s+(?P<b>{_N}){_OLD}\b", "between {a} and {b}"),
    (rf"\b(?:{_AGED}\s+)?(?P<a>{_N})(?:{_OLD})?\s+(?:or|and)\s+(?:older|over|above)\b", "at least {a}"),
    (rf"\b(?:{_AGED}\s+)?(?P<a>{_N})(?:{_OLD})?\s+(?:or|and)\s+(?:younger|under|below)\b", "at most {a}"),
    (rf"\b(?:{_AGED}\s+)?(?P<how>{_LIMIT})\s+(?P<a>{_N}){_OLD}\b", "{how} {a}"),
    (rf"\b(?P<how>over|above|under|below)\s+(?:the\s+)?age\s+(?:of\s+)?(?P<a>{_N}){_END}", "{how} {a}"),
    (rf"\baged\s+(?P<how>{_LIMIT})\s+(?P<a>{_N}){_END}", "{how} {a}"),
)]
# "Employees over 50": the next word may not be what is counted ("over 50 hours").
_BARE = re.compile(rf"\b(?P<how>over|above|under|below)\s+(?P<a>{_N}){_END}(?=\s*(?:$|[?.!,;]|(?:are|is|were|was|do|does|did|have|has|had|who|that|which|in|from|at|on|with|and|there|work|works|live|lives|earn|earns|make|makes|"
                   r"joined|than)\b))", re.I)
_BARE_BETWEEN = re.compile(rf"\bbetween\s+(?P<a>{_N})\s+and\s+(?P<b>{_N}){_END}(?=\s*(?:$|[?.!,;]|(?:are|is|were|was|do|does|did|have|has|had|who|that|in|from|there)\b))", re.I)
_PEOPLE = frozenset(
    "people person persons man men woman women child children kid kids boy boys girl girls adult adults employee employees worker workers staff colleague colleagues member members nurse nurses doctor "
    "doctors patient patients student students pupil pupils teacher teachers professor professors player players athlete athletes runner runners swimmer swimmers rower rowers driver drivers pilot pilots "
    "manager managers director directors engineer engineers developer developers customer customers client clients guest guests visitor visitors tenant tenants resident residents volunteer volunteers "
    "participant participants applicant applicants candidate candidates passenger passengers singer singers musician musicians actor actors artist artists author authors writer writers judge judges "
    "conductor conductors dancer dancers coach coaches captain captains trainer trainers user users owner owners voter voters witness witnesses inhabitant inhabitants citizen citizens winner winners "
    "contestant contestants competitor competitors apprentice apprentices intern interns lawyer lawyers farmer farmers cook cooks chef chefs waiter waiters soldier soldiers officer officers "
    "salesperson salespeople technician technicians mechanic mechanics scientist scientists researcher researchers secretary secretaries gymnast gymnasts cyclist cyclists donor donors subscriber subscribers".split())
_BE = re.compile(r"(?:\s+(?:who|that|which|are|is|were|was|being))+\s*$", re.I)
_AMOUNT = r"[$€£¥]\s?\d"
_INCOME = (re.compile(rf"\b(?:(?:earn|mak|receiv|gross|generat|bring|tak|gett)(?:e?s|ed|ing|e)?|made|got|get|took|brought|(?:is|are|was|were)\s+paid)(?:\s+in)?\s+(?=(?:{_LIMIT}|between|from)\s+{_AMOUNT})", re.I),
           "earning earnings income incomes salary salaries wage wages pay revenue revenues takings takes turnover gross proceeds receipts sales".split())
_EXPENSE = (re.compile(rf"(?<!are )(?<!is )(?<!was )(?<!were )\b(?:pay|pays|paid|paying|spend|spends|spent|spending)\s+(?=(?:{_LIMIT}|between|from)\s+{_AMOUNT})", re.I),
            "fee fees price prices cost costs rent rents spending expense expenses charge charges fare fares premium premiums dues subscription contribution".split())


def _ages(table: FullTable) -> str:
    """The name of the only column with ages."""
    named = [table.names[i] for i in number_columns(table) if re.search(r"\bage\b", table.names[i], re.I)]
    return named[0] if len(named) == 1 and not re.search(r"\b(?:average|mean|median|min\w*|max\w*|limit|rating|group)\b", named[0], re.I) else ""


def _about_people(before: str, table: FullTable) -> bool:
    """Does what stands before a bare limit speak of people: "employees", "judo members who are", "employees in sales"?"""
    words = re.findall(r"[^\W\d][\w'-]*", _BE.sub("", before))
    while words and words[-1].lower() not in _PEOPLE:
        word = content_words(words.pop())
        cells = " ".join({r[i] for r in table.rows for i in range(len(table.names)) if i not in number_columns(table)})
        if word and (match_words(word, cells) != word or any(match_words(word, table.names[i]) for i in number_columns(table))):
            return False  # "employees with a bonus over 50"
    return bool(words)


def limits_named(question: str, table: FullTable) -> str:
    """The question with the names of the columns that its limits are about."""
    if age := _ages(table):
        for pattern, said in _SURE:
            question = pattern.sub(lambda m, said=said: f"with a {age} {said.format(**m.groupdict())}", question)  # type: ignore[misc]
        for pattern, said in ((_BARE_BETWEEN, "between {a} and {b}"), (_BARE, "{how} {a}")):
            for match in reversed(list(pattern.finditer(question))):
                if _about_people(question[:match.start()], table):
                    question = f"{question[:match.start()]}with a {age} {said.format(**match.groupdict())}{question[match.end():]}"
    for pattern, names in (_INCOME, _EXPENSE):
        for match in reversed(list(pattern.finditer(question))):
            sign = re.search(r"[$€£¥]", question[match.end():])
            fits = [i for i in number_columns(table) if sign and sign.group() in _unit([r[i] for r in table.rows]) and match_words(set(names), table.names[i])]
            if len(fits) == 1:
                question = f"{question[:match.start()]}with a {table.names[fits[0]]} {question[match.end():]}"
    return question
