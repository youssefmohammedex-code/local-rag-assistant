"""A second search when the first answer is "I don't know": people ask in other words than the documents use ("follow a
301" for "handle redirects"), and then the search can miss the passage that answers. The model guesses the words a manual
would use, the search runs again with them, and the question is answered from passages it hasn't seen. It runs only after
a refusal, so it can't change an answer that was given. Measurements: docs/EVALUATION.md, "A second search"."""

from __future__ import annotations

import re

SECOND_SEARCH_PASSAGES = 6  # in the development questions the right passage was among the first 3 new ones
SECOND_SEARCH_POOL = 20  # results of the second search the new passages are taken from

CLOSE_NOTE = "Close, but from documents that never mention"  # starts what is added below a refusal (rag.subject)

_REFUSAL = re.compile(r"\W*I don['\u2019]t know based on the provided documents", re.IGNORECASE)
# The model also refuses in its own words: "The passages do not mention a deposit [1, 2]."
_NOT = r"(?:not|n['\u2019]t)\s+(?:\w+ly\s+)?"
_DOCUMENTS = r"\b(?:passages?|documents?|documentation|texts?|context|sources?|excerpts?)\b"
_ABOUT = r"(?:information|details?|mention|indication|reference|statement|data|guidance|instructions?)\b"
_SAID = r"(?:mentioned|specified|stated|provided|given|described|discussed|covered|addressed|listed|indicated|included|found|available)\b"
_SAYS_NOTHING = re.compile("|".join((
    rf"{_DOCUMENTS}[^.;]*?\b(?:do|does|did)\s*{_NOT}(?:mention|specify|state|say|indicate|describe|discuss|address|cover|explain|include|contain"
    r"|provide|give|list|detail|define|clarify)\b",
    rf"\b(?:do|does|did)\s*{_NOT}(?:mention|specify|state|say|indicate)\b",
    rf"\b(?:do|does|did)\s*{_NOT}(?:provide|contain|give|include|have)\s+(?:\w+\s+){{0,3}}{_ABOUT}",
    rf"\b(?:is|are|was|were)\s*{_NOT}(?:mentioned|specified|stated)\b",
    rf"\b(?:is|are|was|were)\s*{_NOT}{_SAID}[^.;]*{_DOCUMENTS}",
    rf"\bthere (?:is|are|was|were) no (?:\w+\s+){{0,3}}{_ABOUT}",
    rf"\bthere (?:is|are|was|were) no\b[^.;]*\b{_SAID}[^.;]*{_DOCUMENTS}",
    rf"{_DOCUMENTS}[^.;]*\bno (?:\w+\s+){{0,3}}{_ABOUT}",
    r"\bI (?:do not|don['\u2019]t) know(?:[.,]|\s+(?:based|from))", r"\b(?:cannot|can['\u2019]t|unable to|not possible to) (?:be )?(?:find|determined?|answer(?:ed)?|say|tell)\b",
)), re.IGNORECASE)
_CONDITION = re.compile(r"\b(?:if|when|whenever|unless|where|because|since)\b", re.IGNORECASE)  # "If no port is given, ..." is a fact
_MORE = re.compile(r"\b(?:but|however|although|though|while|whereas|except|only|so)\b|;", re.IGNORECASE)  # and a fact follows
_ADVICE = re.compile(r"(?:please|you (?:may|might|should|would|will|can|could) (?:need|want|have|like|contact|check|refer|consult|ask))\b", re.IGNORECASE)
# "The information provided only covers the price of a course": what they are about instead, after a refusal
_SCOPE = re.compile(rf"(?:they|(?:the |these )?(?:provided |given )?(?:information|{_DOCUMENTS})(?: provided| given)?) (?:only|just) \w+", re.IGNORECASE)
_CITED = re.compile(r"\s*\[\d+(?:\s*[,\u2013-]\s*\d+)*\]")
_CITED_AFTER = re.compile(rf"([.!?])((?:{_CITED.pattern})+)")  # "It is free. [1]"


def _says_nothing(sentence: str) -> bool:
    found = _SAYS_NOTHING.search(sentence)
    return bool(found and not _CONDITION.search(sentence[:found.start()]) and not _MORE.search(sentence[found.end():]))


def is_refusal(answer: str) -> bool:
    """Is the answer the refusal the system prompt asks for, or one in the model's own words? The latter only when every sentence says
    that the documents don't say (or what they are about instead, or where to ask): an answer that also gives a fact is kept as an answer."""
    if _REFUSAL.match(answer):
        return True
    lines = [line.strip(" \t-*>") for line in _CITED_AFTER.sub(r"\2\1", answer.split(CLOSE_NOTE)[0]).split("\n")]
    sentences = [s for line in lines if not line.startswith("#") for s in re.split(r"(?<=[.!?])\s+", line) if re.search(r"\w", _CITED.sub("", s))]
    if not sentences or not _says_nothing(_CITED.sub("", sentences[0])):
        return False
    if any(_REFUSAL.search(s) for s in sentences[1:]):
        return True
    return all(_says_nothing(_CITED.sub("", s)) or _SCOPE.match(s) or (_ADVICE.match(s) and not _CITED.search(s)) for s in sentences[1:])


def keywords_prompt(question: str) -> str:
    return (f"A user asks: {question}\n\nGive 8 to 12 search keywords for finding the answer in a technical manual or rule "
            "book: the technical terms, setting names and synonyms its authors would use instead of the user's words. "
            "Reply with the keywords only, separated by spaces.")
