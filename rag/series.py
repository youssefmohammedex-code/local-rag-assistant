"""Items that an answer lists in a sentence: "It needs NumPy, python-dateutil and tzdata".

"The second one" is then python-dateutil. The chat model often miscounts, so the counting is done here, as rag.followup does for the items of a list.
Only a clear list counts: one in the whole answer, with items that are short, and no half-sentence between them."""

from __future__ import annotations

import re

MAX_WORDS = 9  # of an item
_SENTENCE = re.compile(r"(?<=[.!?])(?<!\bDr\.)(?<!\bProf\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bSt\.)(?<!\bNo\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+")
_AND = re.compile(r"\s+(?:and|or|as\s+well\s+as)\s+", re.I)
_LAST = re.compile(r"^(?:and|or|as\s+well\s+as)\s+", re.I)
# What may stand in front of the first item, separated by a comma: "In the first week, ..."
_OPENING = re.compile(r"^(?:in|on|at|before|after|if|when|for|during|with|to|by|from|since|as|until|once|while|yes|no|however|according|based|additionally|also|currently|overall|first|finally|"
                      r"generally|usually|normally|here|specifically|therefore|thus|so)\b", re.I)
# The words that lead to the first item: "The soup contains | celery", "approved by your | line manager"
_LEADS = re.compile(r"\b(?:is|are|was|were|be|includ(?:e|es|ing)|contains?|requires?|needs?|gets?|has|have|serves?|covers?|offers?|supports?|accepts?|uses?|on|by|with|in|to|from|via|of|for|"
                    r"between|the|an?|your|our|their|its|as|like)\s+(?!.*\b(?:is|are|was|were|be|includ(?:e|es|ing)|contains?|requires?|needs?|gets?|has|have|serves?|covers?|offers?|supports?|"
                    r"accepts?|uses?|on|by|with|in|to|from|via|of|for|between|the|an?|your|our|their|its|as|like)\s)", re.I)
# The verb whose object is the list: "Typer needs | rich to show nicely formatted errors"
_VERB = re.compile(r"\b(?:is|are|was|were|include[sd]?|including|contains?|requires?|needs?|gets?|has|have|serves?|covers?|offers?|supports?|accepts?|uses?|(?:depends?|relies|rely)\s+on|consists?\s+of)\s+"
                   r"(?:(?:either|both)\s+)?", re.I)
_CAN = re.compile(r"^(?:you|we|they|it|guests|members)\s+(?:can|may|must|should|have\s+to|need\s+to)\s+(?:(?:also|only|either)\s+)?[a-z]+\s+(?=\S)", re.I)  # "You can borrow | books"
_NO_ITEM = re.compile(r"^(?:which|who|whose|where|that|such|for\s+example|e\.g|including|however|if|when|as|since|because|so|but|then|while|not|it|they|he|she|we|you|there|"
                      r"written|made|called|known|located|based|depending|respectively|especially|particularly|only|either|both|with|without|for|provided|can|could|cannot|may|must|need|needs|just|also|aiming)\b", re.I)
_CLAUSE = re.compile(r"[:;=]|\b(?:is|are|was|were|has|have|had|can|cannot|may|must)\b", re.I)
_SAYS = re.compile(r"\b(?:you|we|they|it|he|she|i)\s+(?!can\b)[a-z]+", re.I)
_ENDS = re.compile(r"\s+(?:but|which|who|while|whereas|because|if|when|so|are|is|were|was|have|has|had|can|will|must|should|do|does)\b.*$", re.I)
_NAME = r"[A-Z0-9][\w'’.&-]*"
_NAME_LAST = re.compile(rf"(?:{_NAME})(?:\s+(?:(?:of|the|and|de|van|von)\s+)*{_NAME})*$")
_NAME_FIRST = re.compile(rf"^{_NAME}(?:\s+(?:(?:of|the|and|de|van|von)\s+)*{_NAME})*(?=\s+[a-z])")
_PAIR = re.compile(r"\b(?:both|either)\b|\btwo\b[^,.]*:\s", re.I)  # says that there are two
_LIKE_A_NAME = re.compile(r"[A-Z]|\w*[_\d]\w*[A-Za-z_]|\w+[-.]\w*\d")
_DOING = re.compile(r"(?!(?:bring|string|thing|spring|evening|morning|building|king|ring|wing)\b)(?:\w+ly\s+|thus\s+)?\w+ing\b", re.I)
_NOTHING = re.compile(r"\W*(?:I\s+(?:don['’]t|do\s+not)\s+know|the\s+(?:documents|passages)\s+do\s+not)\b", re.I)
_ARTICLE = re.compile(r"^(?:the|an?|your|our|their|its)\s+", re.I)


def _first(text: str, second: str) -> str:
    """The first item, at the end of what stands before the first comma; "" when its start isn't clear."""
    _, colon, text = text.rpartition(":")
    text = _CAN.sub("", text.strip())
    if same := re.match(rf"[$€£¥]?{_NAME}\s+(in|to|of|for|with|by|at|from)\b", second):  # "R303 in Ghent": then "R391 in Bruges", not "Bruges"
        starts = list(re.finditer(rf"(?<!\S)[$€£¥]?{_NAME}\s+{same[1]}\b", text))
        return text[starts[-1].start():] if starts else ""
    if _NAME_LAST.fullmatch(second) and (found := _NAME_LAST.search(text)):
        return found.group()
    if colon and len(text.split()) <= MAX_WORDS:
        return text
    if (verb := _VERB.search(text)) and verb.start():
        item = text[verb.end():]
        if len(item.split()) <= MAX_WORDS and not re.match(r"\w+ed\s|(?:in|on|at|for|to|by|with|from)\s", item, re.I):
            return item
    leads = list(_LEADS.finditer(text))
    if len(text.split()) <= 4 and not (leads and leads[-1].start() and not re.match(r"(?:of|for|in|on|to|with|by|as)\b", leads[-1].group(), re.I)):
        return text  # but "check the tyre pressure" has one of the words that lead to an item
    item = text[leads[-1].end():] if leads else ""
    return "" if leads and not leads[-1].start() and len(item.split()) > 3 else item  # "The documents discuss connection pooling"


def _in_sentence(sentence: str, pair: bool) -> list[str]:
    parts = [p.strip() for p in re.split(r",\s+", re.sub(r"\s*\([^)]*\)", "", sentence).rstrip(".!?: "))]
    if len(parts) > 1 and ":" not in parts[0] and _OPENING.match(parts[0]) and not (_SAYS.search(parts[0]) and not _SAYS.search(parts[1])):
        if len(parts) > 2 and not _LEADS.search(parts[1]):
            return []  # "In Hyde Park, Battersea Park, Greenwich Park and ..."
        parts = parts[1:]
    last = next((i for i, p in enumerate(parts) if i and _LAST.match(p)), None)
    if last is not None:
        parts = [*parts[:last], _LAST.sub("", parts[last])]
    else:
        last = next((i for i, p in enumerate(parts) if _AND.search(p) and (i or len(parts) == 1)), None)
        if last is None or len(both := _AND.split(parts[last])) != 2 or last and _AND.search(parts[0]):
            return []
        parts = [*parts[:last], *both]
    if len(parts) < 2 or last == 1 and len(parts) == 2:
        return []
    subject = len(_ARTICLE.sub("", parts[0]).split()) <= 3 or bool(_NAME_LAST.fullmatch(parts[0]))
    end = _ENDS.sub("", parts[-1])
    if subject and end == parts[-1] and (name := _NAME_FIRST.match(end)):  # "Legal and Human Resources moved to ..."
        end = name.group()
    rest = [_ARTICLE.sub("", p) for p in (*parts[1:-1], end)]
    if any(not p or _NO_ITEM.match(p) or _CLAUSE.search(p) or len(p.split()) > MAX_WORDS for p in rest):
        return []
    items = [_ARTICLE.sub("", _first(parts[0], rest[0])), *rest]
    items[0] = re.sub(r"^(?:either|both)\s+", "", items[0], flags=re.I)
    items[0] = "" if items[0].isdigit() or _CLAUSE.search(items[0]) else items[0]
    if len({bool(_DOING.match(i)) and len(i.split()) != 2 for i in items}) > 1:  # "reading room" is a thing
        return []  # "a rework of httpcore, addressing issues in the pool and redesigning the API"
    if len(items) == 2 and not pair and not _PAIR.search(sentence) and not all(_LIKE_A_NAME.match(i) for i in items):
        return []  # "Rain barrels are welcome and may hold up to 500 litres"
    return items


def sentence_items(text: str, pair: bool = False) -> list[str]:
    """The items, in order, if a text lists some in exactly one of its sentences. The first one is "" when it isn't clear where it starts.
    `pair`: the question asks for one of two ("the latter")."""
    if _NOTHING.match(text):
        return []
    found = [items for sentence in _SENTENCE.split(text) if (items := _in_sentence(sentence, pair))]
    words = [items for items in found if not all(re.fullmatch(r"\W*\d[\d.,]*\W*(?:\w+)?", i) for i in items[1:])]  # not "in 2, 4 and 6 hours"
    found = [items for items in words if len(items) > 2] or words
    return found[0] if len(found) == 1 else []
