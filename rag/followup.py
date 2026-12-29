"""Follow-up questions: rewrite the latest question so it can be searched on its own.

"Does it support HTTP/2?" after "What is httpcore?" retrieves nothing useful by itself, and pasting the
previous question in front of it breaks when the user switches topic. So, when there is a conversation,
the chat model rewrites the latest question into a standalone one, using the earlier questions and their
answers (shortened; a list becomes its numbered item names, so "the sixth one" can be looked up), and is told
to return a question that is already self-contained unchanged."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag.bm25 import tokenize
from rag.series import sentence_items

# Words that point back at the conversation: a rewrite replaces them ("it" and "its" are stopwords already).
# Ordinals and "last"/"former"/"latter" point at an item of the previous answer ("What does the last one do?").
REFERENCE_WORDS = frozenset(tokenize(
    "they them there these those one ones he she him her same above previous mentioned former latter last "
    "first second third fourth fifth sixth seventh eighth ninth tenth"))
_NUMBER_WORDS = ("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth").split()
_ORDINAL = rf"(?:(?:second|third|next)[ -]to[ -]last|{'|'.join(_NUMBER_WORDS)}|last|former|latter|\d+(?:st|nd|rd|th))"
_YOU_SAID = (r"you(?:'ve| have| had| just| already)*\s+(?:listed|mentioned|named|described|gave|given|said|showed|shown|"
             r"suggested|explained)(?:\s+(?:earlier|before|above|previously|first))?")
# Phrases that only point at an earlier answer. The rewrite puts the item's name in their place.
_POINTERS = re.compile(
    rf"^[^,:?]*\b(?:back to|{_YOU_SAID}|your (?:\w+ )?answer)\b[^,:?]*[,:]"  # "Of the options you listed earlier, ..."
    rf"|\b{_ORDINAL}\s+(?:[\w-]+\s+){{0,4}}?{_YOU_SAID}"  # "the third dependency you named"
    rf"|\b{_ORDINAL}\s+(?:[\w-]+\s+){{0,2}}?ones?\b"  # "the second deprecated one"
    rf"|\b{_ORDINAL}\s+[a-z]+\b"  # "the second function"
    rf"|\bthe\s+{_ORDINAL}(?=\s*[?.!]*$)"  # "And the second to last?"
    r"|\bthe\s+other(?:\s+one\b|(?=\s*[?.!]*$))"  # "And in the other one?"
    rf"|\b{_YOU_SAID}", re.I)
# "The second one" may be an item that the answer lists in a sentence; "the first train" is something else.
_THE_OTHER = re.compile(r"\bthe\s+other(?:\s+one\b|(?=\s*[?.!]*$))", re.I)
_ONE_OF_THEM = re.compile(rf"\b{_ORDINAL}\s+(?:[\w-]+\s+){{0,2}}?(?:ones?|steps?|items?|things?|options?)\b|\bthe\s+(?:former|latter)\b|\bthe\s+{_ORDINAL}(?=\s*[?.!]*$)|\b{_ORDINAL}\s+(?:[\w-]+\s+){{0,4}}?{_YOU_SAID}", re.I)
_ONLY_AN_ITEM = re.compile(rf"\W*(?:(?:and|but|or|so)\s+)?(?:(?:what|how)\s+about\s+)?(?:(?:for|in|at|with|to|of|on|from)\s+)?the\s+(?:{_ORDINAL}|other)(?:\s+one)?\W*", re.I)
_LEANS = re.compile(r"\W*(?:and|but|or|so|what\s+about|how\s+about)\b", re.I)  # says little without the question before it
_EARLIER = re.compile(rf"\bback to\b|\b{_YOU_SAID}|\byour\s+(?:\w+\s+)?answer\b", re.I)  # may mean an answer before the last one
HISTORY_TURNS = 3  # earlier questions shown to the model
ANSWER_CHARS = 600  # how much of the last answer the rewrite sees (~150 tokens: ~4 s on a laptop CPU)
EARLIER_ANSWER_CHARS = 250  # the same for each answer before it
MAX_ITEMS = 40  # items of a list answer shown to the rewrite: the first ones, and always the last 3
MAX_GROWTH = 3  # a rewrite longer than this many times the question (plus 12 words) is rejected

PROMPT = """You rewrite questions from a conversation about documents so that they can be understood on their own.

Earlier questions, oldest first:
{history}

Latest question: {question}

Rewrite the latest question so it can be understood without the conversation:
- Replace words like "it", "its", "they" and "there" with what they refer to.
{item_rule}
- If the latest question does not name the library, tool or document it is about, add the one the \
earlier questions are about.
- Add nothing else from the earlier questions, and keep the rest of the wording.
If the latest question already names what it is about, return it unchanged. Reply with the question only."""

ITEM_RULE = """- Replace a reference to an item of the last answer, such as "the second one" or "the last one", with that \
item's name."""
# For a question that points back at an answer (see _POINTERS), which is shown the earlier answers too.
POINTING_RULE = """- Replace a reference to an item of an answer, such as "the second one" or "the last one", with that item's \
name. It means the last answer, unless the question points at an earlier one.
- Leave out words that only point back, such as "you mentioned earlier"."""

QUESTION_CHARS = 600  # of an earlier question shown in a prompt
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")  # the prompt lists earlier questions as "- ..."
_PREFIX = re.compile(r"^\s*(?:rewritten question|standalone question|question|rewrite|answer)\s*:\s*", re.I)


def rewrite_prompt(question: str, history: list[str], last_answer: str | None = None,
                   earlier_answers: Sequence[str | None] = ()) -> str:
    """`earlier_answers` are the answers to the questions before the last one, in the same order (None or "" for
    a question without an answer). They are shown, and list answers outlined, only when the question points back
    at an answer ("the third one", "you mentioned"): on other follow-ups the longer prompt made one rewrite worse."""
    question = question.strip()
    history = [shorten_question(h) for h in history]
    if not _POINTERS.search(question):
        earlier = "\n".join(f"- {h}" for h in [h.strip() for h in history if h.strip()][-HISTORY_TURNS:])
        if answer := shorten_answer(last_answer or ""):
            earlier += f"\n\nAnswer to the last of them (shortened):\n{answer}"
        return PROMPT.format(history=earlier, question=question, item_rule=ITEM_RULE)
    before = list(earlier_answers)[-(len(history) - 1):] if len(history) > 1 else []
    answers = [None] * (len(history) - 1 - len(before)) + before + [last_answer]
    turns = [(h.strip(), a) for h, a in zip(history, answers, strict=True) if h.strip()][-HISTORY_TURNS:]
    lines = []
    other = the_other(question, turns)
    for i, (asked, reply) in enumerate(turns):
        lines.append(f"- {asked}")
        is_last = i == len(turns) - 1
        shown = outline(reply or "", ANSWER_CHARS if is_last else EARLIER_ANSWER_CHARS)
        if shown:
            lines.append(f"{'Last answer' if is_last else 'Answer'} (shortened):\n{shown}")
            if meant := referred_item(question, reply or "", in_sentence=is_last or _EARLIER.search(question) is not None):
                lines.append('In this answer, "the {} one" is: {}'.format(*meant))
            elif other and other[0] == i:
                lines.append(f'In this answer, "the other one" is: {other[1]}')
    return PROMPT.format(history="\n".join(lines), question=question, item_rule=POINTING_RULE)


def answer_items(answer: str) -> list[tuple[str, str]]:
    """(name, rest) of each item when the answer is a list: its headings, or else its outermost bullets or
    numbers. Empty when it has fewer than two."""
    text = _strip(answer)
    headings = re.findall(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", text, flags=re.M)
    if len(headings) > 1:
        return [(h.strip("*` "), "") for h in headings]
    found = re.findall(r"^([ \t]*)(?:[-*•]|\d+[.)])[ \t]+(\S.*)$", text, flags=re.M)
    outer = min((len(indent.expandtabs(4)) for indent, _ in found), default=0)
    items = []
    for indent, line in found:
        if len(indent.expandtabs(4)) == outer:
            # "**Name**: text", "`name` - text" or "Name: text"; otherwise the whole line is the name
            named = re.match(r"(\*\*.+?\*\*|`[^`]+`|[^:]{1,60}?)\s*(?::|\s[-–—]\s)\s*(.*)", line)
            name, rest = named.groups() if named else (line, "")
            items.append((_plain(name).rstrip(":"), _plain(rest)))
    return items if len(items) > 1 else []


def referred_item(question: str, answer: str, in_sentence: bool = True) -> tuple[str, str] | None:
    """(ordinal, item name) when the question says "the sixth one" or "the second to last option" and the answer is
    a list with that item, or lists it in a sentence (when that may count). Counting is left to code: the model miscounts, above all from the end."""
    found = re.search(rf"\b{_ORDINAL}\b", question, re.I)
    items = answer_items(answer)
    if found and not items and in_sentence and _ONE_OF_THEM.search(question):
        items = [(name, "") for name in sentence_items(_plain(_strip(answer)), found[0].lower() in ("former", "latter"))]
    if not found or not items:
        return None
    ordinal = found[0].lower().replace("-", " ")
    from_end = re.fullmatch(r"(\w+) to last", ordinal)
    if ordinal in ("last", "latter"):
        index = len(items) - 1
    elif from_end:
        index = len(items) - {"next": 2, "second": 2, "third": 3}[from_end[1]]
    elif ordinal == "former":
        index = 0
    else:
        index = (int(ordinal[:-2]) if ordinal[0].isdigit() else _NUMBER_WORDS.index(ordinal) + 1) - 1
    return (ordinal, items[index][0]) if 0 <= index < len(items) and items[index][0] else None


def last_question_again(question: str, history: Sequence[str], last_answer: str | None, earlier_answers: Sequence[str | None] = ()) -> str | None:
    """"And the third one?", after "How many people does Heron carry?", is the same question about the third boat that an answer listed: "How many
    people does Gannet carry?". The model often asked for the list again. None when it isn't as clear as that."""
    if not _ONLY_AN_ITEM.fullmatch(question.strip()):
        return None
    answers = ([*earlier_answers, last_answer] + [None] * len(history))[:len(history)] if len(earlier_answers) + 1 == len(history) else []
    turns = list(zip(history, answers, strict=False))[-HISTORY_TURNS:]
    for i in reversed(range(len(turns))):
        text = turns[i][1] or ""
        items = [name for name, _ in answer_items(text)] or sentence_items(_plain(_strip(text)), pair=_THE_OTHER.search(question) is not None)
        if not items:
            continue
        asked = next((q for q, _ in reversed(turns[i + 1:]) if not _LEANS.match(q)), "")
        named = [n for n, item in enumerate(items) if item and re.search(rf"(?<!\w){re.escape(item)}(?!\w)", asked, re.I)]
        if _THE_OTHER.search(question):
            other = the_other(question, turns)
            meant = other[1] if other and other[0] == i else ""
        else:
            meant = (referred_item(question, text) or ("", ""))[1]
        if len(named) != 1 or not meant:
            return None
        return re.sub(rf"(?<!\w){re.escape(items[named[0]])}(?!\w)", lambda _: meant, asked, count=1, flags=re.I)
    return None


def the_other(question: str, turns: Sequence[tuple[str, str | None]]) -> tuple[int, str] | None:
    """(which turn, item) for "the other one": of the two things that an answer listed, the one that no later question named."""
    if not _THE_OTHER.search(question):
        return None
    for i in reversed(range(len(turns) - 1)):
        text = turns[i][1] or ""
        items = [name for name, _ in answer_items(text)] or sentence_items(_plain(_strip(text)), pair=True)
        if len(items) != 2 or not all(items):
            continue
        later = set(tokenize(" ".join(asked for asked, _ in turns[i + 1:])))
        named = [bool(words := set(tokenize(item)) - set(tokenize(items[1 - n]))) and words <= later for n, item in enumerate(items)]
        return (i, items[named.index(False)]) if sum(named) == 1 else None
    return None


def outline(answer: str, limit: int = ANSWER_CHARS) -> str:
    """An answer for the rewrite prompt. A list becomes its numbered items, each cut to an equal share of `limit`
    but never shorter than its name, so "the sixth one" and "the last one" can be found however long the
    answer is. Anything else becomes the start of the answer."""
    items = answer_items(answer)
    if not items:
        return shorten_answer(answer, limit)
    share = limit // len(items)
    lines: list[str] = []
    for number, (name, rest) in enumerate(items, 1):
        if MAX_ITEMS - 3 < number <= len(items) - 3:
            if lines[-1] != "…":
                lines.append("…")
            continue
        name = _cut(name, 80)
        room = share - len(name)
        lines.append(f"{number}. {name}" + (f": {_cut(rest, room)}" if rest and room > 20 else ""))
    return "\n".join(lines)


def shorten_answer(answer: str, limit: int = ANSWER_CHARS) -> str:
    """The start of an answer for the rewrite prompt: citations, code and markup removed, cut at a word."""
    return _cut(_plain(re.sub(r"^\s*(?:#+|>)\s*", "", _strip(answer), flags=re.M)), limit)


def _strip(answer: str) -> str:
    """The answer without code blocks and citations."""
    text = re.sub(r"```.*?```", " ", answer, flags=re.S)
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\*\*|`", "", text)).strip()  # keep the _ in names like load_dotenv


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def shorten_question(question: str) -> str:
    """An earlier question as a later prompt shows it: a pasted page of text would push out the passages."""
    return _cut(question.strip(), QUESTION_CHARS)


def clean_rewrite(reply: str, question: str) -> str:
    """The rewritten question from the model's reply, or the original question if the reply is unusable."""
    lines = [line for line in reply.strip().splitlines() if line.strip()]
    if not lines:
        return question
    text = _BULLET.sub("", _PREFIX.sub("", lines[0])).strip().strip("\"'`“”‘’*").strip()
    text = _PREFIX.sub("", text).strip()
    if not text or len(text.split()) > MAX_GROWTH * len(question.split()) + 12:
        return question
    if not keeps_question_words(question, text):
        return question
    return text


def keeps_question_words(question: str, rewrite: str) -> bool:
    """A rewrite may add words and replace pronouns and phrases that point at an earlier answer ("the third one you
    mentioned"), never drop or swap anything else the user typed: when the user switches topic
    ("...python-dotenv...?" after a question about orjson) the model sometimes swaps the new name for the old
    one, and searching for that would answer the wrong question."""
    kept = set(tokenize(rewrite))
    return all(token in kept for token in set(tokenize(_POINTERS.sub(" ", question))) - REFERENCE_WORDS)
