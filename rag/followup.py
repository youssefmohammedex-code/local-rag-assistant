"""Follow-up questions: rewrite the latest question so it can be searched on its own.

"Does it support HTTP/2?" after "What is httpcore?" retrieves nothing useful by itself, and pasting the
previous question in front of it breaks when the user switches topic. So, when there is a conversation,
the chat model rewrites the latest question into a standalone one, using the earlier questions only,
and is told to return a question that is already self-contained unchanged."""

from __future__ import annotations

import re

from rag.bm25 import tokenize

# Words that point back at the conversation: a rewrite replaces them ("it" and "its" are stopwords already).
# Ordinals and "last"/"former"/"latter" point at an item of the previous answer ("What does the last one do?").
REFERENCE_WORDS = frozenset(tokenize(
    "they them there these those one ones he she him her same above previous mentioned former latter last "
    "first second third fourth fifth sixth seventh eighth ninth tenth"))
HISTORY_TURNS = 3  # earlier questions shown to the model
ANSWER_CHARS = 600  # how much of the last answer the rewrite sees (~150 tokens: ~4 s on a laptop CPU)
MAX_GROWTH = 3  # a rewrite longer than this many times the question (plus 12 words) is rejected

PROMPT = """You rewrite questions from a conversation about documents so that they can be understood on their own.

Earlier questions, oldest first:
{history}

Latest question: {question}

Rewrite the latest question so it can be understood without the conversation:
- Replace words like "it", "its", "they" and "there" with what they refer to.
- Replace a reference to an item of the last answer, such as "the second one" or "the last one", with that \
item's name.
- If the latest question does not name the library, tool or document it is about, add the one the \
earlier questions are about.
- Add nothing else from the earlier questions, and keep the rest of the wording.
If the latest question already names what it is about, return it unchanged. Reply with the question only."""

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")  # the prompt lists earlier questions as "- ..."
_PREFIX = re.compile(r"^\s*(?:rewritten question|standalone question|question|rewrite|answer)\s*:\s*", re.I)


def rewrite_prompt(question: str, history: list[str], last_answer: str | None = None) -> str:
    shown = [h.strip() for h in history if h.strip()][-HISTORY_TURNS:]
    earlier = "\n".join(f"- {h}" for h in shown)
    answer = shorten_answer(last_answer or "")
    if answer:
        earlier += f"\n\nAnswer to the last of them (shortened):\n{answer}"
    return PROMPT.format(history=earlier, question=question.strip())


def shorten_answer(answer: str, limit: int = ANSWER_CHARS) -> str:
    """The start of an answer for the rewrite prompt: citations, code and markup removed, cut at a word."""
    text = re.sub(r"```.*?```", " ", answer, flags=re.S)
    text = re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", text)
    text = re.sub(r"\*\*|`|^\s*(?:#+|>)\s*", "", text, flags=re.M)  # keep the _ in names like load_dotenv
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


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
    """A rewrite may add words and replace pronouns, never drop or swap what the user typed: when the user
    switches topic ("...python-dotenv...?" after a question about orjson) the model sometimes swaps the new
    name for the old one, and searching for that would answer the wrong question."""
    kept = set(tokenize(rewrite))
    return all(token in kept for token in set(tokenize(question)) - REFERENCE_WORDS)
