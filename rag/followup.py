"""Follow-up questions: rewrite the latest question so it can be searched on its own.

"Does it support HTTP/2?" after "What is httpcore?" retrieves nothing useful by itself, and pasting the
previous question in front of it breaks when the user switches topic. So, when there is a conversation,
the chat model rewrites the latest question into a standalone one, using the earlier questions only,
and is told to return a question that is already self-contained unchanged."""

from __future__ import annotations

import re

from rag.bm25 import tokenize

# Words that point back at the conversation: a rewrite replaces them ("it" and "its" are stopwords already).
REFERENCE_WORDS = frozenset("they them there these those one ones he she him her".split())
HISTORY_TURNS = 3  # earlier questions shown to the model
MAX_GROWTH = 3  # a rewrite longer than this many times the question (plus 12 words) is rejected

PROMPT = """You rewrite questions from a conversation about documents so that they can be understood on their own.

Earlier questions, oldest first:
{history}

Latest question: {question}

Rewrite the latest question so it can be understood without the earlier questions:
- Replace words like "it", "its", "they" and "there" with what they refer to.
- If the latest question does not name the library, tool or document it is about, add the one the \
earlier questions are about.
- Add nothing else from the earlier questions, and keep the rest of the wording.
If the latest question already names what it is about, return it unchanged. Reply with the question only."""

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")  # the prompt lists earlier questions as "- ..."
_PREFIX = re.compile(r"^\s*(?:rewritten question|standalone question|question|rewrite|answer)\s*:\s*", re.I)


def rewrite_prompt(question: str, history: list[str]) -> str:
    shown = [h.strip() for h in history if h.strip()][-HISTORY_TURNS:]
    return PROMPT.format(history="\n".join(f"- {h}" for h in shown), question=question.strip())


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
