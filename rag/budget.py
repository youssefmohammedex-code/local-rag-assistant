"""Keep a prompt inside the model's context window.

Ollama gives no error for a prompt that doesn't fit: it drops more than half of it, from the start, so the model loses
its instructions and the best passages and answers "I don't know" to a question whose passage was found. Ordinary text
fits easily (10 passages are about 3,000 of 8,192 tokens), but a table of numbers takes about one token per character,
four times as many as prose. Exact counts need the model's own tokenizer, so this is an estimate on the high side."""

from __future__ import annotations

import re

from rag.errors import QuestionTooLongError

ANSWER_ROOM = 1536  # tokens kept free for the answer; the estimate, about 10% high, leaves some 500 more
MIN_ANSWER = 2048  # the length limit is never set lower; the longest normal answer seen is about 1,700
QUESTION_SHARE = 0.25  # of the context window; a longer question leaves too little room for the passages

_PIECE = re.compile(r"(?P<word>[A-Za-z]+)|(?P<digit>[0-9])|(?P<space>\s+)|(?P<mark>[!-/:-@\[-`{-~]+)|(?P<other>[^\x00-\x7f]+)")


def estimate_tokens(text: str) -> int:
    """About how many tokens a chat model reads `text` as, rather too many than too few (docs/EVALUATION.md)."""
    total = 0.0
    for match in _PIECE.finditer(text):
        size = match.end() - match.start()
        kind = match.lastgroup
        if kind == "word":
            capitals = sum(c.isupper() for c in match.group()[1:])  # "PERMITS" and "aGVsbG8" are several tokens
            total += 1 + max(0, size - 7) / 3 + capitals * 0.3  # common words are one token, long ones several
        elif kind == "digit":
            total += 1
        elif kind == "space":
            total += 0 if match.group() == " " else 1
        elif kind == "mark":
            total += (size + 1) // 2
        else:
            total += size * 0.75
    return round(total)


def prompt_room(num_ctx: int) -> int:
    """Tokens a prompt may take."""
    return num_ctx - min(ANSWER_ROOM, num_ctx // 4)


def answer_limit(num_ctx: int, prompt_tokens: int, longest: int) -> int:
    """The length limit (num_predict) of an answer after a prompt of that size, at most `longest`."""
    return min(longest, max(num_ctx - prompt_tokens, min(MIN_ANSWER, num_ctx // 4)))


def question_too_long(question: str, num_ctx: int) -> bool:
    return estimate_tokens(question) > num_ctx * QUESTION_SHARE


def check_question(question: str, num_ctx: int) -> None:
    if question_too_long(question, num_ctx):
        words = round(num_ctx * QUESTION_SHARE * 0.7, -2)
        raise QuestionTooLongError(
            f"This question is too long to be read together with your documents. Shorten it to about {words:,.0f} words, "
            "or save the long text as a file, add it to your documents and ask about it.")
