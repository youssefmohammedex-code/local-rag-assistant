"""A second search when the first answer is "I don't know": people ask in other words than the documents use ("follow a
301" for "handle redirects"), and then the search can miss the passage that answers. The model guesses the words a manual
would use, the search runs again with them, and the question is answered from passages it hasn't seen. It runs only after
a refusal, so it can't change an answer that was given. Measurements: docs/EVALUATION.md, "A second search"."""

from __future__ import annotations

import re

SECOND_SEARCH_PASSAGES = 6  # in the development questions the right passage was among the first 3 new ones
SECOND_SEARCH_POOL = 20  # results of the second search the new passages are taken from

_REFUSAL = re.compile(r"\W*I don['\u2019]t know based on the provided documents", re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    """Does the answer start with the refusal the system prompt asks for?"""
    return bool(_REFUSAL.match(answer))


def keywords_prompt(question: str) -> str:
    return (f"A user asks: {question}\n\nGive 8 to 12 search keywords for finding the answer in a technical manual or rule "
            "book: the technical terms, setting names and synonyms its authors would use instead of the user's words. "
            "Reply with the keywords only, separated by spaces.")
