"""What an answer says in the model's own words: sentences that cite nothing and that no passage backs, and sentences that cite a passage
which doesn't clearly say them.

The citation check (rag.citations) judges what is cited. Asked what a dog on the ferry costs, qwen2.5:7b cited five sentences, all of them
right, and added one without a citation: "the cost is included in the regular ticket price". No passage says so, but all that was said about
the answer was that its cited sentences match.

Whether such a sentence is true can't be told: a sound conclusion shares as few words with the passages as an invented one. That it names
no source can. So it is pointed out as just that, unless a passage backs it: 1-3 neighbouring lines hold nearly all of its words, or the
inference model (rag.entailment) reads them as saying it.

A citation has the same gap: the word check accepts a sentence when half of its words are in the passage, which finds wrong numbers but lets
"it can't cut acrylic, because the material, PVC, is not allowed [1]" pass. Such a sentence is not called wrong, as many are fair rewordings,
but it isn't called proven either. Measurements: docs/EVALUATION.md, "What the model adds of its own"."""

from __future__ import annotations

import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from typing import NamedTuple

from rag.citations import (
    _CITATION,
    _FENCE,
    _LONE_CITATION,
    _POINTER,
    _PREAMBLE,
    MIN_WORDS,
    CitationCheck,
    _is_code,
    _known,
    _units,
    all_forms,
    content_words,
)
from rag.deadlines import LEFT_OUT
from rag.second_search import _MORE, _SAYS_NOTHING, _says_nothing
from rag.sums import MARK

SAID = 0.9  # share of a sentence's words in 1-3 neighbouring lines of a passage that say it without a doubt
CITED = 0.75  # the same for a sentence that cites the passage: less is asked, as it doesn't hide where it comes from
ENTAILED = 0.7  # the inference model's probability that those lines say it

_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
# Where a sentence ends: the end of bold text and its citations may stand after the full stop
_END = re.compile(r"[.!?][*_\"”)]*((?:\s*\[\d+(?:\s*,\s*\d+)*\])*)\s+(?=[A-Z`*\"“])")
_OPENING = re.compile(r"^\W*(?:however|but|although|though|while)\b,?", re.IGNORECASE)
_NAMED = re.compile(r"\bpassages?\s+\d", re.IGNORECASE)  # "According to passage 1, ...": a source, in words

Entails = Callable[[list[tuple[str, str]]], list[float]]  # (passage text, sentence) pairs -> does the text say it?

Calculated = Callable[[str], AbstractSet[str]]  # a sentence -> its words that no passage has to hold (see check_citations)


class Sentence(NamedTuple):
    text: str
    line: int  # index in answer.split("\n")
    start: int
    end: int


def uncited(answer: str) -> list[Sentence]:
    """The sentences of `answer` that claim something and cite nothing. Not those in code, tables and headings, nor what introduces
    something ("Here are the steps:"), points somewhere or says that the documents don't say."""
    out = []
    in_code = covered = False  # covered: a cited line that ends with a colon speaks for the list below it
    lines = answer.split("\n")
    for number, line in enumerate(lines):
        if _FENCE.match(line):
            in_code = not in_code
            continue
        if in_code or not line.strip():
            continue
        if re.match(r"\s*(?:#|\||>)", line):
            covered = False
            continue
        item = _ITEM.match(line)
        if not item:
            covered = bool(_CITATION.search(line)) and _CITATION.sub("", line).rstrip(" *").endswith(":")
        if covered:
            continue
        following = next((other for other in lines[number + 1:] if other.strip()), "")
        start, stops = item.end() if item else 0, []
        for end in _END.finditer(line, start):
            stops.append((start, end.end(1)))
            start = end.end()
        stops.append((start, len(line.rstrip())))
        for n, (first, last) in enumerate(stops):
            text = line[first:last].partition(MARK)[0]
            if line.startswith(LEFT_OUT) or _CITATION.search(text) or (n == len(stops) - 1 and _LONE_CITATION.match(following)):
                continue
            if text.rstrip(" *").endswith(":") or _POINTER.fullmatch(text) or _NAMED.search(text) or _says_nothing(text):
                continue
            if len(content_words(_PREAMBLE.sub("", text))) >= MIN_WORDS:
                out.append(Sentence(text, number, first, last))
    return out


def closest(sentence: str, passages: list[list[tuple[str, set[str], set[str]]]], calculated: Calculated = lambda sentence: frozenset()) -> tuple[float, str]:
    """(share of the sentence's words, the text) of the 1-3 neighbouring lines that hold most of them. `passages`: `read` of each."""
    words = content_words(_PREAMBLE.sub("", sentence)) - calculated(sentence)
    if len(words) < MIN_WORDS and not any(map(_is_code, words)):  # the rest is counted or calculated right
        return 1.0, ""
    best, lines = 0.0, ""
    for units in passages:
        held = [{w for w in words if (w in own if _is_code(w) else _known(w, forms))} for _, own, forms in units]
        for size in (1, 2, 3):
            for i in range(len(units) - size + 1):
                share = len(set().union(*held[i:i + size])) / len(words)
                if share > best:
                    best, lines = share, "\n".join(text for text, _, _ in units[i:i + size])
    return best, lines


def read(passage: str) -> list[tuple[str, set[str], set[str]]]:
    """A passage's lines and sentences, each with its words and their forms."""
    return [(unit, words, all_forms(words)) for unit in _units(passage) for words in [content_words(unit)]]


def unsourced(answer: str, passages: list[str], entails: Entails | None = None, calculated: Calculated = lambda sentence: frozenset()) -> list[str]:
    """The sentences of `answer` that cite nothing and that no passage backs, in its order."""
    found = uncited(answer)
    if not found:
        return []
    units = [read(p) for p in passages]
    near = [(s.text, *closest(s.text, units, calculated)) for s in found]
    doubtful = [(lines, text) for text, share, lines in near if share < SAID]
    return [text for (_, text), ok in zip(doubtful, _entailed(doubtful, entails), strict=True) if not ok]


def _entailed(pairs: list[tuple[str, str]], entails: Entails | None) -> list[bool]:
    return [p >= ENTAILED for p in entails(pairs)] if entails and pairs else [False] * len(pairs)


def loosely_cited(checks: list[CitationCheck], passages: list[str], entails: Entails | None = None,
                  calculated: Calculated = lambda sentence: frozenset()) -> None:
    """Set `loose` on the supported checks whose cited passages don't clearly say the sentence."""
    units = {n: read(passages[n - 1]) for c in checks if c.status == "supported" for n in c.cited if 1 <= n <= len(passages)}
    near = [(c, *closest(c.claim, [units[n] for n in c.cited if n in units])) for c in checks if c.status == "supported"]
    doubtful = [(c, lines) for c, share, lines in near if share < CITED]
    for (c, _), ok in zip(doubtful, _entailed([(lines, c.claim) for c, lines in doubtful], entails), strict=True):
        c.loose = not ok
    for c in checks:  # the calculation is right, but whether it is the right one to do is for the reader to see
        c.loose = c.loose or c.status == "supported" and bool(content_words(c.claim) & calculated(c.claim))


def only_says_nothing(claim: str) -> bool:
    """"The passages do not say what a vaccination costs [1]": no passage can prove that, so there is nothing to compare. Not a sentence
    that says something else first ("Food is not allowed, but drinks are not mentioned")."""
    found = _SAYS_NOTHING.search(claim)
    return bool(found and _says_nothing(claim) and not _MORE.search(_OPENING.sub("", claim[:found.start()])))


def note(sentences: list[str]) -> str:
    """What to say about them, below an answer."""
    if len(sentences) == 1:
        return "One sentence names no source, and no passage clearly says it. The model may have concluded it or made it up."
    return f"{len(sentences)} sentences name no source, and no passage clearly says them. The model may have concluded them or made them up."
