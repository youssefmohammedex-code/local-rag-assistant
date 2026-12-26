"""Keep unrelated documents out of an answer about one of them. "At what times is the gym open?" was answered with the opening times of
a nursery, because the terms of the gym don't say and the nursery's passage came next. When the question names what a document is about
(a word of its title), passages of documents that never mention that word are left out.

Leaving out what scores far below the best passage was tried and dropped: in "What is the notice period, and may a child with a fever
come?" the document with the notice period scores as low as an unrelated one (docs/EVALUATION.md, "Unrelated documents")."""

from __future__ import annotations

import re

from rag.bm25 import tokenize
from rag.changes import _sentences
from rag.loaders import pretty_source
from rag.rerank import RerankUnavailable
from rag.store import Hit, VectorStore
from rag.versions import _opening, bare_title

MAX_NOTED = 2  # documents quoted below a refusal
MIN_SENTENCE_WORDS, MAX_QUOTE = 4, 300  # a shorter one is a heading
MAX_TITLE_WORDS = 10  # a longer first line is a sentence, not a title
# Words of titles that say what kind of text it is, not what it is about.
_KINDS = frozenset(w for word in (
    "agreement agreements appendix article changelog chapter club condition conditions contract contracts copy description details "
    "document documentation documents draft edition everything facts faq file files form general guide guideline guidelines handbook help "
    "how index info information instructions introduction letter list manual member members note notes office overview page part plan "
    "policy policies procedure project questions readme reference regulations report rule rules section service services summary system "
    "team terms text tool tools tutorial use user using version what work year").split() for w in tokenize(word))
# Between two topics of one question: each part has to name the subject, or the other topic may be in another document.
_PARTS = re.compile(r"[,;?]|\b(?:and|or|but|than|versus|vs|with|without|like|as|both|either|compared|instead|besides|unlike)\b", re.I)


def subject_words(store: VectorStore, source: str) -> frozenset[str]:
    """What a document is about: the words of its title, else of its file name."""
    title = _opening(store, source)[0]
    if len(title.split()) > MAX_TITLE_WORDS or "<" in title or "://" in title:  # a sentence, or the markup of a logo
        title = pretty_source(source)
    return frozenset(w for w in tokenize(" ".join(bare_title(title))) if len(w) > 2 and not w.isdigit()) - _KINDS


def _subjects(question: str, hits: list[Hit], store: VectorStore) -> frozenset[str]:
    """The words of the question that say what one of the hits' documents is about."""
    return frozenset().union(*(subject_words(store, s) for s in {h.source for h in hits})) & set(tokenize(question))


def about_subject(question: str, hits: list[Hit], store: VectorStore) -> list[Hit]:
    """The hits without those of unrelated documents. All of them when the question names no document's subject, or when it may have a
    second topic."""
    sources = list(dict.fromkeys(h.source for h in hits))
    if len(sources) < 2:
        return hits
    subjects = _subjects(question, hits, store)
    parts = [words for part in _PARTS.split(question) if (words := set(tokenize(part)))]
    if not subjects or not all(words & subjects for words in parts):
        return hits
    return [h for h in hits if subjects & store.words(h.source)]


def not_used_note(question: str, hits: list[Hit], kept: list[Hit], store: VectorStore) -> str:
    """What a refusal says about the passages left out of `hits`, or "": their closest sentence, word for word and with its document. A
    general document may hold the answer without naming the subject ("Complaints about any building go to room 12"), and the reader
    sees at once whether it does. Only passages that ranked above one that was kept, one per document."""
    ids = {h.id for h in kept}
    last = max((i for i, h in enumerate(hits) if h.id in ids), default=len(hits))
    close: dict[str, Hit] = {}
    for h in hits[:last]:
        if h.id not in ids:
            close.setdefault(h.source, h)
    quotes = [f"- *{pretty_source(h.source)}*: “{quote}”" for h in list(close.values())[:MAX_NOTED] if (quote := _closest_sentence(question, h, store))]
    if not quotes:
        return ""
    subjects = _subjects(question, hits, store)
    asked = " or ".join(dict.fromkeys(f"“{w}”" for w in re.findall(r"\w+", question) if subjects & set(tokenize(w))))
    return f"\n\nClose, but from documents that never mention {asked}:\n" + "\n".join(quotes)


def _closest_sentence(question: str, hit: Hit, store: VectorStore) -> str:
    text = hit.text.removeprefix(hit.section)
    found = [s for s in _sentences(text) if len(s.split()) >= MIN_SENTENCE_WORDS and len(s) <= MAX_QUOTE]
    if not found:
        return ""
    if store.reranker:
        try:
            scores = store.reranker.score(question, found)
            return found[scores.index(max(scores))]
        except RerankUnavailable:
            pass
    asked = set(tokenize(question))
    return max(found, key=lambda s: len(asked & set(tokenize(s))))
