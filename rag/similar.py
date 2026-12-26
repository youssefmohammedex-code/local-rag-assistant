"""Documents of one kind in one folder: the manuals of the Brio 2 and the Brio 5, the plans "Solo" and "Team".

Their passages read almost the same, and the model takes a fact of one for the other: asked how to clean the milk frother of the Brio 2,
which has none, it described that of the Brio 5. Such documents have the same title but for a word or a number, and the same
headings. When the question names one of them, the passages of the others are left out (docs/EVALUATION.md, "Similar documents")."""

from __future__ import annotations

import itertools
import re
from dataclasses import replace

from rag.bm25 import tokenize
from rag.loaders import pretty_source
from rag.store import Hit, VectorStore
from rag.versions import MIN_SHARED, _opening, same_document

MIN_SAME_TITLE = 0.5  # share of the longer title's words that both have, in the same places
MAX_TITLE_WORDS = 10  # a longer first line is a sentence, not a title
# Words of titles that say what kind of text it is, not what it is about.
KIND_WORDS = frozenset(w for word in (
    "agreement agreements appendix article changelog chapter club condition conditions contract contracts copy description details "
    "document documentation documents draft edition everything facts faq file files form general guide guideline guidelines handbook help "
    "how index info information instructions introduction letter list manual member members note notes office overview page part plan "
    "policy policies procedure project questions readme reference regulations report rule rules section service services summary system "
    "team terms text tool tools tutorial use user using version what work year").split() for w in tokenize(word))
MIN_SAME_HEADINGS = 0.5  # share of the headings of the document with fewer, two at least
# The question may be about the others too, without naming them.
_COMPARES = re.compile(r"\b(?:others?|another|both|than|versus|vs|compar\w*|differ\w*|similar|same|instead|unlike|alternatives?|else|which (?:one|of)|"
                       r"(?:is|are) there (?:a|an|any|one)|better|rather)\b", re.I)
_IN_COMMON = re.compile(r"\b(?:in common|similarit\w+|alike|shared?|the same (?:about|for|in|on))\b", re.I)


def _title_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def own_name(store: VectorStore, a: str, b: str) -> tuple[list[str], list[str]] | None:
    """The words of the titles of two similar documents, the same number of them and different in one run: ("brio 2", "brio 5"), each
    with the word before it, or after it when it comes first. None when they aren't two of one kind."""
    one, two = (_title_words(_opening(store, s)[0]) for s in (a, b))
    if one == two or max(len(one), len(two)) > MAX_TITLE_WORDS:  # "User manual" twice: the file names may tell them apart
        one, two = (_title_words(pretty_source(s)) for s in (a, b))
    if len(one) != len(two) or one == two:
        return None
    places = [i for i, (x, y) in enumerate(zip(one, two, strict=True)) if x != y]
    if places[-1] - places[0] + 1 != len(places) or len(one) - len(places) < MIN_SAME_TITLE * len(one):
        return None
    if all((own := set(tokenize(" ".join(words[i] for i in places)))) and own <= KIND_WORDS for words in (one, two)):  # "gym rules" and "gym terms"
        return None
    start, end = places[0], places[-1] + 1
    start, end = (start - 1, end) if start else (start, end + 1)
    return one[start:end], two[start:end]


def _headings(store: VectorStore, source: str) -> set[str]:
    return {section.split(" > ")[-1].lower() for _, section in store.outline(source) if " > " in section}


def built_alike(store: VectorStore, a: str, b: str) -> bool:
    """The same headings or mostly the same words: two manuals, not two topics such as "Git branching" and "Git rebasing"."""
    one, two = _headings(store, a), _headings(store, b)
    if len(one & two) >= max(2, MIN_SAME_HEADINGS * min(len(one), len(two))):
        return True
    words = store.words(a), store.words(b)
    return len(words[0] & words[1]) >= MIN_SHARED * len(words[0] | words[1])


def _said(text: str, name: list[str]) -> str:
    """The name as the text has it, its words next to each other, or "": "Brio 2", "Brio-2", "the BRIO 2's tank", but not "Brio 25"."""
    found = re.search(r"(?<![^\W_])" + r"[\W_]*".join(map(re.escape, name)) + r"(?![^\W_])", text, re.I)
    return found.group() if found else ""


def _whole_name(question: str, name: str, title: list[str]) -> str:
    """The name with the words of the title that stand before it in the question: "Oak Road 7" for "Road 7"."""
    before = re.split(r"\s+", question[:question.index(name)].rstrip())
    while before and before[-1].lower() in title:
        name = f"{before.pop()} {name}"
    return name


def others_of_its_kind(question: str, hits: list[Hit], store: VectorStore) -> dict[str, str]:
    """The documents like the one that the question names, each with that name: {"brio-5.md": "Brio 2"}. Empty when it names none or
    several, or when it compares. Without documents that mention the one named."""
    sources = list(dict.fromkeys(h.source for h in hits))
    if len(sources) < 2 or _COMPARES.search(question):
        return {}
    asked = set(_title_words(question))
    left_out: dict[str, str] = {}
    for named in sources:
        for other in sources:
            names = own_name(store, named, other) if other != named and other not in left_out else None
            if not names or not (name := _said(question, names[0])) or asked & (set(names[1]) - set(names[0])):
                continue
            if not built_alike(store, named, other):
                continue
            text = " ".join(text for _, _, text in store.texts_by_section(other))
            if not _said(text, names[0]) and not same_document(store, named, other):  # versions: see rag.versions
                left_out[other] = _whole_name(question, name, _title_words(_opening(store, named)[0]))
    return left_out


def add_missing_sections(question: str, hits: list[Hit], store: VectorStore) -> list[Hit]:
    """The hits, those of a section that a similar document among them lacks with its name (`not_in`). The same list when there are none.
    Asked what they have in common, the model named such a section for both whatever the prompt said: it isn't shown then."""
    sources = list(dict.fromkeys(h.source for h in hits))
    lacking: dict[str, list[tuple[str, set[str]]]] = {}
    for a, b in itertools.combinations(sources, 2):
        if own_name(store, a, b) and built_alike(store, a, b) and not same_document(store, a, b):
            for one, other in ((a, b), (b, a)):
                lacking.setdefault(one, []).append((other, _headings(store, other)))
    if not lacking:
        return hits
    out = [replace(h, not_in=" or ".join(pretty_source(other) for other, have in lacking.get(h.source, []) if h.section.split(" > ")[-1].lower() not in have))
           if " > " in h.section else h for h in hits]
    return _without(out, [h for h in out if h.not_in]) if _IN_COMMON.search(question) else out


def _without(hits: list[Hit], gone: list[Hit]) -> list[Hit]:
    """The hits without some of them, and without their text where a short passage before them runs on into it."""
    lines = {(h.source, line.strip()) for h in gone for line in [h.section.split(" > ")[-1], *h.text.removeprefix(h.section).split("\n")] if re.search(r"\w", line)}
    return [replace(h, text="\n".join(line for line in h.text.split("\n") if (h.source, line.strip()) not in lines).rstrip())
            for h in hits if h not in gone]


def similar_block(hits: list[Hit]) -> str:
    """What the prompt says about the sections that only one of two similar documents has, or ""."""
    lines = dict.fromkeys(f"- {h.section.split(' > ')[-1]}: in {pretty_source(h.source)}, not in {h.not_in}"
                          for h in hits if h.not_in)
    if not lines:
        return ""
    return ("Some of these documents are about similar things. Do not say of one what only the other says. Sections that not all of them have:\n"
            + "\n".join(lines))
