"""Two versions of one document in the same folder ("handbook 2022", "handbook 2025"): which passage counts?

A document says from when it is on its first page, and a passage from page 7 doesn't show it: "hotels up to 110 euros" and "hotels up to
140 euros" look equally right to the model. Documents with the same title and mostly the same words are taken for versions of one
document; each one's own sentence about its date is shown to the model, and code compares the dates (docs/EVALUATION.md, "Two versions of
one document"). They may still be two documents that both count, such as two contracts, so the passages of all of them are shown, unless the
question says which one it means: "under the rules of 2019"."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from rag.bm25 import tokenize
from rag.loaders import pretty_source
from rag.store import Hit, VectorStore

# Share of the words of both documents that are in both. Versions of one document had 0.55 to 0.92, and the most alike of the
# different documents in the public test indexes 0.27.
MIN_SHARED = 0.45
OPENING_CHARS = 1500  # where a document says what it is
ENDING_CHARS = 400  # "Version 3, March 2025" in the last lines
MAX_LINE = 200

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
_MONTH = r"(jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)(?:[a-z]*\.?)"
_YEAR = r"((?:19|20)\d\d)"
_DATES = (  # each with the order of its groups
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH},? {_YEAR}\b", re.I), "dmy"),
    (re.compile(rf"\b{_MONTH} (\d{{1,2}})(?:st|nd|rd|th)?,? {_YEAR}\b", re.I), "mdy"),
    (re.compile(rf"\b{_MONTH},? {_YEAR}\b", re.I), "my"),
    (re.compile(rf"\b{_YEAR}-(\d\d)-(\d\d)\b"), "ynd"),
    (re.compile(rf"\b(\d{{1,2}})\.(\d{{1,2}})\.{_YEAR}\b"), "dny"),
    (re.compile(rf"\b\d{{1,2}}/\d{{1,2}}/{_YEAR}\b"), "y"),  # day and month are swapped in some countries
    (re.compile(rf"(?<![\d.,/-]){_YEAR}(?![\d/-]|[.,]\d)"), "y"),
)
_NUMBER = re.compile(r"\b(?:version|edition|revision|rev|v)\.? ?(\d+(?:\.\d+)*)\b", re.I)
# Words of a sentence that dates its own document, and of one that says what became of another one.
_DATED = re.compile(r"\b(?:valid|effective|in force|appl(?:y|ies)|edition|version|revision|revised|updated?|changed|adopted|approved|issued|"
                    r"published|signed|dated?|status|as of|since|starting|last (?:change|modified))\b", re.I)
_REPLACES = re.compile(r"\b(?:replac(?:es|ed)|supersed(?:es|ed)|no longer (?:valid|appl(?:y|ies)|in force)|out ?dated|obsolete|withdrawn)\b", re.I)
_VERSION_WORDS = {"new", "old", "newer", "older", "current", "draft", "final", "copy", "updated", "revised", "version", "edition", "revision", "rev",
                  "valid", "from", "of", "for", "the", "as", "v", *_MONTHS, *(m[:3] for m in _MONTHS)}


@dataclass(frozen=True)
class Version:
    line: str  # what the document says about its own date, in its own words, or ""
    date: tuple[int, ...] = ()  # (year, month, day) as far as it says
    number: tuple[int, ...] = ()  # of "Version 2.1"
    words: str = ""  # its date, or else its number, in its own words


def _first_date(text: str) -> tuple[tuple[int, ...], str]:
    """The first date in a text, as numbers and in its own words."""
    found = []
    for rank, (pattern, order) in enumerate(_DATES):
        if match := pattern.search(text):
            found.append((match.start(), rank, match, order))
    if not found:
        return (), ""
    _, _, match, order = min(found, key=lambda f: f[:2])
    part = dict(zip(order, match.groups(), strict=True))
    if "m" in part:
        part["n"] = str(1 + next(i for i, m in enumerate(_MONTHS) if m.startswith(part["m"].lower()[:3])))
    return tuple(int(part[p]) for p in "ynd" if p in part), match.group()


def first_date(text: str) -> tuple[int, ...]:
    return _first_date(text)[0]


def _number(text: str) -> tuple[int, ...]:
    match = _NUMBER.search(text)
    if not match or re.fullmatch(_YEAR, match.group(1)):
        return ()
    return tuple(map(int, match.group(1).split(".")))


def _sentences(text: str) -> list[str]:
    return [s.strip(" |*_#>-") for line in text.split("\n") for s in re.split(r"(?<=[^\d\s][.!?])\s+(?=[A-Z])|(?<=\d{4}[.!?])\s+(?=[A-Z])", line) if s.strip(" |*_#>-")]


def read_version(title: str, opening: str, ending: str = "", name: str = "") -> Version:
    """What a document says about its own date: a sentence of its first or last lines, else its title, else its file name."""
    said = [s for s in _sentences(opening) + _sentences(ending) if len(s) <= MAX_LINE]
    dated = next((s for s in said if _DATED.search(s) and (first_date(s) or _number(s)) and not _REPLACES.match(s)), "")
    if not dated:  # a line with nothing but a date under the title
        dated = next((s for s in said[:4] if first_date(s) and len(s) <= 20), "")
    if not dated and (first_date(title) or _number(title)):
        dated = title
    other = next((s for s in said if s != dated and _REPLACES.search(s) and re.search(r"\b(?:all|earlier|previous|older|version|edition|(?:19|20)\d\d)\b", s, re.I)), "")
    # "The rules of 2019 no longer apply" dates another document. The date of this one comes before it: "from 1 March 2025. It replaces ..."
    replaces = _REPLACES.search(dated)
    own = dated[:replaces.start()] if replaces and first_date(dated[:replaces.start()]) else dated
    date, words = _first_date(own)
    if not date:
        date, words = _first_date(re.sub(r"[_-]+", " ", name))
    number = _NUMBER.search(own)
    return Version(" ".join(s for s in (dated, other) if s), date, _number(own), words or (number.group() if number else ""))


def newest(versions: dict[str, Version]) -> str | None:
    """The source with the latest date (or version number, when no dates tell them apart). None when they don't say."""
    def later(a: tuple[int, ...], b: tuple[int, ...]) -> bool:  # as far as both say: 2025 is not known to be before March 2025
        both = min(len(a), len(b))
        return a[:both] > b[:both]

    for source, version in versions.items():
        if all(later(version.date, other.date) for name, other in versions.items() if name != source):
            return source
    for source, version in versions.items():
        if all(later(version.number, other.number) for name, other in versions.items() if name != source):
            return source
    return None


def bare_title(title: str) -> frozenset[str]:
    """The words of a title without dates and version words: "Travel policy 2023 (draft)" is about "travel policy". Other numbers stay,
    because "Brio 2" and "Brio 5" are two machines."""
    text = _NUMBER.sub(" ", title)
    for pattern, _ in _DATES:
        text = pattern.sub(" ", text)
    return frozenset(re.findall(r"\w+", text.lower())) - _VERSION_WORDS


def _opening(store: VectorStore, source: str) -> tuple[str, str, str]:
    """(title, first lines, last lines)"""
    outline = store.outline(source)
    ids = [chunk_id for chunk_id, _ in outline]
    texts = dict(zip(*store._documents(list(dict.fromkeys([*ids[:2], ids[-1]]))), strict=True))
    first = texts[ids[0]]
    section = outline[0][1]
    title = section.split(" > ")[0] or next((line.strip() for line in first.split("\n") if line.strip()), "")
    opening = "\n".join(texts[i].removeprefix(dict(outline)[i]) if dict(outline)[i] else texts[i] for i in ids[:2])
    return title, opening[:OPENING_CHARS], texts[ids[-1]][-ENDING_CHARS:]


def same_document(store: VectorStore, a: str, b: str) -> bool:
    one, two = store.words(a), store.words(b)
    if len(one & two) < MIN_SHARED * len(one | two) or not one:
        return False
    return bare_title(_opening(store, a)[0]) == bare_title(_opening(store, b)[0])


def names_one(question: str, sources: list[str], store: VectorStore) -> bool:
    """Does the question name something that not all of these documents mention ("the flat at Oak Road")? They are then about different
    things, and the date doesn't tell which one is meant. Only names count: "Can waste be burned?" may share its verb with the old rules alone."""
    names = {w for name in re.findall(r"(?<=[\w,;:] )[A-Z][\w-]+", question)
             if name.lower() not in _VERSION_WORDS for w in tokenize(name)}
    return any(0 < sum(n in store.words(s) for s in sources) < len(sources) for n in names)


def add_versions(question: str, hits: list[Hit], store: VectorStore) -> list[Hit]:
    """The hits, those from versions of one document with what it says about its date (`version`) and whether it is the newest of
    them (`edition`). The same list when there are none."""
    # Only the document of the best passage: others found with it may have versions too, but the question isn't about them.
    sources = list(dict.fromkeys(h.source for h in hits))
    found = [s for s in sources if s == sources[0] or same_document(store, sources[0], s)]
    if len(found) < 2:
        return hits
    versions = {source: read_version(*_opening(store, source), pretty_source(source)) for source in found}
    latest = newest(versions)
    different = names_one(question, found, store)
    out = []
    for h in hits:
        if h.source in versions:
            edition = "separate" if different else "unknown" if latest is None else "newest" if h.source == latest else "older"
            h = replace(h, version=versions[h.source].line or "no date in its first lines", edition=edition)
        out.append(h)
    return out


_OLDER = re.compile(r"\b(?:old|older|oldest|previous|former|earlier|outdated) (?:version|edition|one|document|rules?|handbook|policy|terms|contract|agreement)\b", re.I)


def version_asked(question: str, versions: dict[str, Version]) -> str | None:
    """The version that a question names: by a year ("the rules of 2019", "in 2023": the last one from before then), or as the older
    of two. None when it names none, or when two versions are from that year."""
    asked = first_date(question)
    if not asked:
        return next((s for s in versions if s != newest(versions)), None) if len(versions) == 2 and newest(versions) and _OLDER.search(question) else None
    if not all(v.date for v in versions.values()):
        return None
    before = {s: v for s, v in versions.items() if v.date[:len(asked)] <= asked[:len(v.date)]}
    return newest(before) if before else None


def _read(hits: list[Hit]) -> dict[str, Version]:
    return {h.source: read_version("", h.version, name=pretty_source(h.source)) for h in hits if h.edition}


def only_version_asked(question: str, hits: list[Hit]) -> str | None:
    """The one version whose passages answer the question, because it says so ("under the rules of 2019")."""
    versions = _read(hits)
    if len(versions) < 2 or any(h.edition == "separate" for h in hits):
        return None
    return version_asked(question, versions)


def versions_block(question: str, hits: list[Hit]) -> str:
    """What the prompt says about the versions among the passages, or ""."""
    shown = {h.source: h for h in hits if h.edition}
    if len(shown) < 2:
        return ""
    if asked := only_version_asked(question, hits):  # the prompt leaves out the passages of the others (rag.prompts)
        return f'The question is about one version of a document. The passages from {pretty_source(asked)} are that version: "{shown[asked].version}"'
    versions = _read(hits)
    order = sorted(shown, key=lambda source: shown[source].edition != "newest")
    listed = "\n".join(f'- {pretty_source(s)}: "{shown[s].version}"' + (f" ({shown[s].edition})" if shown[s].edition in ("newest", "older") else "") for s in order)
    start = f"These documents have the same title and look like versions of one document. What each says about itself:\n{listed}\n"
    if any(h.edition == "separate" for h in shown.values()):
        return start + "Answer from the one that is about what the question names."
    if shown[order[0]].edition != "newest":
        each = " ".join(f'According to {pretty_source(s)}, <its answer> [id].' for s in order)
        return start + (f'If their answers to the question differ, write it like this: "{each} The documents do not show which one is current." If their answers '
                        "are the same, answer once and do not mention versions.")
    first, second = (versions[s].words or pretty_source(s) for s in order[:2])
    return start + (f'If their answers to the question differ, write it like this: "<answer of {pretty_source(order[0])}> [id], according to the newest version '
                    f'({first}). The older version ({second}) says <its answer> [id]." If their answers are the same, answer once and do not mention versions. '
                    "If the question is about both documents, answer for each.")


# A list can't be written from two versions at once: their sections have the same headings. It follows one of them, and code says
# below it where the others differ. Not for a question about the versions themselves ("list all differences between 2022 and 2025").
_ABOUT_VERSIONS = re.compile(r"\b(?:both|compar\w*|differ\w*|chang\w*|versions|editions|between|(?:each|every|all) (?:version|edition|document|file|year)s?)\b", re.I)
OTHER_VERSIONS_HEADING = "Other versions of this document"


@dataclass(frozen=True)
class ListedVersion:
    """The version that the answer to a list question follows."""
    source: str
    versions: dict[str, Version]  # of all of them
    newest: str | None

    def edition(self) -> str:
        return "unknown" if self.newest is None else "newest" if self.source == self.newest else "older"


def versions_found(question: str, hits: list[Hit], store: VectorStore) -> dict[str, Version] | None:
    """All versions of the best passage's document that the hits come from. None when there is one only, or when they are about
    different things."""
    marked = {h.source: h for h in add_versions(question, hits, store) if h.edition} if hits else {}
    if len(marked) < 2 or any(h.edition == "separate" for h in marked.values()):
        return None
    return {source: read_version(*_opening(store, source), pretty_source(source)) for source in marked}


def version_to_list(question: str, hits: list[Hit], store: VectorStore) -> ListedVersion | None:
    """The version of the best passage's document to answer a list question from: the one it names, else the newest, else (they don't
    say) that of the best passage. None when there is one version only, or when they are about different things."""
    if _ABOUT_VERSIONS.search(question) or not (versions := versions_found(question, hits, store)):
        return None
    latest = newest(versions)
    return ListedVersion(version_asked(question, versions) or latest or hits[0].source, versions, latest)


def _parts(store: VectorStore, source: str) -> dict[str, str]:
    """The sections of a document without its title: {"Hotels and meals": its text}"""
    paths = list(dict.fromkeys(section for _, section in store.outline(source) if section))
    title = paths[0].split(" > ")[0] if paths else ""
    alone = all(p.split(" > ")[0] == title for p in paths)
    return {path.removeprefix(f"{title} > ") if alone else path: " ".join(" ".join(text for _, text in store.section_texts(source, path)).split())
            for path in paths if not (alone and path == title)}


def other_versions_note(listed: ListedVersion, sections: list[str], store: VectorStore) -> str:
    """The closing section of a list answer: which version it follows, and which of its parts (`sections`, paths in that document)
    the other versions word differently, lack, or have besides."""
    def called(source: str) -> str:
        words = listed.versions[source].words
        return f"{pretty_source(source)} ({words})" if words else pretty_source(source)

    own = _parts(store, listed.source)
    used = [part for part in own if any(s == part or s.endswith(f" > {part}") for s in sections)]
    lines = [f"This list follows {called(listed.source)}" + {"newest": ", the newest version.", "older": ", an older version.",
                                                              "unknown": ". The documents do not show which version is current."}[listed.edition()]]
    for source in listed.versions:
        if source == listed.source:
            continue
        theirs = _parts(store, source)
        found = [("says something else about", [p for p in used if p in theirs and theirs[p] != own[p]]),
                 ("does not have", [p for p in used if p not in theirs]), ("also has", [p for p in theirs if p not in own])]
        said = [f"{verb}: {'; '.join(p.split(' > ')[-1] for p in parts)}" for verb, parts in found if parts]
        lines.append(f"- {called(source)} " + (". It ".join(said) + "." if said else "says the same." if own else "may say something else."))
    return f"\n\n### {OTHER_VERSIONS_HEADING}\n" + "\n".join(lines)
