"""What changed between two versions of a document: "List all differences between the handbooks of 2022 and 2025", "Has the notice
period changed?" Asked this, the model said it didn't know, or named one of ten differences. Comparing two texts needs no model: the
answer is put together by code, from the sentences that differ, in the documents' own words (docs/EVALUATION.md, "Two versions of one
document"). Whether two documents are versions of each other is decided in rag.versions."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from rag.citations import all_forms, content_words, word_forms
from rag.loaders import pretty_source
from rag.store import Hit, VectorStore
from rag.versions import _YEAR, Version, _first_date, bare_title, newest, version_asked, versions_found

# "What changed?", "Has the notice period changed?", "How did the rules change?", "List all changes since 2020", "What is new?"
_CHANGED = re.compile(r"\bwhat(?:'s)?\s+(?:[\w-]+\s+){0,6}(?<!\bbe )chang(?:ed|ing)\b|\bwhat\s+did\b[^.?!]*\bchange\b|\bwhich\b[^.?!]*(?<!\bbe )\bchanged\b"
                      r"|\b(?:has|have|had|did)\s+(?!(?:i|we|you|if)\b)(?:[\w'-]+\s+){1,12}(?<!\bbe )changed?\b(?!\s+(?:my|your|their|a)\b)"
                      # "Has the ferry become more expensive?", "Did the rent go up?"
                      r"|\b(?:has|have|had|did)\s+(?!(?:i|we|you|if)\b)(?:[\w'-]+\s+){1,8}(?:become|(?:go|gone|went)\s+(?:up|down)|increased?|decreased?|rise|risen|fall|fallen|"
                      r"drop(?:ped)?|been\s+(?:raised|lowered|reduced|extended|shortened|added|removed|replaced))\b"
                      r"|\b(?:list|show|give|what|which)\b[^.?!]*\bchanges\s+(?:to|in|of|between|since|from|for)\b"
                      r"|\bwhat(?:'s| is| are)\s+(?:the\s+)?new\s+(?:in|about|for|since)\b", re.I)
# These also compare two things inside one document ("the difference between a monthly and a yearly contract"), so versions must be named.
_DIFFERS = re.compile(r"\b(?:differences?|different(?:ly)?|differs?|compared?|comparison)\b", re.I)
_VERSIONS = re.compile(rf"\b(?:versions?|editions?|old|older|new|newer|newest|latest|previous|former|earlier|current|{_YEAR})\b", re.I)
_CONDITION = re.compile(r"\b(?:if|when|how (?:do|can|to|should)|why|who)\b", re.I)
# Words of such a question that don't say which part it is about.
_NO_TOPIC = set("list show tell give all any every difference differences different differently differ differs compare compared comparison change changes changed "
                "changing new newer newest old older oldest latest previous former earlier current recent version versions edition editions document documents file files "
                "text wording rule rules part parts section sections thing things anything something everything nothing still allowed two both between since from now "
                "then main important exactly there been year years last first time happened update updated updates become go gone went increase increased decrease decreased rise risen fall fallen drop dropped raised lowered reduced extended shortened added removed replaced more less higher lower "
                "please summary summarize overview point points".split())
_SENTENCE_END = re.compile(r"(?:(?<=[^\d\s][.!?])|(?<=\d\d[.!?]))\s+(?=[A-Z\"“(])")  # "before 9:30. A note", but not "1. The"
MAX_PARTS = 15  # shown with their sentences; the others are named
MAX_PAIRS = 6  # changes shown for one part
MAX_QUOTE = 400


@dataclass(frozen=True)
class Change:
    part: str  # the section's heading
    old: tuple[str, ...]  # its sentences in the older document
    new: tuple[str, ...]
    old_path: str = ""
    new_path: str = ""


def asks_what_changed(question: str) -> bool:
    if _CHANGED.search(question):
        return not _CONDITION.search(question)
    return bool(_DIFFERS.search(question) and _VERSIONS.search(question))


def versions_compared(question: str, versions: dict[str, Version]) -> tuple[str, str]:
    """(older, newer): the two that a question names by date, else the newest one and the one named or the last before it."""
    rest, named = question, []
    while words := _first_date(rest)[1]:
        source = version_asked(words, versions)
        if source and source not in named:
            named.append(source)
        rest = rest[rest.index(words) + len(words):]
    latest = newest(versions)
    if len(named) < 2:
        other = named[0] if named else latest
        if other is None or other == latest:
            before = {s: v for s, v in versions.items() if s != latest}
            pair = [newest(before) or next(iter(before)), latest] if latest else list(versions)[:2]
        else:
            pair = [other, latest or next(s for s in versions if s != other)]
    else:
        pair = named[:2]
    one, two = str(pair[0]), str(pair[1])
    return (two, one) if newest({one: versions[one], two: versions[two]}) == one else (one, two)


def _sentences(text: str) -> list[str]:
    return [s.strip(" |*_#>-") for line in text.split("\n") for s in _SENTENCE_END.split(line) if s.strip(" |*_#>-")]


def _parts(store: VectorStore, source: str, version: Version) -> dict[str, tuple[str, list[str]]]:
    """{heading path without the title: (whole path, sentences)}, without the sentence that dates the document"""
    parts: dict[str, tuple[str, list[str]]] = {}
    texts = store.texts_by_section(source)
    title = next((section.split(" > ")[0] for section, _, _ in texts if section), "")
    alone = all(section.split(" > ")[0] == title for section, _, _ in texts if section)
    for section, _, text in texts:
        name = "" if alone and section == title else section.removeprefix(f"{title} > ") if alone else section
        said = [" ".join(s.split()) for s in _sentences(text)]
        parts.setdefault(name, (section, []))[1].extend(s for s in said if s and s not in version.line)
    return parts


def find_changes(old: dict[str, tuple[str, list[str]]], new: dict[str, tuple[str, list[str]]]) -> list[Change]:
    """In the order of the newer document; what only the older one has comes last."""
    gone = [name for name in old if name not in new]
    renamed = {}
    for name in new:
        if name not in old and new[name][1]:
            shared = {g: len(set(old[g][1]) & set(new[name][1])) for g in gone}
            best = max(shared, key=lambda g: shared[g], default=None)
            if best is not None and 2 * shared[best] >= min(len(old[best][1]), len(new[name][1])) > 0:
                renamed[name] = best
                gone.remove(best)
    out = []
    for name, (path, sentences) in new.items():
        before = renamed.get(name, name)
        heading = name.split(" > ")[-1] or "Introduction"
        if before not in old:
            out.append(Change(heading, (), tuple(sentences), "", path))
            continue
        if before != name:
            heading = f"{heading} (before: {before.split(' > ')[-1]})"
        was_path, was = old[before]
        blocks = [(tuple(was[a:b]), tuple(sentences[c:d])) for tag, a, b, c, d in SequenceMatcher(None, was, sentences, autojunk=False).get_opcodes() if tag != "equal"]
        # A sentence that only moved within its part is no change.
        blocks = [(tuple(s for s in a if s not in sentences), tuple(s for s in b if s not in was)) for a, b in blocks]
        out += [Change(heading, a, b, was_path, path) for a, b in blocks]
    out += [Change(name.split(" > ")[-1] or "Introduction", tuple(old[name][1]), (), old[name][0], "") for name in gone]
    return [c for c in out if c.old or c.new]


def topic(question: str, titles: list[str]) -> set[str]:
    """The words of a question that say which part of the document it is about: "sick", "leave"."""
    known = all_forms(_NO_TOPIC | {w for t in titles for w in bare_title(t)})
    return {w for w in content_words(question) if not w[0].isdigit() and not word_forms(w) & known and not _first_date(f"{w} 2020")[1].startswith(w)}


def _score(words: set[str], text: str) -> int:
    have = all_forms(content_words(text))
    return sum(bool(word_forms(w) & have) for w in words)


def _quote(sentences: tuple[str, ...]) -> str:
    text = " ".join(sentences)
    return f"“{text if len(text) <= MAX_QUOTE else text[:MAX_QUOTE].rsplit(' ', 1)[0] + ' …'}”"


def compare_versions(question: str, hits: list[Hit], store: VectorStore) -> tuple[str, list[Hit]] | None:
    """(the answer, the passages it cites) for a question about what changed. None when it asks something else, or when the best
    passage's document has no other version."""
    if not asks_what_changed(question) or not (versions := versions_found(question, hits, store)):
        return None
    older, newer = versions_compared(question, versions)
    old, new = _parts(store, older, versions[older]), _parts(store, newer, versions[newer])
    changes = find_changes(old, new)
    known = newest({older: versions[older], newer: versions[newer]}) is not None

    def called(source: str) -> str:
        return versions[source].words if known and versions[source].words else pretty_source(source)

    titles = [next((path.split(" > ")[0] for path, _ in parts.values() if path), "") for parts in (old, new)]
    about = topic(question, titles)
    scores = [_score(about, " ".join((c.part, *c.old, *c.new))) for c in changes]
    best = max(scores, default=0)
    same = [(name, s) for name in new if name in old for s in new[name][1] if s in old[name][1]]
    kept = max((_score(about, s) for _, s in same), default=0)
    in_words = max((_score(about, " ".join((*c.old, *c.new))) for c in changes), default=0)
    unchanged = [(name, s) for name, s in same if kept and _score(about, s) == kept] if best == 0 or (kept >= 2 and (kept > best or kept == best == in_words)) else []
    unchanged = ([u for u in unchanged if u[0]] or unchanged)[:2]  # an introduction names every subject
    shown = [c for c, score in zip(changes, scores, strict=True) if score == best] if best else [] if unchanged else changes

    passages: list[tuple[str, str]] = []  # (chunk id, source)
    chunks = {source: store.outline(source) for source in (older, newer)}
    texts = {source: dict(zip(*store._documents([i for i, _ in chunks[source]]), strict=True)) for source in chunks}

    def cite(source: str, path: str, sentence: str) -> str:
        ids = [i for i, section in chunks[source] if section == path]
        found = next((i for i in ids if sentence in " ".join(re.sub(r"[|*_#>]", " ", texts[source][i]).split()) or sentence in " ".join(texts[source][i].split())), ids[0])
        if (found, source) not in passages:
            passages.append((found, source))
        return f"[{passages.index((found, source)) + 1}]"

    names = f"{pretty_source(older)}" + (f" ({called(older)})" if called(older) != pretty_source(older) else "") + \
        f" and {pretty_source(newer)}" + (f" ({called(newer)})" if called(newer) != pretty_source(newer) else "")
    if not changes:
        lines = [f"{names} say the same, sentence by sentence."]
    else:
        lines = [f"Compared sentence by sentence: {names}."]
    if about and not best and not unchanged:
        lines.append(f"\nNothing in them mentions: {', '.join(sorted(about))}. " + ("These are all the differences:" if changes else ""))
    for name, sentence in unchanged:
        lines.append(f"\nThis is the same in both: {_quote((sentence,))} {cite(newer, new[name][0], sentence)}")
    parts: dict[str, list[Change]] = {}
    for c in shown:
        parts.setdefault(c.part, []).append(c)
    for part, group in list(parts.items())[:MAX_PARTS]:
        lines.append(f"\n### {part}")
        for c in group[:MAX_PAIRS]:
            if c.old:
                lines.append(f"- **{called(older)}**{'' if c.new else ' only'}: {_quote(c.old)} {cite(older, c.old_path, c.old[0])}")
            if c.new:
                lines.append(f"- **{called(newer)}**{'' if c.old else ' only'}: {_quote(c.new)} {cite(newer, c.new_path, c.new[0])}")
        if len(group) > MAX_PAIRS:
            lines.append(f"- {len(group) - MAX_PAIRS} more change(s) in this part")
    if len(parts) > MAX_PARTS:
        lines.append(f"\nMore parts that differ: {'; '.join(list(parts)[MAX_PARTS:])}.")
    if others := [p for p in dict.fromkeys(c.part for c in changes) if p not in parts]:
        lines.append(f"\nOther parts that differ: {'; '.join(others)}.")
    if not passages:  # nothing differs: the first passage of each
        passages = [(chunks[source][0][0], source) for source in (older, newer)]
    found = {h.id: h for h in store.hits_for([i for i, _ in passages], question, via="version")}
    latest = newest(versions)
    return "\n".join(lines), [replace(found[i], version=versions[s].line or "no date in its first lines",
                                      edition="unknown" if latest is None else "newest" if s == latest else "older") for i, s in passages]
