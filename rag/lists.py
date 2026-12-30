"""Complete answers to "list every X" questions: find the section being listed, add a passage for each of
its sub-sections to the search results, let the model choose between two candidate lists, and give the
answer an outline to follow. Measurements behind each rule: docs/EVALUATION.md."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from rag.bm25 import STOPWORDS, identifiers, tokenize
from rag.loaders import pretty_source
from rag.store import Hit, children_in_outline
from rag.versions import ListedVersion, version_to_list

if TYPE_CHECKING:
    from rag.config import Settings
    from rag.store import VectorStore

# Words that ask for a whole list. "List" counts as a request ("List the ...", "give me a list of ...", "which
# releases does it list?"), not as a thing ("the list of changes", "the Dean's Honor List").
_LIST_QUESTION = re.compile(
    r"\b(all|every|each|enumerate|(complete|full) list of)\b"
    r"|(^|[.?!:;,]\s*|\b(please|you|to|and|then|just)\s+)list\b(?!\s+(is|was|has|of)\b)"
    r"|\b(give|show|tell|write|make)\b.*\blist of\b|\b(get|need|want|like) a (full |complete |short )?list of\b"
    r"|\b(do|does|did)\s+(?!(i|we|you)\b).*(?<!\ba )(?<!\bthe )\blist\s*\??\s*$", re.IGNORECASE)
# Not a list: "bars overlap each other", how to do one thing to all of something ("How do I make all cards equally
# high?", but "How do I see all the options?" asks for them), the one setting or place for it ("Which flag silences
# all output?"), why it happens, a condition ("... if every request fails?") or being the same everywhere.
_ALL = r"(?:[^.?!]|\.(?=\w))*?\b(?:all|each|every)\b"  # later in the same sentence; "st.grid" doesn't end one
_SHOWN = r"(?:see|view|list|show|display|find)\s+(?:all|each|every)\b"
_ONE = r"(?:setting|command|option|flag|parameter|argument|function|method|key)"
_NOT_A_LIST = re.compile(
    r"\b(each other|(each|every) time|(at|after|above) all|all the time|all right|all caps)\b"
    rf"|\bhow\s+(?:(?:do|can|could|should)\s+(?:i|we|you)|to)\s+(?!{_SHOWN})(?:{_ALL})+"
    rf"|\bwhere\s+(?:do|can|could|should)\s+(?:i|we|you)\s+(?!{_SHOWN})(?:{_ALL})+"
    rf"|\b(?:which|what)\s+{_ONE}\s+(?!(?:do|does|did|is|are|was|were|belongs?|goes|has)\b)(?:{_ALL})+"
    rf"|\b(?:way|{_ONE})\s+to\s+(?:{_ALL})+"
    rf"|(?:^|[.?!,]\s*)why\s+(?:do|does|did|is|are|was|were)\b(?:{_ALL})+"
    rf"|(?<!\bme )(?<!\bknow )\b(?:if|unless|until|once|while|when(?!\s+(?:do|does|did|is|are|was|were)\b))\b(?:{_ALL})+"
    r"|\bsame\b[^.?!]*\b(?:on|in|for|at|across)\s+(?:all|each|every)\b"
    # A rate: "How much can I spend on courses each year?", but not "How many were sold in each year?"
    r"|\bhow\s+(?:much|many|often|long)\b(?:(?!\b(?:all|each|every)\b)[^.?!])*(?<!\bin )\b(?:each|every)\s+"
    r"(?:second|minute|hour|day|night|morning|evening|week|weekend|month|quarter|season|year)\b", re.IGNORECASE)
# Nor is a yes/no question ("Does it work on all platforms?"), unless it asks to be shown the list ("Can you describe
# every module?", "Can I see all the options?", "Is there a list of the flags?").
_YES_NO = re.compile(
    r"(^|[.?!]\s+)(is|are|was|were|do|does|did|has|have|can|could|will|would|should|must|may)\s+"
    r"(?!you\b|(i|we)\s+(see|get|have|view)\b|there\b[^?!]*\blist\b)[^?!]*", re.IGNORECASE)
# Nor is one amount for all of them: "What do all pupils pay together?", "What do we pay for all the rooms?"
_ONE_AMOUNT = re.compile(
    r"\b(?:together|altogether|in\s+total|(?:come|add)s?\s+(?:up\s+)?to)\b|\b(?:pay|paid|costs?|spen[dt])\b[^.?!]*\bfor\s+all\b"
    r"|\bhow\s+much\b[^.?!]*\ball\b|\bdoes\s+all\s+(?:of\s+)?(?:the|this|that|my|our)\b[^.?!]*\bcost\b", re.IGNORECASE)  # "does all the food cost", not "do all the plans"
_SEVERAL = re.compile(r"\b(?:each|every|per|list|which|compare)\b", re.IGNORECASE)
# "By what date does every household get a visit?" asks for one date. "On which date was each release published?" for several.
_ONE_DATE = re.compile(r"^\W*(?:(?:by|until|from|on)\s+(?:when|(?:what|which)\s+(?:date|day))|what\s+is\s+the\s+(?:last|latest|first|earliest)\s+(?:date|day))\b(?!.*\beach\b)", re.IGNORECASE)
LIST_CANDIDATES = 20  # candidates whose sections (and their ancestors) are considered as "the list"
MIN_ITEM_CHARS = 350  # never trim a list item below this (heading + first lines)
MAX_NODE_CHILDREN = 60  # sub-headings included when describing a section for selection
NESTED_BY_WORDING = True  # chooser undecided between nested lists: the question's wording decides (nested_pick)


def is_list_question(question: str) -> bool:
    if _ONE_AMOUNT.search(question) and not _SEVERAL.search(question) or _ONE_DATE.search(question):
        return False
    return bool(_LIST_QUESTION.search(_NOT_A_LIST.sub(" ", _YES_NO.sub(" ", question))))


def names_code(name: str, code: str) -> bool:
    """True if a heading contains an exact code from the question as a whole code or a prefix of one:
    "2.14" matches "v2.14.4 (2026-10-08)" but not "v12.14" or "2.140"; "v2.14.0" does not match "v2.14.0b1".
    A link's address doesn't count: "[2.1.1](.../compare/2.1.0...2.1.1)" is release 2.1.1, not 2.1.0."""
    name = re.sub(r"\]\([^)]*\)", "]", name)
    return re.search(rf"(?<![0-9.]){re.escape(code)}(?![0-9a-z])", name.lower()) is not None


def filter_by_codes(kids: list, codes: set[str]) -> list:
    """Sub-sections named by a code in the question ("every 2.14 release" -> v2.14.0, v2.14.1, ...).
    Unchanged unless at least 2 match: the question then asks for that subset, not the whole list
    (a changelog with 100+ releases summarizes as a wall of version numbers and never ranks first)."""
    matching = [kid for kid in kids if any(names_code(kid[0], code) for code in codes)]
    return matching if len(matching) >= 2 else kids


def candidate_lists(hits: list[Hit], outlines: dict[str, list[tuple[str, str]]],
                    codes: set[str] | None = None) -> dict[tuple[str, str], list]:
    """Every section that could be "the list": each candidate's own section, all its ancestors, and
    the file's top level (for documents without a title heading). Only sections with 2+ sub-sections.
    With codes from the question, a section's sub-sections are narrowed to those the codes name."""
    nodes: dict[tuple[str, str], list] = {}
    for hit in hits:
        parts = hit.section.split(" > ") if hit.section else []
        for depth in range(len(parts) + 1):
            key = (hit.source, " > ".join(parts[:depth]))
            if key not in nodes:
                kids = children_in_outline(outlines[hit.source], key[1])
                if codes:
                    kids = filter_by_codes(kids, codes)
                nodes[key] = kids if len(kids) >= 2 else []
    return {key: kids for key, kids in nodes.items() if kids}


# The kinds of changes in a release can sit a level below its items: pydantic's "v2.14.4" lists "What's Changed"
# (Packaging, Changes, Performance, Fixes) and "New Contributors". With "What's Changed" as one item, the answer was
# given its first passage only (Packaging) and named 2 of the release's 11 changes.
DEEPEN_NAMED_ITEMS = True


def deepen(outline: list[tuple[str, str]], path: str, kids: list) -> list:
    """A named item's list one level deeper where it helps: each sub-section with 2+ sub-sections of its own is
    replaced by them ("What's Changed" -> "What's Changed > Packaging", "What's Changed > Fixes", ...)."""
    if not DEEPEN_NAMED_ITEMS:
        return kids
    deeper: list[tuple[str, str]] = []
    for name, chunk_id in kids:
        grand = children_in_outline(outline, f"{path} > {name}")
        deeper += [(f"{name} > {g}", cid) for g, cid in grand] if len(grand) >= 2 else [(name, chunk_id)]
    return deeper


def named_item_lists(nodes: dict[tuple[str, str], list], outlines: dict[str, list[tuple[str, str]]],
                     codes: set[str]) -> list[tuple[str, str, list]]:
    """The lists of the single item a code in the question names ("the changes in charset-normalizer 2.1.0": the
    release "[2.1.0] (2022-06-19)" and its "Added; Changed; Fixed; ..."). Similarity can't tell one release's list
    from another's, and ranked releases 2.0.1 and 2.0.7 above it. Only an item named alone, with 2+ sub-sections:
    a code naming several items already narrows the list to them (filter_by_codes)."""
    found: dict[tuple[str, str], list] = {}
    for (source, parent), kids in nodes.items():
        named = [name for name, _ in kids if any(names_code(name, code) for code in codes)]
        if len(named) == 1:
            path = f"{parent} > {named[0]}" if parent else named[0]
            sub = children_in_outline(outlines[source], path)
            if len(sub) >= 2:
                found.setdefault((source, path), deepen(outlines[source], path, sub))
    return [(*key, kids) for key, kids in found.items()]


_ORDINAL = re.compile(r"\b(latest|newest|most recent|last|current|first|earliest|oldest|initial)\s+"
                      r"(?:[\w.-]+\s+){0,2}?(?:release|version)\b", re.IGNORECASE)  # one: not "the last 3 releases"
_NEWEST = {"latest", "newest", "most recent", "last", "current"}
# A release's heading starts with its version: "v2.14.4 (2026-11-19)", "[2.1.0](...)", "Version 1.0.9 (...)".
# "Pydantic V1.10 vs. V2" is a section comparing versions, not release 1.10.
_VERSION = re.compile(r"^\W*(?:(?:version|release)\s+)?v?(\d+(?:\.\d+)+)(?:[-.]?(a|b|rc|alpha|beta|dev|pre)\.?(\d*))?"
                      r"(?![\w.])", re.IGNORECASE)


def version_key(name: str) -> tuple | None:
    """A release heading's version as a sortable key, final releases above their pre-releases ("v2.14.0b1" <
    "v2.14.0"); None if the heading doesn't start with a version. A link's address doesn't count:
    "[2.1.1](.../compare/2.1.0...2.1.1)" is 2.1.1."""
    match = _VERSION.search(re.sub(r"\]\([^)]*\)", "]", name))
    if not match:
        return None
    numbers = tuple(int(n) for n in match.group(1).split("."))
    pre = match.group(2)
    return (numbers, 0 if pre else 1, pre.lower() if pre else "", int(match.group(3) or 0))


def ordinal_pick(question: str, names: list[str]) -> str | None:
    """The release a question names by its place ("the latest release", "the first pydantic version") among
    `names`, when most of them are versions (3+): the highest or lowest version, a final release when there is one,
    whatever the order of the headings. None when the question doesn't ask for one."""
    match = _ORDINAL.search(question)
    versions = [(key, name) for name in names if (key := version_key(name))]
    if not match or len(versions) < 3 or 2 * len(versions) < len(names):
        return None
    finals = [v for v in versions if v[0][1]] or versions
    return (max if match.group(1).lower() in _NEWEST else min)(finals, key=lambda v: v[0])[1]


def ordinal_item_lists(nodes: dict[tuple[str, str], list], outlines: dict[str, list[tuple[str, str]]],
                       question: str) -> list[tuple[str, str, list]]:
    """The lists of the release a question names by its place, like named_item_lists for a version: similarity can't
    tell which release is the latest. Only a release with 2+ sub-sections."""
    found: dict[tuple[str, str], list] = {}
    for (source, parent), kids in nodes.items():
        name = ordinal_pick(question, [kid for kid, _ in kids])
        if name is not None:
            path = f"{parent} > {name}" if parent else name
            sub = children_in_outline(outlines[source], path)
            if len(sub) >= 2:
                found.setdefault((source, path), deepen(outlines[source], path, sub))
    return [(*key, kids) for key, kids in found.items()]


# Which ranked sections to expand. Benchmarked on 29 list questions over 4 document sets:
# top1 86%, ancestor 84%, nested-both 94%, top2 97% coverage, and top2 made no question worse than
# top1. The selector is often unsure (0.793 vs 0.791 between a changelog and one release's
# sub-list), so expanding the two best hedges that, at ~27% more context. Kept switchable.
LIST_STRATEGY = "top2"  # "top1" | "top2" | "nested-both" | "ancestor"


# A list whose sub-sections hold this many of the search hits is expanded even when its summary ranks
# low, if the best-ranked lists are inside it. For "every release in the pydantic changelog" the 20
# hits came from 16 different releases, but the changelog's summary (48 version numbers) looked
# nothing like the question, and two single releases' "What's Changed" sub-lists ranked first.
# 3, 4 and 5 gave identical results on 41 list questions. None disables it.
SPREAD_MIN: int | None = 4

# Expand only lists from documents the normal search found (the top k). "Where can I find the list of
# changes between pandas releases?" found only the pandas guide, but the word "list" and the 11th-20th
# candidates brought in httpcore's changelog, and the answer listed httpcore releases for pandas.
LISTS_FROM_FOUND_DOCUMENTS = True

# Also drop a list whose document never mentions a word of the question that names another found
# document. "List every fsspec release": fsspec has no releases, the search also found httpcore's
# changelog, and the answer listed httpcore's releases as fsspec's; the httpcore guide never says
# "fsspec". A list from the top result's document is always kept: when the names and the search
# disagree, the search decides ("rules for exams": "rules" names lab-safety-rules.md, and the
# handbook, which never says "rule", has the exam rules).
LISTS_NAMED_ELSEWHERE_DROPPED = True


def document_name_words(source: str, outline: list[tuple[str, str]]) -> set[str]:
    """Keywords of a document's file name and title (its first heading)."""
    title = outline[0][1].split(" > ")[0] if outline else ""
    return set(tokenize(re.sub(r"[-_.]+", " ", Path(pretty_source(source)).stem))) | set(tokenize(title))


def hits_per_child(node: tuple, hits: list[Hit]) -> int:
    """How many of a section's sub-sections the hits fall in: a list question about that section
    retrieves passages from many of its items."""
    source, parent, kids = node
    prefix = f"{parent} > " if parent else ""
    return sum(any(h.source == source and (h.section == prefix + name or h.section.startswith(prefix + name + " > "))
                   for h in hits) for name, _ in kids)


NOT_COVERED_HEADING = "Also in this list, without details"


def items_without_passages(node: tuple, hits: list[Hit]) -> list[str]:
    """Names of a list's items that no hit comes from: when a list is longer than the context budget
    (a 53-release changelog), expansion stops partway and the rest would silently be left out."""
    source, parent, kids = node
    prefix = f"{parent} > " if parent else ""
    return [name for name, _ in kids
            if not any(h.source == source and (h.section == prefix + name or h.section.startswith(prefix + name + " > "))
                       for h in hits)]


NAMED_ITEM_FIRST = True  # a list question naming one item by a code ranks that item's list first (named_item_lists)
ORDINAL_ITEM_FIRST = True  # ... and one naming a release by its place, "the latest release" (ordinal_item_lists)
CHOSEN_LIST_ONLY = True  # answer from the chosen list's passages alone, without the other search results
CHOSEN_LIST_WIDENED = True  # ... cut again to use the space the other list's passages left (RAGPipeline.widen_passages)


def in_list(node: tuple, hits: list[Hit], ids: list[int]) -> list[int]:
    """Those of `ids` (1-based) whose passage belongs to the list: its items, or the text right under its heading."""
    source, parent, kids = node
    chunk_ids = {chunk_id for _, chunk_id in kids}
    paths = [f"{parent} > {name}" if parent else name for name, _ in kids]
    return [i for i in ids if (h := hits[i - 1]).source == source and (
        h.id in chunk_ids or h.section == parent or any(h.section == p or h.section.startswith(p + " > ") for p in paths))]


# A passage is cut to a fixed size, so a short section's passage runs on into the sections after it: 2.1.0's
# "Removed" passage went on into 2.0.12's "Fixed" and "Added", and the answer listed those as 2.1.0's changes.
# What it runs on into outside the chosen list is left out of the answer's passages (the stored passage is unchanged).
RUN_ON_OUTSIDE_DROPPED = True


def run_on_paths(chunk_id: str, headings: list[str | None], outline: list[tuple[str, str]]) -> list[str | None]:
    """Where the sections a passage runs on into are (rag.citations.segments' headings, in order): each one is the
    next section in document order, after the passage's own chunk, with that heading as a part of its path. None
    when it can't be found, and for every heading after it."""
    position = next((i for i, (cid, _) in enumerate(outline) if cid == chunk_id), None)
    found: list[str | None] = []
    for heading in headings:
        path = None
        if position is not None and heading:
            for j in range(position + 1, len(outline)):
                parts = [part.strip() for part in outline[j][1].split(" > ")]
                if heading.strip() in parts:
                    last = len(parts) - 1 - parts[::-1].index(heading.strip())
                    path, position = " > ".join(outline[j][1].split(" > ")[:last + 1]), j
                    break
        if path is None:
            position = None
        found.append(path)
    return found


def outside_list(node: tuple, outline: list[tuple[str, str]]) -> Callable[[Hit, list[str | None]], list[bool]]:
    """For rag.prompts.list_texts: which sections a passage runs on into lie outside the list `node` (only for
    passages of its document; a section that can't be placed is kept)."""
    source, parent, _ = node

    def outside(hit: Hit, headings: list[str | None]) -> list[bool]:
        if hit.source != source or not parent:
            return [False] * len(headings)
        return [path is not None and path != parent and not path.startswith(parent + " > ")
                for path in run_on_paths(hit.id, headings, outline)]
    return outside


def not_covered_note(names: list[str]) -> str:
    """A closing section naming the items the answer couldn't cover, from the document's outline, so a
    long list is complete and says where it lacks details instead of silently stopping."""
    return (f"\n\n### {NOT_COVERED_HEADING}\n{len(names)} more item(s) in this list didn't fit in the context, "
            f"so they are named here from the document's headings only: " + "; ".join(names) + ".")


def _is_ancestor(a: tuple, b: tuple) -> bool:
    """True if section a contains section b (same file)."""
    return a[0] == b[0] and a[1] != b[1] and (a[1] == "" or b[1].startswith(a[1] + " > "))


def _nested(a: tuple, b: tuple) -> bool:
    return _is_ancestor(a, b) or _is_ancestor(b, a)


def nested_pick(question: str, lists: list) -> int | None:
    """For two nested lists the chooser can't decide between (a whole changelog and one release's
    "Added / Fixed"), the question's wording decides. The inner list sits under one item of the outer
    list (the release "0.10.0 (August 7th, 2020)", Typer's "Example upgrade"): if the question names
    that item, by one of its codes, by most of its words or by its place ("the latest release", ordinal_pick),
    it asks about the inner list; otherwise
    it asks about the outer one. Only the item counts, not the inner list's own heading: "What's
    Changed" sits under every pydantic release, so "what changed in each release" doesn't name one.
    None when the question names a code (a version) that neither the item nor the outer list's
    heading has: it asks about something specific that wasn't found, and the whole list isn't it."""
    if len(lists) != 2 or not _nested(lists[0], lists[1]):
        return None
    outer = 0 if _is_ancestor(lists[0], lists[1]) else 1
    outer_path, inner_path = lists[outer][1], lists[1 - outer][1]
    item = (inner_path[len(outer_path):].lstrip(" >") if outer_path else inner_path).split(" > ")[0]
    q_codes, q_words = identifiers(question), set(tokenize(question))
    item_codes = identifiers(item)
    item_words = {w for w in tokenize(item) if w.isalpha() and w not in STOPWORDS}
    if q_codes & item_codes or (item_words and 2 * len(item_words & q_words) >= len(item_words)) or \
            ordinal_pick(question, [name for name, _ in lists[outer][2]]) == item:
        return 1 - outer
    if q_codes - identifiers(outer_path):
        return None
    return outer


def list_heading(source: str, parent: str, kids: list) -> str:
    """The heading a candidate list is named by: its section path, or the file for a top-level list."""
    return parent or pretty_source(source)


def describe_list(source: str, parent: str, kids: list) -> str:
    """A section summarized as its full heading path plus its sub-headings, e.g.
    "orjson > Types: dataclass; datetime; enum; ...". The full path matters: with only the last
    heading, the whole-document summary was the only one containing the product name, so any
    question naming the product ("all the types orjson can serialize") picked the whole document."""
    return f"{list_heading(source, parent, kids)}: " + "; ".join(name for name, _ in kids[:MAX_NODE_CHILDREN])


def heading_matches(reply: str, headings: list[str]) -> int | None:
    """Which heading a reply names: the one it equals in full, else the one whose last part it
    equals ("Other Use Cases" for "python-dotenv > Other Use Cases"). None if not exactly one."""
    def norm(text: str) -> str:
        return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())
    said = norm(reply.strip().strip("\"'`*.").split("\n")[0])
    for parts in (lambda h: h, lambda h: h.split(" > ")[-1]):
        found = [i for i, h in enumerate(headings) if norm(parts(h)) == said]
        if len(found) == 1:
            return found[0]
    return None


@dataclass
class ListItem:
    """One item of a list answer: a sub-section and the retrieved passages (1-based ids) about it."""
    name: str
    path: str
    passages: list[int]


LIST_ANSWERS = ("checklist", "single", "per-item")  # see RAGPipeline.stream
LIST_ITEMS_PER_CALL = 3  # per-item answers: sections per model call


def checklist_instructions(items: list[ListItem]) -> str:
    """Show the model the outline of the expanded list(s) so it cannot silently skip items.
    Deliberately soft: retrieval expands two candidate lists and one is often unrelated, and a
    strict "exactly these headings" version forced that list into the answer (orjson FAQ 100% -> 80%).
    Tried and reverted: listing each section's passage ids. It did not stop invented content (httpcore
    guide) and lowered coverage on 3 of 13 questions."""
    headings = "\n".join(f"### {item.name}" for item in items)
    return ("The passages come from these sections of the documents, in this order:\n"
            f"{headings}\n"
            "Use the sections that answer the question as headings, in this order, and do not skip any "
            "of them: go through the list to the end, and when unsure whether a section is relevant, "
            "include it. Leave out only sections clearly unrelated to the question. If the items the "
            "question asks for are listed inside a section's text rather than as sections, use those "
            "items as headings instead. Under each heading write 1-3 bullet points using only the "
            "passages from that section. Do not move examples or facts between headings.")


def _document_order(hit: Hit, hits: list[Hit]) -> tuple:
    """Sort key: documents in order of their first appearance in `hits`, then position in the
    document (chunk ids look like "<source>::p<page>::s<part>::c<i>")."""
    match = re.search(r"::s(\d+)::c(\d+)$", hit.id)
    position = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
    first = next(i for i, h in enumerate(hits) if h.source == hit.source)
    return (first, *position)


def choose_list_prompt(question: str, lists: list) -> str:
    options = "\n".join(f"{letter}: {describe_list(*lst)}" for letter, lst in zip("AB", lists, strict=True))
    return (f"Question: {question}\n\nTwo lists of sections from the documents:\n{options}\n\n"
            "Which list's sections does the question ask about? Answer with the single letter A or B.")


def choose_heading_prompt(question: str, lists: list) -> str:
    """The same choice, answered with the list's heading instead of a letter (see choose_list)."""
    options = "\n".join(f"- {describe_list(*lst)}" for lst in lists)
    return (f"Question: {question}\n\nTwo lists of sections from the documents, each written as "
            f"'heading: its sections':\n{options}\n\nWhich list's sections does the question ask about? "
            "Answer with that list's heading only, exactly as written before the colon.")


def per_item_instructions(items: list[ListItem]) -> str:
    names = "; ".join(item.name for item in items)
    return (f"Answer the question separately for each of these sections: {names}. "
            "For each one, write a \"### <section name>\" heading followed by 1-3 bullet points, using only "
            "the passages about that section. Do not add any other headings or an introduction.")


class ListAnswers:
    """The list-question steps of RAGPipeline (a mixin: it uses the pipeline's store, settings and model
    calls, and keeps the lists picked for each question between retrieval and answering)."""

    # Provided by RAGPipeline.
    settings: Settings
    store: VectorStore
    list_scorer: Callable[[str, list[str]], list[float]]
    _list_plans: dict[str, list[tuple[str, str, list]]]
    _listed_versions: dict[str, ListedVersion]

    if TYPE_CHECKING:
        def _options(self, **options) -> dict: ...
        def _stream_call(self, request: dict) -> Iterator[str]: ...

    def rank_lists(self, question: str, candidates: list[Hit]) -> list[tuple[str, str, list]]:
        """Possible sections to enumerate, best first. Each is summarized as "heading path:
        sub-heading; sub-heading; ..." and ranked by similarity to the question (same embedding
        model as search). No hand-tuned weights: an earlier weighted-heuristic version overfit one
        document set and failed on new documents."""
        outlines = {source: self.store.outline(source) for source in {h.source for h in candidates}}
        codes = identifiers(question)
        nodes = candidate_lists(candidates, outlines, codes)
        if not nodes:
            return []
        keys = list(nodes)
        scores = self.list_scorer(question, [describe_list(s, p, nodes[(s, p)]) for s, p in keys])
        order = sorted(range(len(keys)), key=lambda i: -scores[i])
        ranked = [(*keys[i], nodes[keys[i]]) for i in order]
        named = named_item_lists(nodes, outlines, codes) if NAMED_ITEM_FIRST and codes else []
        if ORDINAL_ITEM_FIRST and not named:
            named = ordinal_item_lists(nodes, outlines, question)
        if not named:
            return ranked
        first = {(s, p) for s, p, _ in named}
        return named + [node for node in ranked if (node[0], node[1]) not in first]

    def pick_lists(self, question: str, candidates: list[Hit]) -> list[tuple[str, str, list]]:
        ranked = self.rank_lists(question, candidates)
        if not ranked:
            return []
        if LIST_STRATEGY == "top2":
            picked = ranked[:2]
            if SPREAD_MIN is not None:
                spread = max(ranked, key=lambda node: hits_per_child(node, candidates))
                # Only when the lists that ranked best sit inside it (one release's sub-list instead
                # of the changelog): otherwise it also swapped unrelated lists in, e.g. a changelog
                # for "the other use cases python-dotenv describes".
                if hits_per_child(spread, candidates) >= SPREAD_MIN and spread not in picked and \
                        any(_is_ancestor(spread, node) for node in picked):
                    picked = [ranked[0], spread]  # the list chooser decides between them
            return picked
        if LIST_STRATEGY == "nested-both" and len(ranked) > 1 and _nested(ranked[0], ranked[1]):
            return ranked[:2]
        if LIST_STRATEGY == "ancestor":
            for other in ranked[1:3]:
                if _is_ancestor(other, ranked[0]):
                    return [other]
        return ranked[:1]

    def _retrieve_list(self, question: str, k: int, mode: str, rerank: bool = True) -> list[Hit]:
        """List questions ("describe every module") need one passage per item, not the k most
        similar passages (which cluster on a few items). Pick the section being enumerated, keep
        the best few normal hits, then add the first passage of *every* sub-section, trimming
        each one so the whole list fits the context budget."""
        candidates = self.store.search(question, max(k, LIST_CANDIDATES), mode, rerank)
        self._listed_versions.pop(question, None)
        if listed := version_to_list(question, candidates, self.store):
            self._listed_versions[question] = listed
            line = listed.versions[listed.source].line or "no date in its first lines"
            candidates = [replace(h, version=line, edition=listed.edition()) if h.source == listed.source else h
                          for h in candidates if h.source == listed.source or h.source not in listed.versions]
        found = {h.source for h in candidates[:k]}
        picked = self.pick_lists(question, [h for h in candidates if h.source in found]
                                 if LISTS_FROM_FOUND_DOCUMENTS else candidates)
        if LISTS_NAMED_ELSEWHERE_DROPPED and candidates:
            picked = [lst for lst in picked if lst[0] == candidates[0].source
                      or not self.named_elsewhere(question, lst[0], found)]
        if not picked:
            return candidates[:k]
        if len(self._list_plans) > 100:
            self._list_plans.clear()
            self._listed_versions.clear()
        self._list_plans[question] = picked
        # A parent's sub-section and its child's first item can start with the same passage: dedupe by id.
        chunk_ids = list(dict.fromkeys(cid for _, _, node_kids in picked for _, cid in node_kids))
        # Additive by design: keep exactly the normal top-k and only add list items in the space
        # left. Picking the right section is ambiguous and every selection rule tried failed on
        # some documents; this way a wrong pick costs context space, never the normal results.
        top = candidates[:k]
        top_ids = {t.id for t in top}
        items = self.store.hits_for([cid for cid in chunk_ids if cid not in top_ids], question, via="section")
        budget = self.settings.list_char_budget - sum(len(h.text) for h in top)
        per_item = max(MIN_ITEM_CHARS, budget // max(len(items), 1))
        expanded, used = [], 0
        for item in items:
            item = item.truncated(per_item)
            if used + len(item.text) > budget:
                break  # still too many items: keep the first ones in document order
            expanded.append(replace(item, version=listed.versions[item.source].line, edition=listed.edition()) if listed and item.source == listed.source else item)
            used += len(item.text)
        return top + expanded

    def named_elsewhere(self, question: str, source: str, found: set[str]) -> set[str]:
        """Words of the question that name another of the `found` documents and never occur in `source`."""
        words = set(tokenize(question))
        own = document_name_words(source, self.store.outline(source))
        others = set().union(*(document_name_words(o, self.store.outline(o)) for o in found if o != source))
        return (words & others) - own - self.store.words(source)

    def list_items(self, question: str, hits: list[Hit], lists: list | None = None) -> list[ListItem]:
        """The list a question was expanded into, as items with the passages about each one.
        Empty when retrieval did not treat it as a list question."""
        items: dict[str, ListItem] = {}
        for source, parent, kids in self._list_plans.get(question, []) if lists is None else lists:
            for name, _ in kids:
                path = f"{parent} > {name}" if parent else name
                if path in items:
                    continue
                passages = [i for i, h in enumerate(hits, start=1)
                            if h.source == source and (h.section == path or h.section.startswith(path + " > "))]
                if passages:  # a nested item ("What's Changed > Fixes", see deepen) is shown by its own heading
                    items[path] = ListItem(name.split(" > ")[-1], path, passages)
        return list(items.values())

    def choose_list(self, question: str) -> int | None:
        """Retrieval expands the two best-matching lists because embedding similarity often can't
        tell them apart (it ranked an httpcore changelog above the guide's own sections for "all
        the sections of the guide"). Before answering, ask the model which one the question means:
        a one-letter multiple choice that a 7B model gets right far more reliably than it ignores
        40 irrelevant passages. Asked in both orders, because the model leans towards one letter
        when unsure: a pick counts only if both orders agree.

        When the letters disagree, the model was answering by position ("B" both times, for Typer's
        example upgrade and python-dotenv's use cases), so it is asked once more per order to name the
        list's heading instead, which it can't do by position. Only these abstentions reach the second
        question, so every pick the letters already agree on is unchanged. None (keep both lists, as
        before) when there is nothing to choose or neither question gets the same answer in both orders."""
        lists = self._list_plans.get(question, [])
        if len(lists) != 2:
            return None
        letters = [self._ask_choice(question, lists, order, by_heading=False) for order in ([0, 1], [1, 0])]
        if letters[0] is not None and letters[0] == letters[1]:
            return letters[0]
        headings = [self._ask_choice(question, lists, order, by_heading=True) for order in ([0, 1], [1, 0])]
        if headings[0] is not None and headings[0] == headings[1]:
            return headings[0]
        return nested_pick(question, lists) if NESTED_BY_WORDING else None

    def _ask_choice(self, question: str, lists: list, order: list[int], by_heading: bool) -> int | None:
        """One chooser question with the lists in `order`; the index of the list picked, or None."""
        shown = [lists[i] for i in order]
        prompt = choose_heading_prompt(question, shown) if by_heading else choose_list_prompt(question, shown)
        request = {"model": self.settings.llm_model, "messages": [{"role": "user", "content": prompt}],
                   "options": self._options(temperature=0, num_predict=24 if by_heading else 4)}
        reply = "".join(self._stream_call(request)).strip()
        if not by_heading:
            match = re.match(r"\W*([AB])\b", reply.upper())
            return order["AB".index(match.group(1))] if match else None
        picked = heading_matches(reply, [list_heading(*lst) for lst in shown])
        return order[picked] if picked is not None else None
