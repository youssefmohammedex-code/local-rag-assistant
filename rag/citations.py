"""Check an answer's citations against the passages it was given, without another model call.

The 7B model cites by position as often as by content (it put [1], [2], [3] under the 1st, 2nd and
3rd headings whatever those passages said), so a citation is a claim to verify, not a fact. Each
cited sentence is compared with every passage by word overlap: the share of the sentence's content
words that the passage contains. That tells three cases apart:

- supported:   a cited passage contains most of the sentence's words
- miscited:    a cited passage doesn't, but another passage clearly does (the likely right id)
- unsupported: no passage does (the sentence may be invented or a paraphrase too loose to check)

Two rules make the overlap stricter where the model most often goes wrong:

- Numbers and codes must match. "Requires Python 3.6" is not supported by a passage that says 3.8,
  however many other words they share; a pull-request number (#478) must be in the passage.
- Only a passage's own section counts. A passage can run on into the next sections (the 0.14.6
  release's passage ends with "0.14.5 (January 18th, 2022)" and that release's changes), and the
  model moves facts between neighbouring headings. With `headings` (the documents' section
  names), a passage is cut at the first line that is another section's heading, so a 0.14.5
  change cited for 0.14.6 is caught.

Word overlap can't judge meaning: a sentence that reuses a passage's words but reverses what it
says still counts as supported. It catches wrong ids and sentences with no basis in the passages.
With `contradiction` (rag.entailment), a supported sentence whose best-matching passage line a
small inference model reads as saying the opposite is marked "contradicted" instead.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import lru_cache

from rag.bm25 import identifiers

LITTLE = 0.2  # a line that adds less than this share of a sentence's words to its proof isn't part of it
SUPPORTED = 0.5  # share of a sentence's content words a passage must contain to support it
MISCITED_MARGIN = 0.2  # how much better another passage must be to call a citation wrong
LONE_FIX = 0.75  # the only passage that supports a miscited sentence is its source from this score on
MIN_WORDS = 3  # sentences with fewer content words ("Yes [2].") are too short to judge

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_WORD = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)|[a-z0-9_]+(?:[.'][a-z0-9_]+)*")  # 3,000 is one number
_STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just let may me might more most must my no nor not
now of off on once only or other our out over own same she should so some such than that the their them
then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your
""".split())


@dataclass
class CitationCheck:
    claim: str  # the sentence, without its citations
    cited: list[int]  # passage ids it cites (1-based)
    status: str  # "supported", "miscited", "unsupported" or "contradicted"
    score: float  # best overlap among the cited passages
    best: int | None  # the passage that supports it best, when that is not a cited one
    best_score: float
    supporting: int = 0  # how many passages support it (score >= SUPPORTED)
    fix: int | None = None  # for a miscited claim: the passage id that is certainly right (see check_citations)
    index: int = -1  # position among the answer's cited sentences
    evidence: str | None = None  # for a contradicted claim: the passage line that says otherwise
    loose: bool = False  # supported, but the passage doesn't clearly say it (rag.unsourced.loosely_cited)


# Endings that make a word from another one with much the same meaning: fail -> failure, dismiss
# -> dismissal, connect -> connection, require -> requirement, avail -> available.
_DERIVED = ("ation", "ion", "ure", "ment", "able", "ible", "ity", "ate", "al", "ly")
_VOWEL = re.compile(r"[aeiouy]")


def _inflections(word: str) -> set[str]:
    """The word and what it may be an inflection of: changes -> change, fixes -> fix, applied ->
    apply, changed -> chang/change, stopped -> stop."""
    out = {word}
    if len(word) > 4 and word.endswith(("ies", "ied")):
        out.add(word[:-3] + "y")
    if len(word) > 4 and word.endswith("es"):
        out.add(word[:-2])
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        out.add(word[:-1])
    for suffix in ("ing", "ed"):
        base = word[:-len(suffix)]
        if word.endswith(suffix) and len(base) >= 3 and _VOWEL.search(base):
            out |= {base, base + "e"}
            if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "aeiouylsz":
                out.add(base[:-1])
            break
    if len(word) == 4 and word.endswith("ed"):  # used -> use
        out.add(word[:2] + "e")
    return out


@lru_cache(maxsize=65536)
def word_forms(word: str) -> frozenset[str]:
    """Every form `word` may share with another form of the same word. Two words match when their
    forms meet: "failure" and "failed" both give "fail", "dismissal" and "dismissed" both give
    "dismiss", "change" and "changing" both give "chang".

    The stemmer before this cut only -ing/-ed/-es/-s, and not even consistently ("change" stayed,
    "changes" became "chang"; "added" was too short to cut). Correct paraphrases were flagged:
    "students who fail ... are dismissed" against "Failure to do so results in academic dismissal".
    An -al that makes an adjective from an -ion noun is not followed: "optional" is not "option",
    "additional" is not "addition". Numbers, codes and non-ASCII words only match exactly."""
    if not word.isalpha() or not word.isascii():
        return frozenset({word})
    out = _inflections(word)
    todo = list(out)
    while todo:
        w = todo.pop()
        if len(w) > 3 and w.endswith("e"):
            out.add(w[:-1])
        for suffix in _DERIVED:
            base = w[:-len(suffix)]
            if w.endswith(suffix) and len(base) >= 4 and not (suffix == "al" and base.endswith("ion")):
                for b in (base, base + "e"):
                    if b not in out:
                        out.add(b)
                        todo.append(b)
    return frozenset(out)


def all_forms(words: set[str]) -> set[str]:
    """The forms of every word in `words`: what a claim word is looked up in."""
    return set().union(*(word_forms(w) for w in words)) if words else set()


# "Module C", "Option B", "2 weeks"; not the digits inside a longer number like 2.0 or 3,000
_SINGLE_CODE = re.compile(r"(?<=[\w,;:)] )[A-Z](?![\w'])|(?<![\w.,])\d(?![\w]|[.,]\d)")


def content_words(text: str) -> set[str]:
    """Lower-cased words minus stopwords. Single characters are dropped, except digits and capital
    letters inside a sentence, which are kept as codes ("Module C"). Other forms of a word are
    matched by `overlap` (word_forms). "1,120" and "1120" are one number."""
    words = {w.replace(",", "") for w in _WORD.findall(text.lower()) if w not in _STOPWORDS and len(w) > 1}
    return words | {m.group().lower() for m in _SINGLE_CODE.finditer(text)}


_SOURCES = r"(?:documents?|documentation|passages?|text|context|information)"
# "Based on the provided documents, ...": about the answer, not part of what it claims
_PREAMBLE = re.compile(rf"^\W*(?:based on|according to)\s+(?:(?:the|this|these)\s+)?(?:(?:provided|given|cited)\s+)?{_SOURCES}(?:\s+provided)?"
                       r"(?:\s+\d+)?\s*,\s+", re.IGNORECASE)
# Sentences that only say where something is: "Here is the relevant code snippet", "These steps are detailed in passage 1",
# "This can be seen in the example provided". Nothing in them can match a passage's words.
_POINTER = re.compile(r"\W*(?:here\s+(?:is|are)\s+(?:[a-z]+\s+){0,4}(?:snippets?|code|examples?|steps?|commands?)"
                      r"|(?:this|these|the)\s+(?:[a-z]+\s+){0,4}(?:mentioned|described|detailed|explained|shown|seen|found)\s+in\s+"
                      r"(?:the\s+)?(?:passages?|examples?|documents?|documentation)(?:\s+(?:\d+|provided|above|below))?)\W*",
                      re.IGNORECASE)


def _is_code(word: str) -> bool:
    return len(word) == 1 or any(c.isdigit() for c in word)


@dataclass
class _Claim:
    text: str
    ids: list[int]
    heading: str | None
    line: int  # index in answer.split("\n")
    spans: list[tuple[int, int]]  # where its citations are written in that line


def _claims(answer: str) -> list[_Claim]:
    found: list[_Claim] = []
    heading = None
    for number, line in enumerate(answer.split("\n")):
        if match := re.match(r"^\s*#{1,6}\s+(.+)$", line):
            heading = _CITATION.sub("", match.group(1)).strip(" *")
            continue
        offset = m.end() if (m := re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", line)) else 0  # bullet or list number
        body = line[offset:]
        lead = re.match(r"^((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)(.*)$", body)
        if lead and lead.group(2).strip() and not _CITATION.search(lead.group(2)):  # "- [22] Text": cited first
            text = re.split(r"(?<=[.!?])\s+(?=[A-Z`*])", lead.group(2).strip())[-1]
            found.append(_Claim(text.strip(), [int(n) for n in re.findall(r"\d+", lead.group(1))],
                                heading, number, [(offset + lead.start(1), offset + len(lead.group(1).rstrip()))]))
            continue
        start = 0
        for match in _CITATION.finditer(body):
            text = body[start:match.start()]
            text = re.split(r"(?<=[.!?])\s+(?=[A-Z`*])", text.strip())[-1] if text.strip() else ""
            ids = [int(n) for n in re.findall(r"\d+", match.group(1))]
            span = (offset + match.start(), offset + match.end())
            if text.strip(" .,;:*") and ids:
                found.append(_Claim(text.strip(), ids, heading, number, [span]))
            elif ids and found and found[-1].line == number and not text.strip(" .,;:*"):
                found[-1].ids += ids  # "[1][3]" or "[1] [3]"
                found[-1].spans.append(span)
            elif ids and found and not text.strip(" .,;:*"):
                found[-1].ids += ids  # a citation alone at the start of the next line
            start = match.end()
    return found


def claims(answer: str) -> list[tuple[str, list[int], str | None]]:
    """Cited sentences of an answer: (sentence without citations, cited ids, the markdown heading it
    is under or None). A citation covers the text since the previous citation or sentence end; text
    with no citation is not a claim."""
    return [(c.text, c.ids, c.heading) for c in _claims(answer)]


_FENCE = re.compile(r"^\s*(```|~~~)")
# A citation ending a code line: after a word or a comment, never after "=", "(", "," etc., so
# real code such as `x = [1]` is left alone.
_CODE_CITATION = re.compile(r"(?<=[^\s=(\[,:{+\-*/<>|&])\s+\[(\d+(?:\s*,\s*\d+)*)\]\s*$")
_LONE_CITATION = re.compile(r"^\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)$")  # "[6]" or "[1] [4] [6]"


def move_code_citations(answer: str, n_passages: int) -> str:
    """Move citations out of code blocks to the sentence that introduces the block.

    Told that code examples need citations too, qwen2.5:7b wrote them inside the code
    ("pip install python-dotenv [1]", "load_dotenv()  # ... [6]"), which breaks code a user copies.
    Without that instruction it put them on a line of their own after the block. Both are moved to
    the last line of text before the block, where the citation checker can also check them. Only ids
    of real passages are moved, and only when the block has a line of text before it."""
    lines = answer.split("\n")
    out: list[str] = []
    intro = None  # index in `out` of the last text line outside code
    in_code, block_intro, after_code = False, None, None
    pending: list[int] = []
    original: list[str] = []

    def attach(index: int | None, ids: list[int]) -> bool:
        if index is None:
            return False
        line = out[index]
        new = [i for i in dict.fromkeys(ids) if f"[{i}]" not in line]
        if new:
            tag = f" [{', '.join(map(str, new))}]"
            out[index] = line.rstrip()[:-1] + tag + ":" if line.rstrip().endswith(":") else line.rstrip() + tag
        return True

    def ids_of(text: str) -> list[int] | None:
        ids = [int(n) for n in re.findall(r"\d+", text)]
        return ids if ids and all(1 <= i <= n_passages for i in ids) else None

    for line in lines:
        if _FENCE.match(line):
            if not in_code:
                in_code, pending, block_intro, original = True, [], intro, []
            else:
                in_code = False
                if pending and not attach(block_intro, pending):
                    out[-len(original):] = original  # nowhere to move them: keep the block as written
                after_code = block_intro
            out.append(line)
            if in_code:
                original = [line]
            continue
        if in_code:
            original.append(line)
            match = _CODE_CITATION.search(line)
            ids = ids_of(match.group(1)) if match else None
            if ids and match and block_intro is not None:
                pending += ids
                line = line[:match.start()]
            out.append(line)
            continue
        lone = _LONE_CITATION.match(line)
        if lone and after_code is not None and (ids := ids_of(lone.group(1))):
            attach(after_code, ids)
            continue
        if line.strip():
            after_code = None
            if len(re.findall(r"[A-Za-z]+", _CITATION.sub("", line))) >= 3:  # a sentence, not "Example:"
                intro = len(out)
        out.append(line)
    return "\n".join(out)


# A link whose target is the prompt's passage tag, [#14136](https://id="12"), or just its number,
# [#14136](https://12). Neither is ever a real URL.
_LEAKED_ID_LINK = re.compile(r'\[([^\]\n]+)\]\(\s*(?:(?:https?://)?id="?(\d+)"?|https?://(\d+)/?)\s*\)')
_LINK = re.compile(r"\[([^\]\n]+)\]\(\s*(https?://[^)\s]+)\s*\)")


def source_link(text: str, n: int, passages: list[str]) -> str | None:
    """The URL a passage links `text` to: the cited passage first, then any other one; None if
    no passage links it, or two disagree."""
    for group in ([passages[n - 1]] if 1 <= n <= len(passages) else [], passages):
        urls = {url for passage in group for t, url in _LINK.findall(passage) if t == text}
        if len(urls) == 1:
            return urls.pop()
        if urls:
            return None
    return None


def fix_leaked_id_links(answer: str, n_passages: int, passages: list[str] | None = None) -> str:
    """Rewriting changelog entries, qwen2.5:7b replaced their GitHub links with the passage's id
    tag ("[#14136](https://id="12")") or, at temperature 0.1, with the bare number
    ("[#14136](https://12)"). The link gets back the URL its passage gives that text, with the
    citation it meant ("[#14136](https://github.com/...) [12]"); when no passage has it, the
    link becomes its text and the citation ("#14136 [12]"), once per sentence."""
    def fix(match: re.Match) -> str:
        text, n = match.group(1), int(match.group(2) or match.group(3))
        url = source_link(text, n, passages or [])
        link = f"[{text}]({url})" if url else text
        return f"{link} [{n}]" if 1 <= n <= n_passages else link

    answer = _LEAKED_ID_LINK.sub(fix, answer)
    return re.sub(r"(\[\d+\])([.,;]?)[ \t]*\1", r"\1\2", answer)  # "#14136 [12]. [12]" -> "#14136 [12]."


_ROUND = re.compile(r"(?<=\w)[ \t]+\((\d{1,2})\)")


def round_citations(answer: str, n_passages: int, passages: list[str] | None = None) -> str:
    """"Robert Craft (1), Antal Brown (1), ... [1]" becomes "Robert Craft [1], ...": going through a list, qwen2.5:7b wrote its citation in round
    brackets, which reads like a number that belongs to the name. Only the same number three times or more, of a passage that the answer also cites
    the right way, and that no passage writes like this."""
    found = _ROUND.findall(answer)
    if len(found) < 3 or len(set(found)) > 1 or not 1 <= int(found[0]) <= n_passages:
        return answer
    if int(found[0]) not in {int(n) for m in _CITATION.finditer(answer) for n in re.findall(r"\d+", m[1])} or any(f"({found[0]})" in p for p in passages or []):
        return answer
    return _ROUND.sub(r" [\1]", answer)


def tidy_citations(answer: str, n_passages: int, passages: list[str] | None = None) -> str:
    """Every clean-up of a finished answer's citations. `passages`: the texts of the passages
    in prompt order, to restore links the model broke."""
    answer = round_citations(drop_stray_refusal(answer), n_passages, passages)
    return move_code_citations(fix_leaked_id_links(answer, n_passages, passages), n_passages)


_REFUSAL_LINE = re.compile(r"\n\s*\"?I don['’]t know based on the provided documents\.?\"?\s*$", re.IGNORECASE)


def drop_stray_refusal(answer: str) -> str:
    """Remove the refusal sentence from the end of an answer that cites passages. Asked for a question's facts only,
    qwen2.5:7b sometimes gave them with citations, then added the system prompt's "I don't know based on the provided
    documents." on a line of its own. A refusal alone, or after text that cites nothing, is left as written."""
    match = _REFUSAL_LINE.search(answer)
    return answer[:match.start()].rstrip() if match and _CITATION.search(answer[:match.start()]) else answer


def _known(word: str, forms: set[str]) -> bool:
    """Is `word` among `forms`, in any form? A dotted name also counts when each of its parts does: an answer writes
    `orjson.JSONDecodeError` where orjson's own page says `JSONDecodeError`. Version numbers must match whole."""
    if not word_forms(word).isdisjoint(forms):
        return True
    return "." in word and not _is_code(word) and all(not word_forms(p).isdisjoint(forms) for p in word.split("."))


def overlap(claim_words: set[str], passage_words: set[str], passage_forms: set[str] | None = None) -> float:
    """Share of the claim's words in the passage, in any of their forms (word_forms); below the
    support threshold if any number or code in the claim is missing from the passage.
    `passage_forms`: all_forms(passage_words), when the caller has it already."""
    if not claim_words:
        return 0.0
    known = all_forms(passage_words) if passage_forms is None else passage_forms
    score = sum(_known(w, known) for w in claim_words) / len(claim_words)
    codes = {w for w in claim_words if _is_code(w)}
    if codes - passage_words:
        score = min(score, SUPPORTED - 0.01)
    return score


def summary(checks: list[CitationCheck]) -> str:
    """One line for the UI and CLI, e.g. "12 of 14 cited sentences match their passage · 2 to check"."""
    if not checks:
        return ""
    ok = sum(c.status == "supported" for c in checks)
    issues = len(checks) - ok
    return f"{ok} of {len(checks)} cited sentences match their passage" + (f" · {issues} to check" if issues else "")


def places(answer: str, checks: list[CitationCheck]) -> list[tuple[int, int, CitationCheck]]:
    """(line, column just after it, check) for the last citation of every sentence that didn't check out or is only loosely backed."""
    found = _claims(answer)
    return [(found[c.index].line, found[c.index].spans[-1][1], c) for c in checks
            if (c.status != "supported" or c.loose) and 0 <= c.index < len(found) and found[c.index].spans]


def issues(checks: list[CitationCheck]) -> list[str]:
    """A readable line per citation that didn't check out."""
    lines = []
    for c in checks:
        claim = c.claim if len(c.claim) <= 110 else c.claim[:107] + "…"
        cited = ", ".join(map(str, c.cited))
        if c.status == "miscited":
            lines.append(f"“{claim}” cites [{cited}], but passage [{c.best}] matches it")
        elif c.status == "unsupported":
            lines.append(f"“{claim}” cites [{cited}], and no passage clearly supports it")
        elif c.status == "contradicted":
            said = " ".join((c.evidence or "").split())
            said = said if len(said) <= 110 else said[:107] + "…"
            lines.append(f"“{claim}” cites [{cited}]; compare it with the passage: “{said}”")
    return lines


def _units(text: str) -> list[str]:
    """A passage's non-empty lines, long lines split into sentences."""
    out = []
    for line in text.split("\n"):
        if line := line.strip():
            out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if s.strip()]
    return out


def best_span(claim: str, texts: list[str]) -> str:
    """The 1-3 consecutive lines or sentences of `texts` with the highest word overlap with `claim`
    (the shortest on a tie): the part of a passage a cited sentence copies or paraphrases. A
    changelog bullet wraps onto a second line, so one line is not always enough."""
    words = content_words(claim)
    best, best_key = "", None
    for text in texts:
        units = _units(text) or [text]
        for size in (1, 2, 3):
            for i in range(max(1, len(units) - size + 1)):
                span = "\n".join(units[i:i + size])
                key = (overlap(words, content_words(span)), -size)
                if best_key is None or key > best_key:
                    best, best_key = span, key
    return best


def proof(claim: str, text: str) -> list[str]:
    """The lines or sentences of `text` that prove `claim`: best_span without the lines at its ends that
    share next to nothing with the claim ("the ferry leaves late" for a sentence on dogs on a ferry)."""
    words = content_words(claim)
    lines = best_span(claim, [text]).split("\n")

    def adds_little(line: str, others: list[str]) -> bool:
        here, elsewhere = all_forms(content_words(line)), all_forms(content_words("\n".join(others)))
        new = {w for w in words if _known(w, here) and not _known(w, elsewhere)}
        return len(new) < LITTLE * len(words) and not any(_is_code(w) for w in new)

    while len(lines) > 1:
        if adds_little(lines[-1], lines[:-1]):
            lines.pop()
        elif adds_little(lines[0], lines[1:]):
            lines.pop(0)
        else:
            break
    return lines


def segments(passage: str, section: str, paths: set[str] | frozenset[str]) -> list[tuple[str | None, str]]:
    """Split a passage into (heading, text) parts: first its own section's text (heading None), then
    one part per other section it runs on into. A line starts another section when it is exactly
    the name of a section in `paths` that is not inside the passage's own section (its own
    sub-sections, like a release's "Fixed", don't end it)."""
    own_parts = {p[len(section) + 3:] for p in paths if p.startswith(section + " > ")}
    inside = {name for p in own_parts for name in p.split(" > ")}
    others = {name for p in paths for name in p.split(" > ")} - inside
    first, _, rest = passage.partition("\n")
    parts: list[tuple[str | None, str]] = []
    heading: str | None = None
    lines = [first]
    for line in rest.split("\n"):
        if line.strip() in others:
            parts.append((heading, "\n".join(lines)))
            heading, lines = line.strip(), [line]
        else:
            lines.append(line)
    parts.append((heading, "\n".join(lines)))
    return parts


def same_heading(a: str | None, b: str | None) -> bool:
    a, b = (re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip() for x in (a, b))
    return bool(a and b) and (a == b or (min(len(a), len(b)) >= 4 and (a in b or b in a)))


def best_heading_match(names: list[str], heading: str) -> int | None:
    """Index of the name that best matches `heading`: an exact match first (same_heading's
    normalisation), else the longest name same_heading accepts, the most specific one. The first
    accepted name was taken before, and "An example with two subcommands" matched the outer section
    "Example" by substring."""
    key = re.sub(r"[^a-z0-9]+", " ", heading.lower()).strip()
    matches = [i for i, name in enumerate(names) if same_heading(name, heading)]
    exact = [i for i in matches if re.sub(r"[^a-z0-9]+", " ", names[i].lower()).strip() == key]
    return next(iter(exact or sorted(matches, key=lambda i: -len(names[i]))), None)


def _versions(text: str) -> set[str]:
    """Version-like codes (0.14.5, v2.11.8), not dates or ordinals that many sections share."""
    return {code.lstrip("v") for code in identifiers(text) if re.fullmatch(r"v?\d+(?:\.\d+)+[a-z0-9]*", code)}


def _belongs(segment_heading: str | None, claim: str, under: str | None) -> bool:
    """May a claim use text a passage runs on into from this other section? Yes when the claim is
    written under that section's heading, or names its version ("v2.11.8: Fix mypy plugin")."""
    return same_heading(segment_heading, under) or bool(_versions(segment_heading or "") & _versions(claim))


def check_citations(answer: str, passages: list[str], sections: list[str] | None = None,
                    paths: set[str] | frozenset[str] = frozenset(),
                    contradicts: Callable[[list[tuple[str, str]]], list[bool]] | None = None,
                    calculated: Callable[[str], AbstractSet[str]] = lambda claim: frozenset()) -> list[CitationCheck]:
    """Check every cited sentence of `answer` against `passages` (passage id i is passages[i-1]).
    With `sections` (each passage's section path) and `paths` (every section path in their
    documents), a passage supports a claim only with its own section's text, plus any text it runs
    on into from the section the claim is written under. Without them, the whole passage counts.
    With `contradicts` ((passage text, sentence) pairs -> does the text say the opposite?), each
    supported sentence is also compared with its best-matching span of the cited passages, and
    marked "contradicted" when that span says otherwise.
    `calculated`: a sentence's words that no passage has to hold, the results of right calculations (rag.sums, rag.deadlines)."""
    split = [segments(p, s, paths) if sections and paths else [(None, p)]
             for p, s in zip(passages, sections or passages, strict=True)]
    split_words = [[(h, w, all_forms(w)) for h, t in parts for w in [content_words(t)]] for parts in split]
    results, spans = [], []
    for index, found in enumerate(_claims(answer)):
        claim, cited, under = found.text, found.ids, found.heading
        if under is None and _POINTER.fullmatch(claim):  # under a heading, it may be a section with nothing in it (failed_sections)
            continue
        words = content_words(_PREAMBLE.sub("", claim))
        worked_out = words & calculated(claim)
        if len(words) < MIN_WORDS or len(words - worked_out) < MIN_WORDS and not worked_out:
            continue
        words -= worked_out
        if worked_out and len(words) < MIN_WORDS and not any(map(_is_code, words)):
            words = set()  # "You need to ask by 21 September 2026", counted right: "need" alone is nothing to judge by
        allowed = [[h is None or under is None or _belongs(h, claim, under) for h, _ in parts] for parts in split]
        passage_words = [set().union(*(w for (h, w, _), ok in zip(parts, oks) if ok))
                         for parts, oks in zip(split_words, allowed)]
        passage_forms = [set().union(*(f for (h, _, f), ok in zip(parts, oks) if ok))
                         for parts, oks in zip(split_words, allowed)]
        scores = [overlap(words, pw, pf) if words else 1.0 for pw, pf in zip(passage_words, passage_forms, strict=True)]
        valid = [i for i in cited if 1 <= i <= len(passages)]
        score = max((scores[i - 1] for i in valid), default=0.0)
        best = max(range(len(scores)), key=scores.__getitem__) + 1 if scores else None
        best_score = scores[best - 1] if best else 0.0
        if worked_out and score < SUPPORTED and overlap(words, set().union(*passage_words), set().union(*passage_forms)) >= SUPPORTED:
            score = SUPPORTED  # what a calculation adds up may stand in several passages; it is to be compared anyway (rag.unsourced.loosely_cited)
        if score >= SUPPORTED:
            status, best = "supported", None
        elif best_score >= SUPPORTED and best_score >= score + MISCITED_MARGIN:
            status = "miscited"
        else:
            status, best = "unsupported", None
        supporting = sum(s >= SUPPORTED for s in scores)
        fix = None
        if status == "miscited":
            full = [i for i, s in enumerate(scores, 1) if s >= 1.0]
            if under:
                fix = _only([i for i in full if sections and _in_section(sections[i - 1], under)])
            elif supporting == 1:
                fix = best if best_score >= LONE_FIX else None
        results.append(CitationCheck(claim, cited, status, round(score, 2), best, round(best_score, 2),
                                     supporting, fix, index))
        if contradicts and status == "supported" and not worked_out:  # the inference model can't calculate
            texts = ["\n".join(t for (_, t), ok in zip(split[i - 1], allowed[i - 1]) if ok) for i in valid]
            spans.append((results[-1], best_span(claim, texts)))
    if spans and contradicts:
        for (check, span), flagged in zip(spans, contradicts([(span, check.claim) for check, span in spans]), strict=True):
            if flagged:
                check.status, check.evidence = "contradicted", span
    return results


def failed_sections(answer: str, checks: list[CitationCheck]) -> set[str]:
    """Headings (as check_citations reads them: citations and * stripped) of the sections where at
    least one sentence was checked and none is supported: the whole section is unbacked. qwen wrote
    "This is the latest version as of April 24th, 2025 [1]" under 28 httpcore releases whose
    passages held their real changes; no filler pattern names that, but no citation backs it."""
    claims = _claims(answer)
    supported: dict[str, bool] = {}
    for c in checks:
        heading = claims[c.index].heading
        if heading is not None:
            supported[heading] = supported.get(heading, False) or c.status == "supported"
    return {heading for heading, ok in supported.items() if not ok}


def claim_heading(heading: str) -> str:
    """A section heading as check_citations reads it."""
    return _CITATION.sub("", heading).strip(" *")


def _heading_key(heading: str) -> str:
    """'5. Attendance' and 'Attendance', '[2.0.11](https://...) (2022-01-30)' and '2.0.11 (2022-01-30)'
    compare equal: link targets, a leading ordinal, case and punctuation are ignored."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"^\s*\d+[.)]\s+", "", text)
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _in_section(section: str, heading: str) -> bool:
    key = _heading_key(heading)
    return bool(key) and any(_heading_key(part) == key for part in section.split(" > "))


def _only(ids: list[int]) -> int | None:
    return ids[0] if len(ids) == 1 else None


def correct_citations(answer: str, checks: list[CitationCheck]) -> tuple[str, int]:
    """Replace each miscited sentence's citation with the passage that is certainly right, and leave
    every other citation as written. "Certainly right" (check_citations' `fix`) means one passage
    contains every content word and code of the sentence, and it belongs to the section the sentence
    is written under, or, with no heading, it is the only passage that supports the sentence and has
    at least LONE_FIX of its words, with every number and code.

    The section rule matters: in a changelog answer a fix from 2.0.10, written under 2.0.11, matched
    2.0.10's passage fully. Switching the citation would have made a misplaced fact look checked,
    so such claims keep their flag. Returns (answer, citations corrected)."""
    fixes = {c.index: c.fix for c in checks if c.fix is not None}
    if not fixes:
        return answer, 0
    lines = answer.split("\n")
    for index, found in reversed(list(enumerate(_claims(answer)))):
        if index not in fixes:
            continue
        line = lines[found.line]
        for n, (start, end) in reversed(list(enumerate(found.spans))):
            if n:  # extra brackets of "[3][4]": dropped, with the space before them
                line = line[:start].rstrip(" ") + line[end:]
            else:
                line = line[:start] + f"[{fixes[index]}]" + line[end:]
        lines[found.line] = line
    return "\n".join(lines), len(fixes)
