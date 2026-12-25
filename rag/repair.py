"""Repairing list answers: sections the model left as filler, copied from another item, skipped, or wrote
without a citation that checks out are regenerated from their own passages (see rag.filler for how
filler is recognized, and docs/EVALUATION.md for the measurements)."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterator
from typing import TYPE_CHECKING

from rag.citations import best_heading_match, claim_heading, failed_sections, same_heading, segments
from rag.filler import duplicate_headings, filler_headings, insert_sections, is_filler, splice
from rag.filler import sections as answer_sections
from rag.lists import NOT_COVERED_HEADING, ListItem
from rag.store import Hit
from rag.versions import OTHER_VERSIONS_HEADING

if TYPE_CHECKING:
    from rag.citations import CitationCheck
    from rag.prompts import Conversation

REPAIR_QUESTION = "What does each of these sections of the documents say?"
REPAIR_ITEMS_PER_CALL = 8  # filler sections regenerated per model call


def follows_list(headings: list[str], items: list[ListItem]) -> bool:
    """Is the answer enumerating this list: are most of its headings items of it? Only then are
    missing items "skipped". An answer may rightly use other headings, like the FAQ questions
    written inside orjson's "Questions" section, and then the list's names are not missing."""
    def norm(text: str) -> str:
        return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())
    names = {norm(item.name) for item in items}
    matched = sum(norm(h) in names for h in headings)  # exact: "Example" must not match "Run the upgraded example"
    return matched >= 3 and matched / len(headings) > 0.5  # one "Questions" heading is not enumerating a list


def plain_name(name: str) -> str:
    """A section name without square brackets: Keep-a-Changelog headings like "[0.17.1] - 2021-04-29"
    made the model write passage ids ("### [26]") as headings."""
    return re.sub(r"\s+", " ", name.replace("[", "").replace("]", "")).strip()


def repair_instructions(items: list[ListItem]) -> str:
    names = "\n".join(f"### {plain_name(item.name)}" for item in items)
    return ("For each of these sections, in this order, write its heading exactly as given and under it "
            "1-3 bullet points with the main points of the passages from that section:\n"
            f"{names}\nUse only the passages from that section. Do not add any other headings or an introduction.")


def fix_item_citations(body: str, passages: list[int]) -> str:
    """Citations in a regenerated section must be that section's passages. Others (often a pull
    request number like [#700] copied as [700]) become its passage if it has one, else are dropped.
    A section regenerated from one passage can only say what that passage says, so its uncited
    bullets get that citation and a lone "[34]" line after them is removed (the model left 213 of
    378 bullets uncited)."""
    def fix(match: re.Match) -> str:
        ids = [int(n) for n in re.findall(r"\d+", match.group(1))]
        if all(i in passages for i in ids):
            return match.group(0)
        return f"[{passages[0]}]" if len(passages) == 1 else ""
    body = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", fix, body)
    if len(passages) != 1:
        return body
    lines = [line for line in body.split("\n") if not re.fullmatch(r"\s*\[\d+\]\s*", line)]
    cite = f"[{passages[0]}]"
    return "\n".join(line if not re.match(r"\s*[-*] ", line) or re.search(r"\[\d+\]", line)
                     else f"{line.rstrip()} {cite}" for line in lines)


class FillerRepair:
    """The repair step of RAGPipeline (a mixin: it uses the pipeline's list plans, model calls and
    citation check)."""

    # Provided by RAGPipeline and ListAnswers.
    _answered_lists: dict[str, tuple | None]

    if TYPE_CHECKING:
        def list_items(self, question: str, hits: list[Hit], lists: list | None = None) -> list[ListItem]: ...
        def check_citations(self, answer: str, hits: list[Hit], meaning: bool = True) -> list[CitationCheck]: ...
        def section_paths(self, hits: list[Hit]) -> set[str]: ...
        def _request(self, question: str, hits: list[Hit], mode: str | None, ids: list[int] | None = None,
                     instructions: str | None = None, conversation: Conversation | None = None) -> dict: ...
        def _stream_call(self, request: dict) -> Iterator[str]: ...

    def repair_filler(self, question: str, hits: list[Hit], answer: str) -> tuple[str, int]:
        """Regenerate the sections of a list answer that are only filler (see rag.filler), without
        the question that triggered it: a few sections per call, each call seeing only those
        sections' passages under their real ids, cut to the section's own text (a passage runs on
        into the next sections, and the model mixed a neighbouring release's changes in). Returns
        (answer, sections repaired or added). A section is kept as it was if it can't be matched to
        a list item or its new text is filler again.

        Sections the answer skipped are written the same way, when it is clear which list the
        answer was for: given 35 charset-normalizer releases with passages, the model wrote only 11
        and skipped all 24 of the 3.x releases at the top. They are inserted in document order.

        So are sections none of whose citations checks out (rag.citations.failed_sections), with one
        more condition: the new text replaces the old only if at least one of its sentences is
        supported, so a section the check merely misreads is never made worse."""
        items = self.list_items(question, hits)
        todo: list[tuple[str | None, ListItem]] = []  # (heading in the answer, or None if skipped)
        filler = filler_headings(answer)
        copies = [h for h in duplicate_headings(answer) if h not in filler]
        # Judged on the draft as written. Judging after citation correction was tried and reverted: it
        # missed drafts that put a release's changes under its neighbour's heading (correction can renumber
        # a citation but not move a sentence), and dotenv fell from 84/87 supported to 74/84.
        failed = failed_sections(answer, self.check_citations(answer, hits, meaning=False)) if items else set()
        unbacked = [h for h, _, _ in answer_sections(answer)
                    if claim_heading(h) in failed and h not in filler and h not in copies]
        for written_heading in filler + copies + unbacked:
            match = best_heading_match([i.name for i in items], written_heading)
            item = items[match] if match is not None else None
            if item and all(item is not other for _, other in todo):
                todo.append((written_heading, item))
        answered = self._answered_lists.get(question)
        answered_items = self.list_items(question, hits, lists=[answered]) if answered else []
        written_headings = [h for h, _, _ in answer_sections(answer) if h not in (NOT_COVERED_HEADING, OTHER_VERSIONS_HEADING)]
        if follows_list(written_headings, answered_items):
            for item in answered_items:
                if not any(same_heading(item.name, h) for h in written_headings):
                    todo.append((None, item))
        if not todo:
            return answer, 0
        paths = self.section_paths(hits)
        bodies: dict[str, str] = {}
        added: list[tuple[str, str]] = []
        for start in range(0, len(todo), REPAIR_ITEMS_PER_CALL):
            batch = todo[start:start + REPAIR_ITEMS_PER_CALL]
            ids = sorted({i for _, item in batch for i in item.passages})
            shown = [dataclasses.replace(hits[i - 1], text=segments(hits[i - 1].text, hits[i - 1].section, paths)[0][1])
                     for i in ids]
            request = self._request(REPAIR_QUESTION, shown, "detailed", ids=ids,
                                    instructions=repair_instructions([item for _, item in batch]))
            text = "".join(self._stream_call(request))
            written = [(h, text[s:e]) for h, s, e in answer_sections(text)]
            for heading, item in batch:
                body = next((b for h, b in written if same_heading(h, plain_name(item.name))), None)
                if body is None:  # "### [26]": the model wrote the section's passage id as its heading
                    body = next((b for h, b in written if re.fullmatch(r"\[?(\d+)\]?", h.strip())
                                 and int(h.strip("[] ")) in item.passages), None)
                if body is not None and not is_filler(body):
                    body = fix_item_citations(body, item.passages)
                    if heading in unbacked and not any(
                            c.status == "supported"
                            for c in self.check_citations(f"### {heading}\n{body}", hits, meaning=False)):
                        continue
                    if heading is None:
                        added.append((item.name, body))
                    else:
                        bodies[heading] = body
        answer = splice(answer, bodies)
        if added:
            answer = insert_sections(answer, added, [i.name for i in answered_items], same_heading,
                                     before=(NOT_COVERED_HEADING, OTHER_VERSIONS_HEADING))
        return answer, len(bodies) + len(added)
