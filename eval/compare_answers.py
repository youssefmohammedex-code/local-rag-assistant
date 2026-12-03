"""Flag answers that got shorter between two benchmark runs.

The citation check scores what an answer says, not what it leaves out: in 1.1.0 the
charset-normalizer Changelog section went from 13 correct bullets to 6 correct bullets and its
score did not move. This compares two eval/list_answers result files question by question and
section by section, and flags every section that disappeared, lost list items or lost a large
share of its words, so a shorter answer is seen without reading every answer by hand.

    python -m eval.compare_answers eval/results/list_answers_gen_answers.jsonl \
        eval/results/list_answers_v111_gen_answers.jsonl

Exit status is 1 when anything is flagged, so it can gate a release check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from rag.filler import sections

# A section is flagged when it keeps less than this share of its words (citations not counted).
# Rewording moves a section's length by a few tens of percent; losing half of it is lost content.
MIN_WORD_SHARE = 0.6
_ITEM = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+\S")
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


@dataclass
class Shrink:
    question: str
    heading: str
    reason: str


def heading_key(heading: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", _CITATION.sub("", heading).lower()).split())


def section_sizes(answer: str) -> dict[str, tuple[int, int]]:
    """{heading key: (list items, words)} for every section. Text before the first heading counts
    as the section ''. A heading written twice keeps its first section."""
    found = sections(answer)
    # The first body starts after its heading line; the text before that line is the preamble.
    head = answer[:answer.rfind("\n", 0, found[0][1]) + 1] if found else answer
    parts = [("", head)] if head.strip() else []
    parts += [(h, answer[s:e]) for h, s, e in found]
    sizes: dict[str, tuple[int, int]] = {}
    for heading, body in parts:
        sizes.setdefault(heading_key(heading), (len(_ITEM.findall(body)), len(_CITATION.sub("", body).split())))
    return sizes


def shrinks(question: str, old: str, new: str) -> list[Shrink]:
    """Sections of `old` that are missing from `new`, have fewer list items, or kept less than
    MIN_WORD_SHARE of their words."""
    before, after = section_sizes(old), section_sizes(new)
    found = []
    for key, (items, words) in before.items():
        if key not in after:
            if key:  # the text before the first heading may legitimately go
                found.append(Shrink(question, key, "section missing"))
            continue
        new_items, new_words = after[key]
        if new_items < items:
            found.append(Shrink(question, key, f"list items {items} -> {new_items}"))
        elif words and new_words < MIN_WORD_SHARE * words:
            found.append(Shrink(question, key, f"words {words} -> {new_words}"))
    return found


def load(path: Path) -> dict[str, str]:
    """{question: answer of its first run}. Takes the file eval/list_answers writes."""
    answers: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            answers.setdefault(row["question"], row["answer"])
    return answers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path, help="answers file of the earlier run")
    parser.add_argument("new", type=Path, help="answers file of the later run")
    args = parser.parse_args(argv)
    old, new = load(args.old), load(args.new)
    common = [q for q in old if q in new]
    found = [s for q in common for s in shrinks(q, old[q], new[q])]
    print(f"{len(common)} question(s) in both runs, {sum(old[q] != new[q] for q in common)} answer(s) changed, "
          f"{len(found)} section(s) shorter")
    for s in found:
        print(f"- {s.question}\n    {s.heading or '(before the first heading)'}: {s.reason}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
