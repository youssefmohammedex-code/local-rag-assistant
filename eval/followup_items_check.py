"""Follow-ups that point at an item of a long answer ("the sixth one"), or at an answer before the last one.

For each conversation in eval/followups_items.jsonl the follow-up is rewritten as the app does, then checked:
- resolved: the rewrite names the right item ("target", a regular expression; "!x" means it must NOT name x, for
  topic switches, where the rewrite must leave the question alone);
- rank: where the expected passage is in the search results (None = not retrieved), for the follow-up as typed, the
  rewrite, and a standalone question written by hand.

    python -m eval.followup_items_check <docs-set> <docs-dir> <db-dir> <dev|heldout> --out FILE [--last-only]

--last-only hides every answer but the last from the rewrite. <docs-set> is "gen" or "pdf", the collections of the
generalization test (docs/EVALUATION.md)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import time
from pathlib import Path

from eval.run_eval import rank_of_expected
from rag import RAGPipeline, Settings

CASES = Path(__file__).resolve().parent / "followups_items.jsonl"


def is_resolved(target: str, rewrite: str) -> bool:
    if target.startswith("!"):
        return not re.search(target[1:], rewrite, re.I)
    return bool(re.search(target, rewrite, re.I))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("docs_set", choices=("gen", "pdf"))
    parser.add_argument("docs", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("split", choices=("dev", "heldout"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--last-only", action="store_true")
    args = parser.parse_args()
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, entailment=False,
                                               answer_cache=False))
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    with open(args.out, "a", encoding="utf-8", newline="\n") as results:
        for case in cases:
            if case["docs"] != args.docs_set or case["split"] != args.split:
                continue
            question, answers = case["question"], case["answers"]
            start = time.perf_counter()
            if args.last_only:
                searched = pipeline.standalone_question(question, case["history"], answers[-1])
            else:
                searched = pipeline.standalone_question(question, case["history"], answers[-1], answers[:-1])
            seconds = round(time.perf_counter() - start, 1)
            ranks = {name: rank_of_expected(pipeline.retrieve(text), None, None, case["expected_text"])
                     for name, text in (("raw", question), ("rewrite", searched), ("standalone", case["standalone"]))}
            row = {"id": case["id"], "kind": case["kind"], "resolved": is_resolved(case["target"], searched), **ranks,
                   "seconds": seconds, "question": question, "searched": searched}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            results.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
