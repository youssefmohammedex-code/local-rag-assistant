"""Questions about one release ("List all the kinds of changes in httpcore 0.13.0."): is that release's own list
among the two candidate lists, and is it the one the chooser picks? One question per release with 2+ sub-sections,
in every changelog of the test corpora (eval/generalization/q_release_lists.jsonl).

    python -m eval.release_lists <docs-dir> <db-dir> --set gen --split dev --out FILE [--quiet] [--questions FILE]

--questions eval/generalization/q_release_places.jsonl: releases named by their place ("the latest pydantic
release"), each written down by hand.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from rag import RAGPipeline, Settings

QUESTIONS = Path(__file__).parent / "generalization" / "q_release_lists.jsonl"


def inside(path: str, release: str) -> bool:
    return path == release or path.startswith(release + " > ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs", type=Path)
    ap.add_argument("db", type=Path)
    ap.add_argument("--set", required=True, help='the "docs" field of the questions to run')
    ap.add_argument("--split", required=True, choices=["dev", "heldout"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--quiet", action="store_true", help="print no results (held-out runs before the design is final)")
    ap.add_argument("--questions", type=Path, default=QUESTIONS)
    args = ap.parse_args()
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, temperature=0.0, seed=42,
                                               answer_cache=False, entailment=False))
    rows = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    rows = [r for r in rows if r["docs"] == args.set and r["split"] == args.split]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as out:
        for r in rows:
            pipeline.retrieve(r["question"])
            lists = pipeline._list_plans.get(r["question"], [])
            choice = pipeline.choose_list(r["question"])
            offered = [lst[1] for lst in lists if lst[0] == r["source"]]
            row = {"question": r["question"], "release": r["path"], "lists": [lst[1] for lst in lists],
                   "offered": any(inside(p, r["path"]) for p in offered),
                   "chosen": None if choice is None else lists[choice][1],
                   "right": choice is not None and lists[choice][0] == r["source"] and inside(lists[choice][1], r["path"])}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print("done" if args.quiet else f"offered {row['offered']!s:5} right {row['right']!s:5} | {r['question']}", flush=True)


if __name__ == "__main__":
    main()
