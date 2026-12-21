"""Text from outside the chosen list in a list answer's passages, with no model call: for each question about one
release (eval/generalization/q_release_lists.jsonl), the passages the answer would be given once that release's list
is chosen, and how many of their lines come from no section of the release. A passage is cut to a fixed size, so a
short section's passage runs on into the sections after it, another release's included (rag.lists.outside_list).
Compares the passages shown with and without leaving out that run-on text. Also counts how many of the release's
own list lines ("- ...", "* ...") the passages show in full, and the characters the model reads.

    python -m eval.run_on_text <docs-dir> <db-dir> --set gen --split dev --out FILE
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from rag import RAGPipeline, Settings
from rag.citations import segments
from rag.prompts import list_texts

QUESTIONS = Path(__file__).parent / "generalization" / "q_release_lists.jsonl"


def inside(path: str, release: str) -> bool:
    return path == release or path.startswith(release + " > ")


def foreign_lines(texts: list[str], allowed: set[str]) -> list[str]:
    """Lines of `texts` found in no passage of the release. A last line cut short (" …") counts as found when a line
    of the release starts with it; the notes compact_texts writes for repeated lines are skipped."""
    found = []
    for text in texts:
        for line in (x.strip() for x in text.split("\n")):
            if not line or line.startswith("(… ") or line in allowed:
                continue
            if line.endswith("…") and any(a.startswith(line.rstrip("… ")) for a in allowed):
                continue
            found.append(line)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs", type=Path)
    ap.add_argument("db", type=Path)
    ap.add_argument("--set", required=True, help='the "docs" field of the questions to run')
    ap.add_argument("--split", required=True, choices=["dev", "heldout"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, answer_cache=False,
                                               entailment=False))
    rows = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    rows = [r for r in rows if r["docs"] == args.set and r["split"] == args.split]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as out:
        for r in rows:
            hits = pipeline.retrieve(r["question"])
            plan = pipeline._list_plans.get(r["question"], [])
            choice = next((i for i, lst in enumerate(plan) if lst[0] == r["source"] and inside(lst[1], r["path"])), None)
            if choice is None:
                row = {"question": r["question"], "offered": False}
            else:
                ids, _, outside = pipeline.list_passages(r["question"], hits, choice, pipeline.list_items(r["question"], hits))
                shown, paths = [hits[i - 1] for i in ids], pipeline.section_paths(hits)
                stored = pipeline.store._collection.get(where={"source": r["source"]}, include=["documents", "metadatas"])
                # The release's text: each of its passages up to where it runs on into another section.
                allowed = {line.strip() for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)
                           if inside(section := meta.get("section", ""), plan[choice][1])
                           for line in segments(text, section, paths)[0][1].split("\n")}
                before = foreign_lines(list_texts(shown, ids, paths), allowed)
                texts = list_texts(shown, ids, paths, outside)
                after = foreign_lines(texts, allowed)
                # How much of the release the model reads: its own list lines ("- ...", "* ...") shown in full.
                changes = {line for line in allowed if line.startswith(("- ", "* "))}
                seen = {line.strip() for text in texts for line in text.split("\n")}
                row = {"question": r["question"], "offered": True, "list": plan[choice][1], "passages": len(ids),
                       "foreign_before": len(before), "foreign_after": len(after), "after": after,
                       "changes": len(changes), "changes_shown": len(changes & seen), "chars": sum(map(len, texts))}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{row.get('foreign_before', '-')!s:>3} -> {row.get('foreign_after', '-')!s:>3} | {r['question']}", flush=True)


if __name__ == "__main__":
    main()
