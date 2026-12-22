"""Does search find the passage that answers a question asked in other words than the document's?

Each question comes with the exact text that answers it, copied from the document before any search was run.
A question counts as found when the passages handed to the model hold all of that text. No answer is written.
A missed text doesn't mean a wrong answer: another passage often answers too. A change that found 2 more texts
made the answers worse, so read real answers as well (docs/EVALUATION.md, "Questions in other words").

    python -m eval.paraphrase_search --docs ../gen/docs --db ../gen/db --set gen
    python -m eval.paraphrase_search --questions eval/q_paraphrased_heldout.jsonl --docs ../gen/docs --db ../gen/db --set gen
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from pathlib import Path

from rag import RAGPipeline, Settings


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=Path(__file__).parent / "q_paraphrased.jsonl")
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--set", required=True, help="only the questions about this document set (gen, pdf or sample)")
    parser.add_argument("--out", type=Path, help="append one line per question to this file")
    args = parser.parse_args()

    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, answer_cache=False,
                                               entailment=False))
    rows = [r for r in map(json.loads, args.questions.open(encoding="utf-8")) if r["docs"] == args.set]
    found = 0
    for q in rows:
        hits = pipeline.retrieve(q["question"])
        texts = [flat(h.text) for h in hits]
        ranks = [next((i for i, t in enumerate(texts, 1) if flat(x) in t), None) for x in q["texts"]]
        found += None not in ranks
        print(f"{'found ' if None not in ranks else 'MISSED'} at {ranks} of {len(hits)} | {q['question']}", flush=True)
        if args.out:
            with args.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"question": q["question"], "ranks": ranks, "passages": len(hits)}, ensure_ascii=False) + "\n")
    print(f"{found} of {len(rows)} found")


if __name__ == "__main__":
    main()
