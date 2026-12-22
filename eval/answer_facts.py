"""Do ordinary answers keep every fact asked for, and how much do they pad?

Each question lists the facts its answer must have, as patterns written from the documents before any answer
was generated. For each answer: facts found, words, tokens written and the cited sentences the citation check
flags. A pattern can match a wrong sentence, so read the answers too (they are saved with --out).

    python -m eval.answer_facts --docs ../gen/docs --db ../gen/db --set gen --out facts_gen.jsonl
    python -m eval.answer_facts --questions eval/q_facts_confirm.jsonl --docs data/docs/sample --db data/chroma_eval/sample --set sample
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
from pathlib import Path

from rag import RAGPipeline, Settings


def missing_facts(answer: str, facts: list[str]) -> list[str]:
    return [f for f in facts if not re.search(f, answer, re.IGNORECASE)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=Path(__file__).parent / "q_facts.jsonl")
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--set", required=True, help="only the questions about this document set (gen, pdf or sample)")
    parser.add_argument("--out", type=Path, help="append the answers to this file")
    args = parser.parse_args()

    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, answer_cache=False,
                                               entailment=False))
    rows = [json.loads(line) for line in args.questions.open(encoding="utf-8")]
    total = dict.fromkeys(("answers", "found", "facts", "words", "tokens", "cited", "flagged"), 0)
    for q in (r for r in rows if r["docs"] == args.set):
        hits = pipeline.retrieve(q["question"])
        answer = pipeline.generate(q["question"], hits)
        missing = missing_facts(answer, q["facts"])
        checks = pipeline.check_citations(answer, hits)
        row = {"answers": 1, "found": len(q["facts"]) - len(missing), "facts": len(q["facts"]),
               "words": len(answer.split()), "tokens": pipeline.last_stats.tokens, "cited": len(checks),
               "flagged": sum(c.status != "supported" for c in checks)}
        total = {k: v + row[k] for k, v in total.items()}
        print(f"{row['found']}/{row['facts']} facts, {row['words']:3} words | {q['question']}"
              + (f" | missing: {missing}" if missing else ""), flush=True)
        if args.out:
            with args.out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"question": q["question"], "answer": answer, **row}, ensure_ascii=False) + "\n")
    print(total)


if __name__ == "__main__":
    main()
