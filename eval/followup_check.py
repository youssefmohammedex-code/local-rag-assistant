"""Follow-up questions: does the search find the expected passage when the question leans on the conversation?

For each conversation in eval/followups.jsonl the expected passage's rank (1 = first, None = not retrieved) is
measured four ways: the follow-up as typed (raw), the previous question pasted in front of it (concat), the
model's rewrite (rag/followup.py, what the app does) and a standalone question written by hand. "standalone"
rows are topic switches: the rewrite must leave them working.

    python eval/followup_check.py <docs-set> <docs-dir> <db-dir> <dev|heldout>

<docs-set> picks the conversations written for that document collection ("gen", "pdf" or "sample"). Rows are
appended to eval/results/followups_<split>.jsonl; the document collections are listed in docs/EVALUATION.md."""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

from eval.run_eval import rank_of_expected
from rag import RAGPipeline, Settings

ROOT = Path(__file__).resolve().parent


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    name, docs, db, split = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=docs, db_dir=db, entailment=False))
    out = ROOT / "results" / f"followups_{split}.jsonl"
    with open(ROOT / "followups.jsonl", encoding="utf-8") as cases, open(out, "a", encoding="utf-8") as results:
        for line in cases:
            case = json.loads(line)
            if case["docs"] != name or case["split"] != split:
                continue
            start = time.perf_counter()
            rewrite = pipeline.standalone_question(case["question"], case["history"])
            seconds = round(time.perf_counter() - start, 2)
            ranks = {cond: rank_of_expected(pipeline.retrieve(q), None, None, case["expected_text"])
                     for cond, q in (("raw", case["question"]),
                                     ("concat", case["history"][-1] + " " + case["question"]),
                                     ("rewrite", rewrite), ("standalone", case["standalone"]))}
            row = {"id": case["id"], "kind": case["kind"], **ranks, "seconds": seconds, "searched": rewrite}
            print(json.dumps(row, ensure_ascii=False))
            results.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
