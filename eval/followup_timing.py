"""Time of a follow-up end to end, as in the app: rewrite, search, concise answer. The rewrite is done by the
answer model and by a smaller one (default qwen2.5:3b), alternating, twice each, so both get a warm run.

    python -m eval.followup_timing <docs-dir> <db-dir> <ids> [rewrite-model]

<ids>: comma-separated conversation ids from eval/followups.jsonl. Rows are printed as JSON lines."""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path

from rag import RAGPipeline, Settings

ROOT = Path(__file__).resolve().parent


def main() -> None:
    docs, db, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    small = sys.argv[4] if len(sys.argv) > 4 else "qwen2.5:3b"
    with open(ROOT / "followups.jsonl", encoding="utf-8") as f:
        cases = [c for c in map(json.loads, f) if c["id"] in ids]
    for rewrite_model in ("", small, "", small):
        pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=docs, db_dir=db, entailment=False,
                                                   answer_cache=False, rewrite_model=rewrite_model))
        for case in cases:
            start = time.perf_counter()
            question = pipeline.standalone_question(case["question"], case["history"], case.get("answer"))
            rewritten = time.perf_counter()
            hits = pipeline.retrieve(question, pipeline.default_k("concise"))
            searched = time.perf_counter()
            pipeline.generate(question, hits, "concise")
            done = time.perf_counter()
            print(json.dumps({"rewrite_model": rewrite_model or pipeline.settings.llm_model, "id": case["id"],
                              "rewrite": round(rewritten - start, 1), "search": round(searched - rewritten, 1),
                              "answer": round(done - searched, 1), "total": round(done - start, 1),
                              "answer_tokens": pipeline.last_stats.tokens}), flush=True)


if __name__ == "__main__":
    main()
