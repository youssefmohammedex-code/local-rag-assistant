"""Shorter prompts (rag.prompts.compact_texts): faster, and are the answers as good?

Each question is answered twice per mode, with the full passages and with the compacted ones, from the same
search results, warm (the app's setting), temperature 0, seed 42. Which one goes first alternates, so neither
always gets the warmer cache. Per answer: prompt tokens, prompt-reading and writing time, the answer, and the
citation check (cited sentences whose passage supports them). Answers that differ are for reading by hand.

    python -m eval.compact_check <docs-dir> <db-dir> <questions.jsonl>... --out eval/results/compact_<set>.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from rag import RAGPipeline, Settings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs", type=Path)
    ap.add_argument("db", type=Path)
    ap.add_argument("questions", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["concise", "detailed"])
    args = ap.parse_args()
    base = dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, temperature=0.0, seed=42,
                               answer_cache=False, cold_calls=False)
    full = RAGPipeline(dataclasses.replace(base, compact_prompt=False))
    compact = RAGPipeline(dataclasses.replace(base, compact_prompt=True))
    compact.store, compact.entailment = full.store, full.entailment  # one index and one set of check models
    calls: list[dict] = []

    def record(pipeline: RAGPipeline) -> None:
        real = pipeline._llm.chat

        def chat(**request):
            for part in real(**request):
                if part.get("done"):
                    calls.append({"prompt_tokens": part.get("prompt_eval_count") or 0,
                                  "prompt_s": (part.get("prompt_eval_duration") or 0) / 1e9,
                                  "gen_tokens": part.get("eval_count") or 0,
                                  "gen_s": (part.get("eval_duration") or 0) / 1e9})
                yield part
        pipeline._llm.chat = chat  # type: ignore[method-assign]

    record(full)
    record(compact)
    questions = [json.loads(line) for path in args.questions for line in path.open(encoding="utf-8") if line.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        n = 0
        for q in questions:
            for mode in args.modes:
                hits = full.retrieve(q["question"], full.default_k(mode))
                order = [("full", full), ("compact", compact)]
                for name, pipeline in order if n % 2 == 0 else order[::-1]:
                    calls.clear()
                    start = time.perf_counter()
                    answer = pipeline.generate(q["question"], hits, mode)
                    wall = time.perf_counter() - start
                    checks = full.check_citations(answer, hits)
                    row = {"question": q["question"], "mode": mode, "variant": name, "wall": round(wall, 1),
                           "calls": list(calls), "answer": answer,
                           "expected_text": q.get("expected_text"),
                           "expected_in_cited": any(q.get("expected_text", "\0").lower() in hits[i - 1].text.lower()
                                                    for c in checks for i in c.cited if 0 < i <= len(hits)),
                           "cited_sentences": len(checks),
                           "supported": sum(c.status == "supported" for c in checks)}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    prompt = sum(c["prompt_tokens"] for c in calls)
                    print(f"{mode:8} {name:7} {wall:5.0f}s prompt {prompt:5} tok  "
                          f"{row['supported']}/{row['cited_sentences']} supported  {q['question'][:50]}", flush=True)
                n += 1


if __name__ == "__main__":
    main()
