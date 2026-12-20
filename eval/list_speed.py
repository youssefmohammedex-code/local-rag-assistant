"""Shorter prompts for list answers: faster, and are the answers as good?

Each question is answered once per variant from the same search results, warm, temperature 0, seed 42. The order of
the variants rotates, and the model is unloaded and loaded again between answers, so no variant is helped by a prompt
Ollama cached for the one before it. Per answer: coverage of the expected items, headings, citation check, tokens and times.

    full    every passage in full
    own     text a passage borrowed from a section that is shown too is left out (rag.prompts.list_texts)
    chosen  own, and only the passages of the list the chooser picked (rag.lists.CHOSEN_LIST_ONLY)

    python -m eval.list_speed <docs-dir> <db-dir> <questions.jsonl>... --out FILE [--set gen] [--suite] [--variants ...]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from pathlib import Path

from eval.list_answers import SUITE, coverage
from rag import RAGPipeline, Settings, lists
from rag.filler import filler_headings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docs", type=Path)
    ap.add_argument("db", type=Path)
    ap.add_argument("questions", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", help="only questions whose \"docs\" field is this")
    ap.add_argument("--suite", action="store_true", help="only the questions of eval.list_answers.SUITE")
    ap.add_argument("--variants", nargs="+", default=["full", "own", "chosen"])
    ap.add_argument("--quiet", action="store_true", help="print no scores (held-out runs before the design is final)")
    args = ap.parse_args()
    base = dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, temperature=0.0, seed=42,
                               answer_cache=False, cold_calls=False)
    pipeline = RAGPipeline(base)
    calls: list[dict] = []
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
    suite = {q for questions in SUITE.values() for q in questions}
    rows = [json.loads(line) for path in args.questions for line in path.open(encoding="utf-8-sig") if line.strip()]
    rows = [r for r in rows if (not args.set or r.get("docs") == args.set) and (not args.suite or r["question"] in suite)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8", newline="\n") as out:
        for n, q in enumerate(rows):
            hits = pipeline.retrieve(q["question"])
            turn = n % len(args.variants)
            for name in args.variants[turn:] + args.variants[:turn]:
                pipeline.settings = dataclasses.replace(base, compact_prompt=name != "full")
                lists.CHOSEN_LIST_ONLY = name == "chosen"
                # Ollama keeps several earlier prompts cached, so another prompt in between isn't enough:
                # unload the model, then load it again before the clock starts.
                pipeline._llm.generate(model=base.llm_model, prompt="", keep_alive=0)
                deadline = time.monotonic() + 60
                while any(m.model == base.llm_model for m in pipeline._llm.ps().models):
                    if time.monotonic() > deadline:
                        raise SystemExit("The model stays loaded: another program is using it. Run this alone.")
                    time.sleep(0.5)
                pipeline._llm.generate(model=base.llm_model, prompt="", keep_alive=base.keep_alive,
                                       options={"num_ctx": base.num_ctx})
                calls.clear()
                start = time.perf_counter()
                answer = pipeline.generate(q["question"], hits)
                wall = time.perf_counter() - start
                if any(c["prompt_tokens"] > 1000 and c["prompt_tokens"] / max(c["prompt_s"], 0.01) > 150 for c in calls):
                    raise SystemExit("A prompt was read from Ollama's cache: the timings would be wrong.")
                checks = pipeline.check_citations(answer, hits)
                row = {"question": q["question"], "variant": name, "wall": round(wall, 1), "calls": list(calls),
                       "coverage": round(coverage(answer, q["expected_items"]), 3),
                       "headings": len(re.findall(r"(?m)^#{1,6} ", answer)), "filler_left": len(filler_headings(answer)),
                       "cited_sentences": len(checks), "supported": sum(c.status == "supported" for c in checks),
                       "answer": answer}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print("answered" if args.quiet else
                      f"{name:7} {wall:4.0f}s prompt {sum(c['prompt_tokens'] for c in calls):5} tok, written "
                      f"{sum(c['gen_tokens'] for c in calls):4} in {len(calls)} calls, coverage {row['coverage']:4.0%}, "
                      f"{row['supported']}/{row['cited_sentences']} supported | {q['question'][:50]}", flush=True)


if __name__ == "__main__":
    main()
