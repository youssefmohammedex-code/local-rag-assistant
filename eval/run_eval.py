"""Benchmark retrieval (and optionally answer quality) across chunking configurations.

Usage:
    python -m eval.run_eval                       # retrieval metrics only (fast)
    python -m eval.run_eval --judge               # also LLM-judged faithfulness/correctness
    python -m eval.run_eval --sizes 300 600 1000 --questions eval/questions.jsonl
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import statistics
import time
from pathlib import Path

from rag.config import ROOT, Settings
from rag.pipeline import RAGPipeline
from rag.store import Hit

RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_PROMPT = """You are grading a question-answering system. Reply with JSON only:
{{"faithful": true/false, "correct": true/false}}

"faithful" = every claim in the ANSWER is supported by the CONTEXT.
"correct" = the ANSWER agrees with the REFERENCE (if the reference is empty, use your best judgement).

CONTEXT:
{context}

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}
"""


def load_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rank_of_expected(hits: list[Hit], expected_source: str | None, expected_page: int | None = None,
                     expected_text: str | None = None) -> int | None:
    """1-based rank of the first relevant hit. Document-level by default; passage-level when
    `expected_text` is given (the hit must contain it). Document-level alone saturates quickly:
    with few documents almost every query 'finds the right document'."""
    for rank, hit in enumerate(hits, start=1):
        if expected_source and not hit.source.endswith(expected_source):
            continue
        if expected_page is not None and hit.page != expected_page:
            continue
        if expected_text and expected_text.lower() not in hit.text.lower():
            continue
        return rank
    return None


def coverage(hits: list[Hit], expected_items: list[str]) -> float:
    """Share of the items a complete answer must mention that appear in any retrieved passage.
    This is the metric for broad questions ("list every module"), where one relevant hit isn't enough."""
    context = "\n".join(h.text for h in hits).lower()
    return sum(item.lower() in context for item in expected_items) / len(expected_items)


def judge(pipeline: RAGPipeline, question: str, reference: str, answer: str, hits: list[Hit],
          judge_model: str | None = None) -> dict:
    context = "\n\n".join(h.text for h in hits)
    response = pipeline._llm.chat(
        model=judge_model or pipeline.settings.llm_model,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            context=context, question=question, reference=reference, answer=answer)}],
        format="json",
        options={"temperature": 0},
    )
    try:
        verdict = json.loads(response["message"]["content"])
        return {"faithful": bool(verdict.get("faithful")), "correct": bool(verdict.get("correct"))}
    except (json.JSONDecodeError, AttributeError):
        return {"faithful": False, "correct": False}


def evaluate_config(settings: Settings, questions: list[dict], k: int, use_judge: bool, reingest: bool,
                    judge_model: str | None = None, mode: str = "concise") -> dict:
    pipeline = RAGPipeline(settings)
    if reingest or pipeline.store.count() == 0:
        n_chunks = pipeline.ingest(reset=True).chunks
    else:
        n_chunks = pipeline.store.count()

    ranks, latencies, faithful, correct, gen_seconds, log = [], [], [], [], [], []
    coverages, context_chars = [], []
    for q in questions:
        start = time.perf_counter()
        hits = pipeline.retrieve(q["question"], k)
        latencies.append(time.perf_counter() - start)
        context_chars.append(sum(len(h.text) for h in hits))
        if q.get("expected_items"):
            coverages.append(coverage(hits, q["expected_items"]))
            ranks.append(None)
        else:
            ranks.append(rank_of_expected(hits, q.get("expected_source"), q.get("expected_page"),
                                          q.get("expected_text")))
        if use_judge:
            start = time.perf_counter()
            answer = pipeline.generate(q["question"], hits, mode=mode)
            gen_seconds.append(time.perf_counter() - start)
            verdict = judge(pipeline, q["question"], q.get("reference_answer", ""), answer, hits, judge_model)
            faithful.append(verdict["faithful"])
            correct.append(verdict["correct"])
            log.append({"llm": settings.llm_model, "chunk_size": settings.chunk_size,
                        "question": q["question"], "reference": q.get("reference_answer", ""),
                        "answer": answer, **verdict, "seconds": round(gen_seconds[-1], 1)})

    n = len(questions)
    row = {
        "llm": settings.llm_model,
        "retrieval": settings.retrieval,
        "rerank": settings.rerank or "off",
        "expand": "on" if settings.expand_lists else "off",
        "chunk_size": settings.chunk_size,
        "overlap": settings.chunk_overlap,
        "chunks": n_chunks,
        "hit@1": sum(r == 1 for r in ranks) / n,
        f"hit@{k}": sum(r is not None for r in ranks) / n,
        "MRR": sum(1 / r for r in ranks if r) / n,
        "retrieval_ms": 1000 * statistics.mean(latencies),
        "context_chars": statistics.mean(context_chars),
    }
    if coverages:  # broad questions: report coverage instead of rank metrics
        for key in ("hit@1", f"hit@{k}", "MRR"):
            row.pop(key)
        row["coverage"] = statistics.mean(coverages)
        row["per_question"] = " ".join(f"{c:.0%}" for c in coverages)
    if use_judge:
        row["faithfulness"] = sum(faithful) / n
        row["correctness"] = sum(correct) / n
        row["answer_s"] = statistics.mean(gen_seconds)
    row["_log"] = log
    return row


def write_results(rows: list[dict], meta: str, name: str = "results") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Every generated answer with its verdict, so the judge can be checked by hand.
    answers = [entry for r in rows for entry in r.pop("_log", [])]
    if answers:
        with (RESULTS_DIR / f"{name}_answers.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in answers)
    with (RESULTS_DIR / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    header = "| " + " | ".join(rows[0].keys()) + " |"
    sep = "|" + "---|" * len(rows[0])
    body = ["| " + " | ".join(fmt(v) for v in r.values()) + " |" for r in rows]
    (RESULTS_DIR / f"{name}.md").write_text("\n".join([meta, "", header, sep, *body, ""]), encoding="utf-8")
    print("\n".join([header, sep, *body]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--sizes", type=int, nargs="+", default=[300, 600, 1000])
    parser.add_argument("--overlap-ratio", type=float, default=0.15)
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--judge", action="store_true", help="also grade generated answers with the LLM")
    parser.add_argument("--reingest", action="store_true", help="rebuild every index even if it exists")
    parser.add_argument("--models", nargs="+", help="compare these LLMs (default: the configured one)")
    parser.add_argument("--judge-model", help="grade every model with this one LLM, for a fair comparison")
    parser.add_argument("--mode", default="concise", choices=["concise", "detailed"], help="answer mode to evaluate")
    parser.add_argument("--out", default="results", help="output file name (without extension)")
    parser.add_argument("--retrieval", nargs="+", default=None, choices=["hybrid", "vector"],
                        help="compare retrieval methods (default: the configured one)")
    parser.add_argument("--expand", nargs="+", default=None, choices=["on", "off"],
                        help="compare list-question expansion on/off (default: the configured one)")
    parser.add_argument("--rerank", nargs="+", default=None, choices=["off", "minilm", "bge"],
                        help="compare cross-encoder re-rankers (default: the configured one)")
    parser.add_argument("--rerank-pool", type=int, nargs="+", default=None,
                        help="compare how many search results the re-ranker re-orders")
    parser.add_argument("--docs", type=Path, help="documents folder (default: RAG_DOCS_DIR / data/docs)")
    parser.add_argument("--db", type=Path, help="index folder (default: RAG_DB_DIR / data/chroma)")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    base = Settings()
    if args.docs:
        base = dataclasses.replace(base, docs_dir=args.docs)
    if args.db:
        base = dataclasses.replace(base, db_dir=args.db)
    rows = []
    variants = itertools.product(args.models or [base.llm_model], args.sizes, args.retrieval or [base.retrieval],
                                 args.expand or ["on" if base.expand_lists else "off"],
                                 args.rerank or [base.rerank or "off"], args.rerank_pool or [base.rerank_pool])
    for model, size, retrieval, expand, rerank, pool in variants:
        settings = dataclasses.replace(base, llm_model=model, chunk_size=size, retrieval=retrieval,
                                       expand_lists=expand == "on", chunk_overlap=int(size * args.overlap_ratio),
                                       rerank="" if rerank == "off" else rerank, rerank_pool=pool)
        print(f"Evaluating llm={model} chunk_size={size} retrieval={retrieval} expand={expand} "
              f"rerank={rerank} pool={pool} ...", flush=True)
        row = evaluate_config(settings, questions, args.k, args.judge, args.reingest, args.judge_model, args.mode)
        if args.rerank_pool:
            row = {**dict(list(row.items())[:3]), "pool": pool, **dict(list(row.items())[3:])}
        rows.append(row)

    judge_desc = f"on ({args.judge_model or 'self-graded'})" if args.judge else "off"
    meta = (f"Questions: {len(questions)} · embed: `{base.embed_model}` · k={args.k} · "
            f"mode={args.mode} · judge={judge_desc}")
    write_results(rows, meta, args.out)


if __name__ == "__main__":
    main()
