"""Where does the time go in one answer? Logs every model call (which step made it, prompt tokens,
prompt-reading time, generated tokens, generation time, load time) and the retrieval steps.

    python -m eval.profile_answer --docs ../gen/docs --db ../gen/db --out profile.json \
        "List all the option flags orjson supports."

Runs warm (the app's setting: the model stays loaded), temperature 0, seed 42. See docs/EVALUATION.md,
"Where the time goes"."""
import argparse
import dataclasses
import inspect
import json
import time
from pathlib import Path

from rag import RAGPipeline, Settings

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("questions", nargs="+")
parser.add_argument("--docs", type=Path, required=True)
parser.add_argument("--db", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True, help="JSON file for every call and step")
args = parser.parse_args()
docs, db, out = args.docs, args.db, args.out
settings = dataclasses.replace(Settings(), docs_dir=docs, db_dir=db, temperature=0.0, seed=42, cold_calls=False)
p = RAGPipeline(settings)
calls: list[dict] = []
steps: list[dict] = []

STEP_NAMES = ("_ask_choice", "repair_filler", "stream")


def step_of_stack() -> str:
    for frame in inspect.stack():
        if frame.function in STEP_NAMES:
            return {"_ask_choice": "list chooser", "repair_filler": "repair", "stream": "draft"}[frame.function]
    return "other"


real_chat = p._llm.chat


def chat(**request):
    label = step_of_stack()
    start = time.perf_counter()
    prompt_chars = sum(len(m["content"]) for m in request["messages"])

    def gen():
        for part in real_chat(**request):
            if part.get("done"):
                calls.append({
                    "step": label, "wall": time.perf_counter() - start, "prompt_chars": prompt_chars,
                    "prompt_tokens": part.get("prompt_eval_count") or 0,
                    "prompt_s": (part.get("prompt_eval_duration") or 0) / 1e9,
                    "gen_tokens": part.get("eval_count") or 0,
                    "gen_s": (part.get("eval_duration") or 0) / 1e9,
                    "load_s": (part.get("load_duration") or 0) / 1e9,
                })
            yield part
    return gen()


p._llm.chat = chat


def timed(obj, name, label):
    real = getattr(obj, name)

    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return real(*a, **k)
        finally:
            steps.append({"step": label, "s": time.perf_counter() - t})
    setattr(obj, name, wrapper)


timed(p, "retrieve", "retrieve (total)")
timed(p.store, "search", "search (embed + BM25 + re-rank)")
timed(p, "check_citations", "citation checks")
timed(p, "repair_filler", "repair (total)")

results = []
for question in args.questions:
    calls.clear()
    steps.clear()
    t0 = time.perf_counter()
    hits = p.retrieve(question)
    t1 = time.perf_counter()
    answer = p.generate(question, hits)
    total = time.perf_counter() - t0
    results.append({"question": question, "total_s": total, "retrieve_s": t1 - t0, "passages": len(hits),
                    "answer_chars": len(answer), "calls": list(calls), "steps": list(steps)})
    print(f"{question[:60]}: {total:.0f}s, {len(calls)} model calls", flush=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
