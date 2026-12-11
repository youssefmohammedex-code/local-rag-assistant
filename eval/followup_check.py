"""Follow-up questions: does the search find the expected passage when the question leans on the conversation,
and does the answer answer what was asked?

For each conversation in eval/followups.jsonl the expected passage's rank (1 = first, None = not retrieved) is
measured for: the follow-up as typed (raw), the previous question pasted in front of it (concat), the model's
rewrite from the earlier questions only (rewrite_q, as in 1.6.0) and from the earlier questions plus the start
of the last answer (rewrite_qa, what the app does now), and a standalone question written by hand.
"standalone" rows are topic switches: the rewrite must leave them working. "refers-to-answer" rows ask about
something only the earlier answer mentions ("What does the last one do?").

With --answers, each rewritten follow-up is also answered (concise mode) three ways, for reading by hand:
the rewritten question alone (as in 1.6.0), with the conversation (the question as typed and the earlier
questions), and with the conversation plus the searched question as a hint.

    python -m eval.followup_check <docs-set> <docs-dir> <db-dir> <dev|heldout> [--answers]

<docs-set> picks the conversations written for that document collection ("gen", "pdf" or "sample"). Rows are
appended to eval/results/followups_<split>.jsonl (followups_answers_<split>.jsonl with --answers); the document
collections are listed in docs/EVALUATION.md."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from eval.run_eval import rank_of_expected
from rag import RAGPipeline, Settings
from rag import prompts as prompts_module
from rag.prompts import Conversation

ROOT = Path(__file__).resolve().parent


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, round(time.perf_counter() - start, 2)


def answers(pipeline: RAGPipeline, case: dict, searched: str) -> dict:
    hits = pipeline.retrieve(searched, pipeline.default_k("concise"))
    conversation = Conversation(tuple(case["history"]), case["question"])
    out = {"rewrite": pipeline.generate(searched, hits, "concise")}
    for name, hint in (("conversation", False), ("conversation_hint", True)):
        prompts_module.FOLLOWUP_HINT = hint
        out[name] = pipeline.generate(searched, hits, "concise", conversation=conversation)
    prompts_module.FOLLOWUP_HINT = True
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("docs_set")
    parser.add_argument("docs", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("split", choices=("dev", "heldout"))
    parser.add_argument("--answers", action="store_true")
    args = parser.parse_args()
    pipeline = RAGPipeline(dataclasses.replace(Settings(), docs_dir=args.docs, db_dir=args.db, entailment=False,
                                               answer_cache=False))
    name = f"followups_answers_{args.split}" if args.answers else f"followups_{args.split}"
    if pipeline.settings.rewrite_model:  # RAG_REWRITE_MODEL: kept apart from the answer model's results
        name += "_" + pipeline.settings.rewrite_model.replace(":", "-")
    name += ".jsonl"
    with open(ROOT / "followups.jsonl", encoding="utf-8") as cases, \
            open(ROOT / "results" / name, "a", encoding="utf-8", newline="\n") as results:
        for line in cases:
            case = json.loads(line)
            if case["docs"] != args.docs_set or case["split"] != args.split:
                continue
            q, history = case["question"], case["history"]
            searched_qa, seconds_qa = timed(pipeline.standalone_question, q, history, case.get("answer"))
            if args.answers:
                if searched_qa == q:
                    continue  # not rewritten: answered as before
                row = {"id": case["id"], "kind": case["kind"], "question": q, "searched": searched_qa,
                       **answers(pipeline, case, searched_qa)}
            else:
                searched_q, seconds_q = timed(pipeline.standalone_question, q, history)
                ranks = {cond: rank_of_expected(pipeline.retrieve(text), None, None, case["expected_text"])
                         for cond, text in (("raw", q), ("concat", history[-1] + " " + q), ("rewrite_q", searched_q),
                                            ("rewrite_qa", searched_qa), ("standalone", case["standalone"]))}
                row = {"id": case["id"], "kind": case["kind"], **ranks, "seconds_q": seconds_q,
                       "seconds_qa": seconds_qa, "searched_q": searched_q, "searched_qa": searched_qa}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            results.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
