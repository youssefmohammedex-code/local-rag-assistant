"""Command line interface: `python -m rag ingest` and `python -m rag ask "..."`."""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time

from rag import citations, sums, ui
from rag.config import Settings
from rag.errors import LOCKED_HINT, friendly_error
from rag.exceptions import rules_to_check
from rag.loaders import SUPPORTED_LABEL, pretty_source
from rag.pdf import scanned_note
from rag.pipeline import LIST_ANSWERS, MODES, Conversation, RAGPipeline
from rag.second_search import is_refusal
from rag.store import SEARCH_MODES
from rag.unsourced import note


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {}
    for name in ("chunk_size", "chunk_overlap", "top_k", "llm_model", "answer_mode", "retrieval", "list_answers"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    return dataclasses.replace(Settings(), **overrides)


def cmd_ingest(args: argparse.Namespace) -> None:
    pipeline = RAGPipeline(_settings(args))
    start = time.perf_counter()
    report = pipeline.ingest(reset=True) if args.full else pipeline.update()
    changes = ", ".join(f"{len(files)} {label}" for label, files in
                        (("added", report.added), ("updated", report.changed), ("removed", report.removed)) if files)
    print(f"Indexed {report.chunks} chunks from {report.files} file(s) into '{pipeline.store.name}' "
          f"in {time.perf_counter() - start:.1f}s: "
          + (f"{changes}, {report.embedded} chunks embedded, {report.unchanged} file(s) unchanged"
             if changes and not report.full else "full rebuild" if report.full else "already up to date"))
    for source in report.skipped:
        print(f"  Skipped {source}: no extractable text (empty, unreadable, or a scanned PDF that needs OCR)")
    for source in report.locked:
        print(f"  Couldn't open {source}, so its latest version isn't indexed. {LOCKED_HINT}")
    for source, pages in report.scanned_pages.items():
        print(f"  {source}: {scanned_note(pages)}")
    if report.unsupported:
        print(f"  Ignored {len(report.unsupported)} unsupported file(s) (supported: {SUPPORTED_LABEL}): "
              + ", ".join(report.unsupported))


def cmd_ask(args: argparse.Namespace) -> None:
    pipeline = RAGPipeline(_settings(args))
    if pipeline.store.count() == 0:
        sys.exit(f"Collection '{pipeline.store.name}' is empty. Run `python -m rag ingest` first.")
    start = time.perf_counter()
    question = pipeline.standalone_question(args.question, args.after or [])
    conversation = None
    if question != args.question:
        print(f"(Searching for: {question})\n")
        conversation = Conversation(tuple(args.after), args.question)
    key = pipeline.answer_key(question, conversation=conversation)
    saved = pipeline.cache.get(key) if pipeline.cache and not args.no_cache else None
    if saved:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(saved.created))
        print(saved.answer)
        print(f"\n(Saved answer from {when}; it took {saved.seconds:.0f}s. Use --no-cache for a new one.)")
        report_rules(question, saved.answer, saved.hits)
        report_sources(pipeline, question, saved.answer, saved.hits)
        return
    hits = pipeline.retrieve(question)
    answer = ""
    for token in pipeline.stream(question, hits, conversation=conversation):
        answer += token
        print(token, end="", flush=True)
    if more := pipeline.search_again(question, hits, answer):
        print("\n\n(Searching again, in the words the documents may use...)", flush=True)
        second = "".join(pipeline.stream(question, more, conversation=conversation))
        if is_refusal(second):
            print("(Nothing more was found.)", end="")
        else:
            answer, hits = second, more
            print(f"\n{answer}", end="")
    stats = pipeline.last_stats
    if stats.left_out or stats.shortened:
        what = f"the last {stats.left_out} passage(s) were left out" if stats.left_out else \
            f"{stats.shortened} passage(s) were shortened"
        print(f"\n\n(No room for everything found: {what}.)", end="")
    fixed, repaired = pipeline.repair_filler(question, hits, answer)
    if repaired:
        # The streamed answer had sections with nothing but filler; print the regenerated version.
        print(f"\n\n--- {repaired} section(s) had only filler; regenerated answer ---\n\n{fixed}", end="")
        answer = fixed
    answer = citations.tidy_citations(answer, len(hits), [h.text for h in hits])
    answer, corrected = pipeline.fix_citations(answer, hits)
    if corrected:
        print(f"\n\n--- {len(corrected)} citation number(s) corrected: "
              + "; ".join(f"“{c.claim[:50]}” [{', '.join(map(str, c.cited))}] → [{c.fix}]" for c in corrected), end="")
    for again in sums.notes(answer):
        print(f"\n\n--- calculated again: {again} ---", end="")
    if pipeline.cache:
        pipeline.cache.put(pipeline.answer_key(question, conversation=conversation), answer.strip(), hits, time.perf_counter() - start)
    report_rules(question, answer, hits)
    report_sources(pipeline, question, answer, hits)


def report_rules(question: str, answer: str, hits: list) -> None:
    if rules := rules_to_check(question, answer, hits):
        print("\n\nThis rule has a condition or an exception. Check it yourself: the model often draws the wrong conclusion from one.")
        for i, rule in rules:
            print(f"  “{rule}” [{i}]")


def report_sources(pipeline: RAGPipeline, question: str, answer: str, hits: list) -> None:
    checks = pipeline.check_citations(answer, hits, question=question)
    if checks:
        loose = [c for c in checks if c.loose]
        print(f"\n\nCitation check: {ui.verdict(checks) if loose else citations.summary(checks)}")
        for line in citations.issues(checks):
            print(f"  ! {line}")
        if loose:
            print("\nThe passage doesn't clearly say this. Compare it yourself:")
            for c in loose:
                print(f"  ~ {c.claim} [{', '.join(map(str, c.cited))}]")
    if own := [] if is_refusal(answer) else pipeline.unsourced(answer, hits, question):
        print(f"\n\n{note(own, pipeline.summed(own, answer, hits, question))}")
        for sentence in own:
            print(f"  ? {sentence}")
    print("\n\nSources:" if not checks else "\nSources:")
    for i, hit in enumerate(hits, start=1):
        where = hit.section.split(" > ")[-1] if hit.section else f"p.{hit.page}"
        if hit.section and hit.source.lower().endswith(".pdf"):
            where += f", p.{hit.page}"
        print(f"  [{i}] {pretty_source(hit.source)} · {where}  (similarity {hit.score:.2f}, via {hit.via})")


def cmd_serve(args) -> None:
    from rag.web.server import serve
    serve(args.host, args.port, not args.no_browser)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Local RAG assistant")
    parser.add_argument("--chunk-size", dest="chunk_size", type=int)
    parser.add_argument("--chunk-overlap", dest="chunk_overlap", type=int)
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index data/docs: only new, edited and removed files")
    ingest.add_argument("--full", action="store_true", help="re-embed every document")
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("-k", "--top-k", dest="top_k", type=int)
    ask.add_argument("--model", dest="llm_model")
    ask.add_argument("--mode", dest="answer_mode", choices=sorted(MODES), help="answer length (default: detailed)")
    ask.add_argument("--retrieval", choices=SEARCH_MODES,
                     help="hybrid = meaning + keywords (default), vector = meaning only")
    ask.add_argument("--list-answers", dest="list_answers", choices=LIST_ANSWERS,
                     help="list questions: checklist = outline of the sections (default), single = plain answer, "
                          "per-item = one model call per few sections")
    ask.add_argument("--no-cache", action="store_true", help="write a new answer even if this one was saved")
    ask.add_argument("--after", action="append", metavar="EARLIER_QUESTION",
                     help="an earlier question of the conversation (repeat for more, oldest first); a follow-up "
                          "like \"Which Python version does it need?\" is then rewritten to say what \"it\" is")
    ask.set_defaults(func=cmd_ask)

    web = sub.add_parser("serve", help="open DocChat in the browser")
    web.add_argument("--port", type=int, default=8500)
    web.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other devices on your network in; there is no password")
    web.add_argument("--no-browser", action="store_true", help="don't open the page by itself")
    web.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:  # show an actionable message instead of a traceback
        sys.exit(f"Error: {friendly_error(exc)}")


if __name__ == "__main__":
    main()
