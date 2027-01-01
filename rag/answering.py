"""One question from start to finish, as a stream of events: understood in the conversation, searched, written, searched again after a
refusal, repaired and checked. The web app (rag.web) shows the events as they come."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from rag import citations
from rag.citations import CitationCheck
from rag.exceptions import rules_to_check
from rag.filler import filler_headings
from rag.pipeline import Conversation, RAGPipeline
from rag.second_search import is_refusal
from rag.store import Hit
from rag.ui import plural


@dataclass(frozen=True)
class Options:
    """What the reader can set for an answer."""
    mode: str = "detailed"
    top_k: int | None = None  # None: as many as the mode reads
    retrieval: str = "hybrid"
    rerank: bool = True


@dataclass
class Turn:
    """A question and its finished answer, as it is saved."""
    question: str  # as typed
    searched: str  # as it was understood in the conversation
    answer: str
    hits: list[Hit] = field(default_factory=list)
    checks: list[CitationCheck] = field(default_factory=list)
    rules: list[tuple[int, str]] = field(default_factory=list)
    took: str = ""
    details: list[str] = field(default_factory=list)
    saved: bool = False  # the copy of an earlier answer to the same question
    refused: bool = False
    unsourced: list[str] = field(default_factory=list)  # sentences that cite nothing and that no passage backs
    summed: list[str] = field(default_factory=list)  # those of them that only calculate with numbers of the passages

    @classmethod
    def from_dict(cls, data: dict) -> Turn:
        return cls(**{**data, "hits": [Hit(**h) for h in data["hits"]], "checks": [CitationCheck(**c) for c in data["checks"]],
                      "rules": [(i, rule) for i, rule in data["rules"]]})

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def proving(self) -> list[str]:
        """The documents that clearly say what the answer says, in its order."""
        return list(dict.fromkeys(self.hits[n - 1].source for check in self.checks if check.status == "supported" and not check.loose
                                  for n in check.cited if 1 <= n <= len(self.hits)))


@dataclass(frozen=True)
class Event:
    kind: str  # "status", "understood", "reading", "draft" or "done"
    text: str = ""
    hits: list[Hit] = field(default_factory=list)
    turn: Turn | None = None


def answer_events(pipeline: RAGPipeline, question: str, earlier: list[Turn], options: Options, fresh: bool = False) -> Iterator[Event]:
    """Answer `question`, asked after the turns `earlier`. `fresh`: write a new answer although one is saved. Closing the iterator stops
    the model."""
    asked, history = question, [t.searched for t in earlier]
    if history:
        yield Event("status", "Reading your question together with the conversation")
        answers = [t.answer if t.hits else None for t in earlier]
        question = pipeline.standalone_question(question, history, answers[-1], answers[:-1])
        if question != asked:
            yield Event("understood", question)
    # A rewritten follow-up is answered with the conversation in view, so a wrong rewrite can't steer it.
    conversation = Conversation(tuple(history), asked) if question != asked else None

    def finished(answer: str, hits: list[Hit], took: str, details: list[str], saved: bool = False) -> Event:
        refused = is_refusal(answer)
        own = [] if refused else pipeline.unsourced(answer, hits, question)
        return Event("done", turn=Turn(asked, question, answer, hits, [] if refused else pipeline.check_citations(answer, hits, question=question),
                                       rules_to_check(question, answer, hits), took, details, saved, refused,
                                       own, pipeline.summed(own, answer, hits, question)))

    def key() -> str:
        return pipeline.answer_key(question, options.top_k, options.mode, options.retrieval, options.rerank, conversation=conversation)

    if pipeline.cache and not fresh and (copy := pipeline.cache.get(key())):
        when = time.strftime("%d %B, %H:%M", time.localtime(copy.created)).lstrip("0")
        yield finished(copy.answer, copy.hits, f"Saved answer from {when}",
                       ["Same question, settings and documents", f"Writing it took {plural(round(copy.seconds), 'second')}"], saved=True)
        return

    start = time.perf_counter()
    yield Event("status", "Searching your documents")
    hits = pipeline.retrieve(question, options.top_k or pipeline.default_k(options.mode), options.retrieval, options.rerank)
    yield Event("reading", hits=hits)
    text = ""
    for token in pipeline.stream(question, hits, mode=options.mode, conversation=conversation):
        text += token
        yield Event("draft", text)
    found_again = False
    if is_refusal(text):
        yield Event("status", "Not found. Searching again in words your documents may use")
        if more := pipeline.search_again(question, hits, text, options.retrieval, options.rerank):
            yield Event("reading", hits=more)
            second = ""
            for token in pipeline.stream(question, more, mode=options.mode, conversation=conversation):
                second += token
                yield Event("status", "Not found. Reading other passages")  # a place to stop, too
            if not is_refusal(second):
                text, hits, found_again = second, more, True
    left_out, shortened = pipeline.last_stats.left_out, pipeline.last_stats.shortened  # before any repair
    repaired = 0
    if empty := len(filler_headings(text)):
        yield Event("status", f"Filling in {plural(empty, 'section')} the model left empty")
        text, repaired = pipeline.repair_filler(question, hits, text)
    text = citations.tidy_citations(text, len(hits), [h.text for h in hits])  # runnable code, real links
    text, corrected = pipeline.fix_citations(text, hits)
    text, stats, seconds = text.strip(), pipeline.last_stats, time.perf_counter() - start
    details = [f"{pipeline.settings.llm_model} read {plural(len(hits), 'passage')}",
               f"{plural(stats.tokens, 'token')}, {stats.tokens_per_second:.1f} per second"]
    if not stats.tokens:  # what changed between two versions (rag.changes)
        details = [f"Compared {plural(len(hits), 'passage')} without the model"]
    if found_again:
        details.append("Found on a second search")
    if left_out:
        details.append(f"No room for the last {plural(left_out, 'passage')}")
    if shortened:
        details.append(f"{plural(shortened, 'passage')} shortened to fit")
    if repaired:
        details.append(f"{plural(repaired, 'empty section')} filled in")
    if corrected:
        details.append("Citation numbers corrected: " + ", ".join(f"{', '.join(map(str, c.cited))} to {c.fix}" for c in corrected))
    done = finished(text, hits, f"Took {plural(round(seconds), 'second')}", details)
    if pipeline.cache:  # keyed after retrieval: re-ranking may have switched itself off
        pipeline.cache.put(key(), text, hits, seconds)
    yield done
