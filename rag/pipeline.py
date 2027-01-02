"""Retrieve-then-generate pipeline: indexing, search, the model calls and the citation checks.
List questions (rag.lists), answer repair (rag.repair) and prompts (rag.prompts) live in their own modules."""

from __future__ import annotations

import dataclasses
import re
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import ollama

from rag import budget, deadlines, lists, terms
from rag.cache import AnswerCache, cache_key, normalize_question
from rag.changes import asks_what_changed, compare_versions
from rag.chunking import chunk_pages
from rag.citations import CitationCheck, check_citations, correct_citations, same_heading, tidy_citations
from rag.config import Settings
from rag.entailment import CONTRADICTION, Entailment, EntailmentUnavailable
from rag.entries import ENTRIES_SHOWN, entry_chunks
from rag.errors import LOCKED_HINT, NoDocumentsError
from rag.filler import sections
from rag.followup import clean_rewrite, last_question_again, rewrite_prompt
from rag.formula import MAX_TOKENS, SETTLED, formula_prompt, may_calculate, shown_below, with_note, worked_out_note
from rag.lists import (
    LIST_ANSWERS,
    LIST_ITEMS_PER_CALL,
    ListAnswers,
    ListItem,
    _document_order,
    checklist_instructions,
    is_list_question,
    items_without_passages,
    not_covered_note,
    per_item_instructions,
)
from rag.loaders import SUPPORTED_LABEL, document_files, file_hash, load_file
from rag.loops import LoopDetector
from rag.pdf import scanned_pages
from rag.prompts import MODES, SYSTEM_PROMPT, Conversation, build_prompt, question_block
from rag.repair import FillerRepair, follows_list
from rag.second_search import SECOND_SEARCH_PASSAGES, SECOND_SEARCH_POOL, is_refusal, keywords_prompt
from rag.similar import add_missing_sections
from rag.store import Hit, VectorStore
from rag.subject import about_subject, not_used_note
from rag.sums import about_sums, calculated, calculated_again, is_sum, usable
from rag.unsourced import loosely_cited, only_says_nothing, summed, unsourced
from rag.versions import ListedVersion, add_versions, other_versions_note
from rag.worked_out import add_worked_out, may_work_out, stands_alone

__all__ = ["LIST_ANSWERS", "CUT_NOTE", "LOOP_NOTE", "MODES", "Answer", "Conversation", "GenerationStats", "IngestReport",
           "RAGPipeline", "build_prompt"]

LOOP_NOTE = "\n\n*(Answer stopped early: the model started repeating itself.)*"
MIN_SHOWN_CHARS = 200  # a passage is never cut shorter than this to make a prompt fit
CUT_NOTE = "\n\n*(Answer stopped early: it reached the length limit, so the end is missing.)*"


@dataclass
class Answer:
    text: str
    hits: list[Hit]


@dataclass
class IngestReport:
    chunks: int
    files: int
    skipped: list[str]  # files that produced no text (e.g. scanned PDFs without a text layer)
    # PDFs indexed without some of their pages: those gave no text but hold an image (scanned pages)
    scanned_pages: dict[str, list[int]] = dataclasses.field(default_factory=dict)
    unsupported: list[str] = dataclasses.field(default_factory=list)  # e.g. .pptx, .xlsx
    # Files that couldn't be opened, e.g. held by another program; what was indexed of them before is kept by update()
    locked: list[str] = dataclasses.field(default_factory=list)
    embedded: int = 0  # passages embedded by this run (the slow part)
    added: list[str] = dataclasses.field(default_factory=list)
    changed: list[str] = dataclasses.field(default_factory=list)
    removed: list[str] = dataclasses.field(default_factory=list)
    unchanged: int = 0  # files kept as they were
    full: bool = False  # every file was re-embedded (a rebuild, or an index from another model)


@dataclass
class GenerationStats:
    tokens: int = 0
    seconds: float = 0.0
    left_out: int = 0  # passages found but not shown to the model: the prompt had no room for them
    shortened: int = 0  # passages of a list answer that were cut to make them all fit
    cut: bool = False  # the last call stopped at the length limit

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.seconds if self.seconds else 0.0



class RAGPipeline(ListAnswers, FillerRepair):
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        if self.settings.answer_mode not in MODES:
            raise ValueError(f"answer_mode must be one of {sorted(MODES)}")
        if self.settings.list_answers not in LIST_ANSWERS:
            raise ValueError(f"list_answers must be one of {list(LIST_ANSWERS)}")
        self.store = VectorStore(self.settings)
        self._llm = ollama.Client(host=self.settings.ollama_host)
        self.entailment = Entailment() if self.settings.entailment else None
        self.last_stats = GenerationStats()
        self.list_scorer = self.store.similarities  # (question, texts) -> scores; replaceable in tests
        self._list_plans: dict[str, list[tuple[str, str, list]]] = {}  # question -> lists picked at retrieval
        self._listed_versions: dict[str, ListedVersion] = {}  # question -> the version its list is taken from
        self._not_used: dict[str, str] = {}  # question -> what a refusal says about passages of unrelated documents (rag.subject)
        self._comparisons: dict[str, str] = {}  # question -> what changed between two versions, worked out at retrieval
        self._answered_lists: dict[str, tuple | None] = {}  # question -> the list its answer was written for
        self.cache = AnswerCache(self.settings.db_dir / "answer_cache.sqlite3") if self.settings.answer_cache else None

    def ingest(self, reset: bool = True) -> IngestReport:
        """Load, chunk and embed every document, then replace the index.

        Safe on failure: all embeddings are computed *before* the old index is touched, so if
        Ollama is down (or anything else fails while embedding) the existing index is kept.
        An empty or misconfigured docs folder raises NoDocumentsError instead of wiping the index.
        """
        unsupported: list[str] = []
        files = document_files(self.settings.docs_dir, unsupported)
        locked: list[str] = []
        chunks, entries, skipped, scanned, hashes = self._chunk_files(files, self._fingerprints(files, locked), locked)
        if not chunks:
            raise self._no_documents(locked)
        embeddings, entry_embeddings = self.store.embed_chunks(chunks), self.store.embed_entries(entries)
        if reset:
            self.store.reset()
        self.store.add(chunks, embeddings, hashes=hashes)
        self.store.add_entries(entries, entry_embeddings)
        return IngestReport(chunks=len(chunks), files=len({c.source for c in chunks}), skipped=skipped,
                            scanned_pages=scanned, unsupported=unsupported, embedded=len(chunks),
                            added=sorted({c.source for c in chunks}), full=True, locked=locked)

    def update(self) -> IngestReport:
        """Bring the index up to date with the docs folder, embedding only what changed: new files
        and files whose bytes changed are (re)indexed, removed files are dropped, the rest is kept.
        Chunking never looks across files, so the result is the same as a full rebuild.

        Safe like ingest(): every embedding is computed before the index is touched. An index built
        with another embedding model, or before file fingerprints were stored, is rebuilt in full.
        A file that can't be opened now is left as it was indexed and tried again next time."""
        if self.store.count() and not self.store.built_with_current_model():
            return self.ingest(reset=True)
        unsupported: list[str] = []
        files = document_files(self.settings.docs_dir, unsupported)
        stored = self.store.file_hashes()
        locked: list[str] = []
        current = self._fingerprints(files, locked)
        todo = {s: files[s] for s in current if not stored.get(s) or stored[s] != current[s]}
        removed = sorted(set(stored) - set(files))
        chunks, entries, skipped, scanned, hashes = self._chunk_files(todo, current, locked)
        todo = {s: p for s, p in todo.items() if s not in locked}
        kept = [s for s in stored if s in files and s not in todo]
        if not chunks and not kept:
            raise self._no_documents(locked)
        # The slow, failure-prone step: before any change.
        embeddings, entry_embeddings = self.store.embed_chunks(chunks), self.store.embed_entries(entries)
        self.store.delete_sources([s for s in stored if s in todo] + removed)
        self.store.add(chunks, embeddings, hashes=hashes)
        self.store.add_entries(entries, entry_embeddings)
        indexed = {c.source for c in chunks}
        return IngestReport(chunks=self.store.count(), files=len(indexed) + len(kept), skipped=skipped,
                            scanned_pages=scanned, unsupported=unsupported, embedded=len(chunks),
                            added=sorted(s for s in indexed if s not in stored),
                            changed=sorted(s for s in indexed if s in stored), removed=removed,
                            unchanged=len(kept), locked=locked)

    @staticmethod
    def _fingerprints(files: dict, locked: list[str]) -> dict[str, str]:
        """{source: file fingerprint}, with the files that can't be opened added to `locked` instead."""
        hashes = {}
        for source, path in files.items():
            try:
                hashes[source] = file_hash(path)
            except OSError:
                locked.append(source)
        return hashes

    def _chunk_files(self, files: dict, hashes: dict[str, str], locked: list[str]
                     ) -> tuple[list, list, list[str], dict[str, list[int]], dict]:
        """Chunks and list entries of the given {source: path} files, the sources with no text, the scanned pages of
        the PDFs that do have text (see rag.pdf.scanned_pages), and the files' fingerprints. Files without one in
        `hashes` are left out; one that can no longer be opened is added to `locked`."""
        chunks, entries, skipped, scanned = [], [], [], {}
        for source, path in files.items():
            if source not in hashes:
                continue
            try:
                pages = load_file(path, source)
            except OSError:
                locked.append(source)
                continue
            if not pages:
                skipped.append(source)
                continue
            if path.suffix.lower() == ".pdf":
                try:
                    if missing := scanned_pages(path, {p.page for p in pages}):
                        scanned[source] = missing
                except Exception:  # only a warning: never fail indexing over it
                    pass
            chunks += chunk_pages(pages, self.settings.chunk_size, self.settings.chunk_overlap)
            entries += entry_chunks(pages)
        return chunks, entries, skipped, scanned, hashes

    def _no_documents(self, locked: list[str]) -> NoDocumentsError:
        if locked:
            return NoDocumentsError(f"No document could be opened: {', '.join(locked)}. {LOCKED_HINT} "
                                    "The existing index was left unchanged.")
        return NoDocumentsError(
            f"No readable documents found in {self.settings.docs_dir} (supported: {SUPPORTED_LABEL}). "
            "The existing index was left unchanged.")

    def answer_key(self, question: str, k: int | None = None, mode: str | None = None,
                   retrieval: str | None = None, rerank: bool = True, model: str | None = None,
                   conversation: Conversation | None = None) -> str:
        """Cache key for an answer: the question plus everything else that shapes it. A follow-up's answer
        also depends on how it was asked and the earlier questions (only then are they part of the key)."""
        s = self.settings
        mode = mode or s.answer_mode
        extra = {"conversation": [normalize_question(q) for q in (conversation.asked, *conversation.earlier)]
                 } if conversation else {}
        return cache_key(question, **extra, model=model or s.llm_model, mode=mode, k=k or self.default_k(mode),
                         retrieval=retrieval or s.retrieval,
                         rerank=(s.rerank, s.rerank_pool) if rerank and self.store.reranker else None,
                         temperature=s.temperature, seed=s.seed, list_answers=s.list_answers,
                         expand_lists=s.expand_lists, list_char_budget=s.list_char_budget, num_ctx=s.num_ctx,
                         max_answer_tokens=s.max_answer_tokens, compact_prompt=s.compact_prompt,
                         second_search=s.second_search, entry_search=s.entry_search,
                         index=self.store.fingerprint())

    def default_k(self, mode: str | None = None) -> int:
        return self.settings.top_k or MODES[mode or self.settings.answer_mode].k

    def retrieve(self, question: str, k: int | None = None, mode: str | None = None,
                 rerank: bool = True) -> list[Hit]:
        budget.check_question(question, self.settings.num_ctx)
        k, mode = k or self.default_k(), mode or self.settings.retrieval
        self._comparisons.pop(question, None)
        self._not_used.pop(question, None)
        if asks_what_changed(question) and (compared := compare_versions(question, self.store.search(question, k, mode, rerank), self.store)):
            self._list_plans.pop(question, None)
            self._listed_versions.pop(question, None)
            self._comparisons[question], hits = compared
            return hits
        ordinary = not (self.settings.expand_lists and is_list_question(question))
        if ordinary or may_work_out(question):  # "the total stock of all parts" lists nothing
            hits = self.store.search(question, k, mode, rerank)
            if self.settings.entry_search:
                hits = hits + self.store.closest_entries(question, ENTRIES_SHOWN, hits)
            found, hits = hits, about_subject(question, hits, self.store)
            if len(hits) < len(found):
                self._not_used[question] = not_used_note(question, found, hits, self.store)
            answered = add_worked_out(question, hits, self.store)
            if ordinary or answered is not hits:
                self._list_plans.pop(question, None)
                self._listed_versions.pop(question, None)
                return add_versions(question, add_missing_sections(question, answered, self.store), self.store)
        return add_versions(question, self._retrieve_list(question, k, mode, rerank), self.store)


    def _options(self, **options) -> dict:
        """Ollama options for one call: context size, the given ones, and the seed when one is set."""
        options = {"num_ctx": self.settings.num_ctx, **options}
        if self.settings.seed is not None:
            options["seed"] = self.settings.seed
        return options

    def standalone_question(self, question: str, history: list[str], last_answer: str | None = None,
                            earlier_answers: Sequence[str | None] = ()) -> str:
        """The question rewritten so it can be searched without the conversation (see rag.followup): from the
        earlier questions and, when given, the last answer and the answers to the questions before it.
        Unchanged when there is no history, when follow-ups are turned off, and when code can answer it as it is (the
        model added "in the document about the rain in Bergen" to a question about another table)."""
        if not self.settings.followups or not any(h.strip() for h in history) \
                or budget.question_too_long(question, self.settings.num_ctx):
            return question
        if may_work_out(question) and stands_alone(question, self.retrieve(question)):
            return question
        if again := last_question_again(question, history, last_answer, earlier_answers):
            return again
        request = {"model": self.settings.rewrite_model or self.settings.llm_model,
                   "messages": [{"role": "user", "content": rewrite_prompt(question, history, last_answer,
                                                                          earlier_answers)}],
                   "options": self._options(temperature=0, num_predict=80)}
        return clean_rewrite("".join(self._stream_call(request)), question)

    def search_again(self, question: str, hits: list[Hit], answer: str, retrieval: str | None = None,
                     rerank: bool = True) -> list[Hit]:
        """After a refusal: passages not in `hits`, found with the question and the words the documents may use instead
        (rag.second_search). Empty when `answer` is not a refusal, when nothing new is found, when it's turned off, and
        for a list question, whose answer follows the list the first search picked."""
        if not (self.settings.second_search and is_refusal(answer)) or self._list_plans.get(question):
            return []
        request = {"model": self.settings.llm_model,
                   "messages": [{"role": "user", "content": keywords_prompt(question)}],
                   "options": self._options(temperature=0, num_predict=60)}
        words = " ".join("".join(self._stream_call(request)).split())
        seen = {h.id for h in hits}
        found = self.store.search(f"{question} {words}", SECOND_SEARCH_POOL, retrieval or self.settings.retrieval, rerank)
        found = about_subject(question, hits + [h for h in found if h.id not in seen], self.store)[len(hits):]
        return add_versions(question, found[:SECOND_SEARCH_PASSAGES], self.store)

    def _request(self, question: str, hits: list[Hit], mode: str | None, ids: list[int] | None = None,
                 instructions: str | None = None, conversation: Conversation | None = None,
                 list_paths: set[str] | None = None,
                 outside: Callable[[Hit, list[str | None]], list[bool]] | None = None) -> dict:
        """One answer call that fits the context window (see rag.budget). When the passages don't fit, an ordinary
        answer leaves out the last ones, the weakest matches; a list answer or a repair (`instructions`) needs a
        passage for every item, so all of them are shortened instead."""
        ids = ids or list(range(1, len(hits) + 1))
        room = budget.prompt_room(self.settings.num_ctx)
        shown, longest = len(hits), max((len(h.text) for h in hits), default=0)
        while True:
            # Repairs (instructions, no list_paths) get passages already cut to their own section.
            prompt = build_prompt(question, [h.truncated(longest) for h in hits[:shown]], mode or self.settings.answer_mode,
                                  ids=ids[:shown], instructions=instructions, conversation=conversation,
                                  compact=self.settings.compact_prompt and (instructions is None or list_paths is not None),
                                  list_paths=list_paths, outside=outside)
            size = budget.estimate_tokens(SYSTEM_PROMPT + prompt)
            if size <= room or longest <= MIN_SHOWN_CHARS:
                break
            if instructions is None and shown > 1:
                shown -= 1
            else:
                longest = max(MIN_SHOWN_CHARS, int(longest * 0.95))
        self.last_stats.left_out = len(hits) - shown
        self.last_stats.shortened = sum(len(h.text) > longest for h in hits[:shown])
        return {
            "model": self.settings.llm_model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            "options": self._options(temperature=self.settings.temperature,
                                     num_predict=budget.answer_limit(self.settings.num_ctx, size,
                                                                     self.settings.max_answer_tokens)),
        }


    def generate(self, question: str, hits: list[Hit], mode: str | None = None,
                 conversation: Conversation | None = None) -> str:
        """The full answer, with filler sections of a list answer regenerated (repair_filler).
        Streaming callers (app, CLI) call repair_filler themselves after the stream ends."""
        answer = "".join(self.stream(question, hits, mode, conversation=conversation)).strip()
        answer = tidy_citations(self.repair_filler(question, hits, answer)[0], len(hits), [h.text for h in hits])
        return self.fix_citations(answer, hits)[0]

    def _stream_call(self, request: dict) -> Iterator[str]:
        """Stream one model call. Stops early, with a note, if the model starts repeating itself
        (see rag.loops); closing the stream makes Ollama cancel the generation."""
        request = {**request, "keep_alive": 0 if self.settings.cold_calls else self.settings.keep_alive}
        stream = self._llm.chat(**request, stream=True)
        detector = LoopDetector()
        try:
            for part in stream:
                if part.get("done"):
                    stats = self.last_stats
                    stats.tokens += part.get("eval_count") or 0
                    stats.seconds += (part.get("eval_duration") or 0) / 1e9
                    stats.cut = part.get("done_reason") == "length"
                text = part["message"]["content"]
                yield text
                if detector.feed(text):
                    yield LOOP_NOTE
                    return
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()

    def _answer_call(self, request: dict) -> Iterator[str]:
        """_stream_call for an answer: one that stopped at the length limit says so, outside any code block."""
        self.last_stats.cut = False
        text = ""
        for token in self._stream_call(request):
            text += token
            yield token
        if self.last_stats.cut:
            yield ("\n```" if text.count("```") % 2 else "") + CUT_NOTE

    def stream(self, question: str, hits: list[Hit], mode: str | None = None,
               conversation: Conversation | None = None) -> Iterator[str]:
        """Stream an answer to `question` (see _stream_answer). A list taken from one of several versions of a document ends with
        what the others say differently (rag.versions)."""
        if compared := self._comparisons.get(question):
            self.last_stats = GenerationStats()
            yield compared
            return
        answer = ""
        for token in self._stream_answer(question, hits, mode, conversation):
            answer += token
            yield token
        if is_refusal(answer):
            yield self._not_used.get(question, "")
        listed = self._listed_versions.get(question)
        if listed and not is_refusal(answer):
            yield other_versions_note(listed, self._sections_used(question, hits, answer), self.store)

    def _sections_used(self, question: str, hits: list[Hit], answer: str) -> list[str]:
        """The sections a list answer is about: every item when it goes through the list, else those it names or cites. (A citation
        alone can point at the passage of the section before, which runs on into this one.)"""
        items = self.list_items(question, hits, lists=[answered]) if (answered := self._answered_lists.get(question)) else []
        headings = [heading for heading, _, _ in sections(answer)]
        if follows_list(headings, items):
            return [item.path for item in items]
        named = [item.path for item in items if any(same_heading(item.name, heading) for heading in headings)]
        cited = {int(n) for ids in re.findall(r"\[(\d+(?:, ?\d+)*)\]", answer) for n in ids.split(",")}
        return named + [h.section for i, h in enumerate(hits, start=1) if i in cited]

    def _stream_answer(self, question: str, hits: list[Hit], mode: str | None = None,
                       conversation: Conversation | None = None) -> Iterator[str]:
        """Stream an answer to `question` (for a follow-up: the standalone question that was searched, with
        `conversation` holding the question as typed and the earlier ones). Detailed answers to list questions use the configured list strategy
        (settings.list_answers): "single" one call, "checklist" one call that must use exactly the
        list's headings, or "per-item" one call per few items with only those items' passages."""
        self.last_stats = GenerationStats()
        mode = mode or self.settings.answer_mode
        strategy = self.settings.list_answers
        items = self.list_items(question, hits) if mode == "detailed" and strategy != "single" else []
        if not items:
            request = self._request(question, hits, mode, conversation=conversation)
            request, counted = self._with_calculation(request, question, hits, mode, conversation)
            answer = ""
            for token in self._answer_call(request):
                answer += token
                yield token
            if counted and not self.last_stats.cut and not is_refusal(answer):
                yield deadlines.left_out(answer, counted) or shown_below(answer, counted, question, hits)
            return
        if strategy == "checklist":
            choice = self.choose_list(question)
            if choice is None and question in self._listed_versions and len(self._list_plans[question]) == 1:
                choice = 0  # the other versions had the same list, and passages of other documents made the model stop halfway
            ids, items, outside = self.list_passages(question, hits, choice, items)
            request = self._request(question, [hits[i - 1] for i in ids], mode, ids=ids,
                                    instructions=checklist_instructions(items), conversation=conversation,
                                    list_paths=self.section_paths(hits), outside=outside)
            yield from self._answer_call(request)
            plan = self._list_plans.get(question, [])
            # Only a known list is completed. When the chooser is undecided between two nested lists, the
            # question's wording decides (nested_pick): completing the outer list blindly was tried and
            # reverted, right for "every release in the changelog", wrong for "each part of the example
            # upgrade" (the inner list), and no structural signal told them apart.
            answered = plan[choice] if choice is not None else plan[0] if len(plan) == 1 else None
            self._answered_lists[question] = answered
            missing = items_without_passages(answered, hits) if answered else []
            if missing:
                yield not_covered_note(missing)
            return
        for start in range(0, len(items), LIST_ITEMS_PER_CALL):
            batch = items[start:start + LIST_ITEMS_PER_CALL]
            ids = sorted({i for item in batch for i in item.passages})
            request = self._request(question, [hits[i - 1] for i in ids], mode, ids=ids,
                                    instructions=per_item_instructions(batch), conversation=conversation)
            yield from self._answer_call(request)
            yield "\n\n"


    def _with_calculation(self, request: dict, question: str, hits: list[Hit], mode: str, conversation: Conversation | None) -> tuple[dict, str]:
        """The request for an answer, with the date or the amount that the question asks to be worked out, if it does (rag.deadlines, rag.formula),
        and what it says about it."""
        def choose(messages: list[dict], tokens: int = deadlines.CASE_TOKENS) -> str:
            return "".join(self._stream_call({**request, "messages": messages, "options": {**request["options"], "temperature": 0, "num_predict": tokens}}))

        dated = deadlines.may_count(question, hits)
        if dated:
            instead, tokens = deadlines.date_prompt(request["messages"][1]["content"], mode, question), deadlines.MAX_TOKENS
        elif may_calculate(question, hits):
            instead, tokens = formula_prompt(request["messages"][1]["content"], mode), MAX_TOKENS
        else:
            return request, ""
        system, asked = request["messages"]
        ask = {**request, "messages": [system, {**asked, "content": instead}],
               "options": {**request["options"], "temperature": 0, "num_predict": tokens}}
        left_out, shortened = self.last_stats.left_out, self.last_stats.shortened
        reply = "".join(self._stream_call(ask))
        if dated:
            note = deadlines.counted_note(reply, question, hits, choose)
        else:
            def again(more: str) -> str:
                return "".join(self._stream_call({**ask, "messages": [system, {**asked, "content": instead + more}]}))

            if note := worked_out_note(reply, question, hits):
                better = terms.minded(reply, question, hits, lambda messages: choose(messages, terms.TOKENS), again)
            else:  # "32 * 4 (first 4 days) + 20": with a number that is nowhere, maybe because the days are divided wrongly
                better = terms.by_period(reply, question, hits, again)
            if better != reply:
                note, reply = (new, better) if (new := worked_out_note(better, question, hits)) else (note, reply)
            checked = terms.reasons(reply, question, hits) if note else ""
            settled = bool(note) and terms.settled(reply, question, hits)
        self.last_stats = GenerationStats(left_out=left_out, shortened=shortened)  # of the answer only
        if dated:
            content = f"{asked['content']}\n\n{note}" if note else asked["content"]
        else:
            content = with_note(asked["content"], note, question_block(question, conversation))
            if checked:  # at the very end: inside the note, a 5-year-old still got in for free with "under 5"
                content = f"{content}\n\n{checked}"
            note += SETTLED if settled else ""
        return {**request, "messages": [system, {**asked, "content": content}]}, note

    def list_passages(self, question: str, hits: list[Hit], choice: int | None, items: list[ListItem]
                      ) -> tuple[list[int], list[ListItem], Callable[[Hit, list[str | None]], list[bool]] | None]:
        """What a checklist answer is given once the list is chosen (`choice`, None if undecided): the passage ids
        (1-based, in document order), the list's items, and which run-on text to leave out (rag.lists.outside_list)."""
        ids = list(range(1, len(hits) + 1))
        outside = None
        if choice is not None:
            # Answer from the chosen list only: keep the normal top-k (as always) plus the passages
            # expanded for that list, and drop the other list's.
            chosen = self._list_plans[question][choice]
            expanded_for_it = {chunk_id for _, chunk_id in chosen[2]}
            ids = [i for i, h in enumerate(hits, start=1) if h.via != "section" or h.id in expanded_for_it]
            if lists.CHOSEN_LIST_ONLY:
                ids = lists.in_list(chosen, hits, ids) or ids
            if lists.RUN_ON_OUTSIDE_DROPPED:
                outside = lists.outside_list(chosen, self.store.outline(chosen[0]))
            if lists.CHOSEN_LIST_WIDENED:
                self.widen_passages(question, hits, ids)
            kept = set(ids)
            items = [dataclasses.replace(item, passages=[i for i in item.passages if i in kept])
                     for item in self.list_items(question, hits, lists=[chosen])]
            items = [item for item in items if item.passages] or self.list_items(question, hits)
        # Show passages in document order (the outline's order), keeping their real ids, so each
        # section's passages sit together under the heading order the model is asked to follow.
        return sorted(ids, key=lambda i: _document_order(hits[i - 1], hits)), items, outside

    def widen_passages(self, question: str, hits: list[Hit], ids: list[int]) -> None:
        """Retrieval cuts the passages added for both candidate lists to share the list budget, and a short list next
        to a long one gets ~350 characters per item. Once one list is chosen and the other dropped, the chosen list's
        passages (those of `ids` added for a list) are cut again from their full text to share the whole budget.
        Changed in `hits` itself, so the citation checks and source cards see the text the model read."""
        added = [i for i in ids if hits[i - 1].via == "section"]
        if not added or not any(hits[i - 1].text.endswith(" …") for i in added):
            return
        budget = self.settings.list_char_budget - sum(len(hits[i - 1].text) for i in ids if i not in added)
        per_item = max(lists.MIN_ITEM_CHARS, budget // len(added))
        full = {h.id: h for h in self.store.hits_for([hits[i - 1].id for i in added], question, via="section")}
        for i in added:
            if (whole := full.get(hits[i - 1].id)) and len(cut := whole.truncated(per_item).text) > len(hits[i - 1].text):
                hits[i - 1] = dataclasses.replace(hits[i - 1], text=cut)

    def section_paths(self, hits: list[Hit]) -> set[str]:
        """Every section path in the documents the hits come from."""
        return {section for source in {h.source for h in hits}
                for _, section in self.store.outline(source) if section}

    def fix_citations(self, answer: str, hits: list[Hit]) -> tuple[str, list[CitationCheck]]:
        """Correct the citation numbers that are certainly wrong (see rag.citations.correct_citations), and put the right result behind
        calculations that are wrong (rag.sums).
        Returns (answer, the checks whose citation was replaced)."""
        checks = self.check_citations(answer, hits, meaning=False)
        fixed, _ = correct_citations(answer, checks)
        return calculated_again(fixed), [c for c in checks if c.fix is not None]

    def check_citations(self, answer: str, hits: list[Hit], meaning: bool = True, question: str = "") -> list[CitationCheck]:
        """Verify an answer's citations against the passages it was given (see rag.citations).
        `meaning`: also run the meaning check (rag.entailment), when it is on. Generation's own
        checks (section repair, citation correction) use the word check alone, so the meaning check
        changes what the user is told about an answer, never the answer."""
        contradicts = self._contradicts if meaning and self.entailment else None
        # "valid from 1 March 2025" is on the document's first page, and was shown with every passage of it. Below the first line: at
        # the end it would belong to the next section, when the passage runs on into it.
        texts = [h.text.replace("\n", f"\n{h.version}\n", 1) if h.version and "\n" in h.text else f"{h.text}\n{h.version}" for h in hits]
        results = self._worked_out(answer, texts, question, cited=True)
        checks = check_citations(answer, texts, [h.section for h in hits], self.section_paths(hits), contradicts, results)
        if meaning:
            checks = [c for c in checks if not only_says_nothing(c.claim)]
            loosely_cited(checks, texts, self._entails if self.entailment else None, results)
        return checks

    def unsourced(self, answer: str, hits: list[Hit], question: str = "") -> list[str]:
        """The sentences of an answer that cite nothing and that none of its passages backs (see rag.unsourced)."""
        texts = [f"{h.text}\n{h.version}" if h.version else h.text for h in hits]
        return unsourced(answer, texts, self._entails if self.entailment else None, self._worked_out(answer, texts, question))

    @staticmethod
    def summed(sentences: list[str], answer: str, hits: list[Hit], question: str = "") -> list[str]:
        """Those of the sentences without a source that only calculate with numbers of the passages (see rag.unsourced)."""
        texts = [f"{h.text}\n{h.version}" if h.version else h.text for h in hits]
        return summed(sentences, texts, question, calculated(answer, "\n".join(texts), question)) if sentences else []

    @staticmethod
    def _worked_out(answer: str, texts: list[str], question: str, cited: bool = False) -> Callable[[str], set[str]]:
        """For a sentence of the answer: its numbers and dates that are worked out right from the passages (rag.sums, rag.deadlines).
        `cited`: also the words that only tell how a result in it is calculated. The reader is asked to compare it in any case."""
        source = "\n".join(texts)
        known = usable(source, question)
        amounts, dates = calculated(answer, source, question), deadlines.counted_words(answer, source, question)
        return lambda sentence: amounts | dates(sentence) | (about_sums(sentence) if cited and is_sum(sentence, amounts, known, calculation=False) else set())

    def _contradicts(self, pairs: list[tuple[str, str]]) -> list[bool]:
        return [p >= CONTRADICTION for p in self._meaning(pairs, "contradiction")]

    def _entails(self, pairs: list[tuple[str, str]]) -> list[float]:
        return self._meaning(pairs, "entailment")

    def _meaning(self, pairs: list[tuple[str, str]], what: Literal["contradiction", "entailment"]) -> list[float]:
        if self.entailment is None:
            return [0.0] * len(pairs)
        try:
            return getattr(self.entailment, what)(pairs)
        except EntailmentUnavailable as exc:  # e.g. offline before the model was ever downloaded
            warnings.warn(f"The citation meaning check is off for this session: {exc}", stacklevel=2)
            self.entailment = None  # tried once, not on every answer
            return [0.0] * len(pairs)

    def answer(self, question: str, k: int | None = None, mode: str | None = None) -> Answer:
        hits = self.retrieve(question, k or self.default_k(mode))
        text = self.generate(question, hits, mode)
        if more := self.search_again(question, hits, text):
            second = self.generate(question, more, mode)
            if not is_refusal(second):
                return Answer(second, more)
        return Answer(text, hits)

    def warm_up(self) -> list[str]:
        """Load what the first answer needs, so it doesn't wait for it: the embedding model, the re-ranker,
        the meaning-check model and the answer model (about 10 s for qwen2.5:7b on a laptop CPU; the app
        calls this in the background when it starts). Best effort: a step that fails is skipped, and the
        first answer loads it as before. Returns the steps that failed."""
        s = self.settings
        steps: list[tuple[str, Callable[[], object]]] = [("embedding model", lambda: self.store.embed(["warm up"], "query"))]
        if self.store.reranker is not None:
            reranker = self.store.reranker
            steps.append(("re-ranker", lambda: reranker.score("warm up", ["warm up"])))
        if self.entailment is not None:
            entailment = self.entailment
            steps.append(("meaning check", lambda: entailment.contradiction([("warm up", "warm up")])))
        # The same num_ctx as the answer calls: a different one would make Ollama load the model again.
        steps.append(("answer model", lambda: self._llm.generate(
            model=s.llm_model, prompt="", keep_alive=0 if s.cold_calls else s.keep_alive,
            options={"num_ctx": s.num_ctx})))
        failed = []
        for name, step in steps:
            try:
                step()
            except Exception:
                failed.append(name)
        return failed

    def installed_models(self) -> list[str]:
        """Chat models available in the local Ollama install (embedding models excluded)."""
        try:
            names = [m["model"] for m in self._llm.list()["models"]]
        except Exception:
            return []
        return sorted(n for n in names if "embed" not in n)
