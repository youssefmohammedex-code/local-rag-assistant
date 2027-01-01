"""Streamlit chat UI. Run with: streamlit run app.py"""

from __future__ import annotations

import dataclasses
import html
import threading
import time
from typing import Any

import streamlit as st

from rag import citations, ui
from rag.config import Settings
from rag.display import shown, without_citations, without_images
from rag.errors import LOCKED_HINT, friendly_error
from rag.exceptions import rules_to_check
from rag.filler import filler_headings
from rag.loaders import SUPPORTED_LABEL, SUPPORTED_SUFFIXES, document_files, pretty_source, save_document
from rag.pdf import scanned_note
from rag.pipeline import MODES, Conversation, RAGPipeline
from rag.second_search import is_refusal
from rag.unsourced import note

st.set_page_config(page_title="DocChat", page_icon=str(ui.ICON), layout="wide")

st.html(f"<style>{ui.STYLES.read_text(encoding='utf-8')}</style>")


# ---------- helpers ----------

@st.cache_resource(show_spinner=False)
def get_pipeline(model: str) -> RAGPipeline:
    pipeline = RAGPipeline(dataclasses.replace(Settings(), llm_model=model))
    # Load the models while the user reads the page and types, not on their first question (~10 s on a CPU).
    threading.Thread(target=pipeline.warm_up, daemon=True).start()
    return pipeline


def render_answer(message: dict, turn: str) -> None:
    """An answer with its passages next to it."""
    refused = is_refusal(message["content"])  # nothing to prove: what it cites only shows where it looked
    checks = [] if refused else message.get("checks") or []
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        with st.container(key=f"answer-{turn}"):
            st.markdown(shown(without_citations(message["content"]) if refused else message["content"], turn))
        if rules := message.get("rules"):
            st.html(ui.rules_note(rules))
        if message.get("took"):
            st.html(ui.footnote(message["took"], message.get("details", []), checks))
        if problems := citations.issues(checks):
            with st.expander("Sentences to check", expanded=len(problems) <= 2):
                st.markdown("\n".join(f"- {html.escape(without_images(line))}" for line in problems))
                st.caption("Sentences are compared with their passages word by word, so one listed here may still be right.")
        if own := [] if refused else message.get("unsourced"):
            with st.expander("Sentences without a source"):
                st.markdown("\n".join(f"- {html.escape(without_images(s))}" for s in own))
                st.caption(note(own, message.get("summed", [])))
        if message.get("question") and st.button("Write a new answer", key=f"regen-{turn}", type="tertiary", icon=":material/refresh:",
                                                 help="This one was saved when you asked the same question before."):
            st.session_state.regenerate = True
            st.session_state.skip_rewrite = True  # message["question"] is already the standalone question
            st.session_state.pending_question = message["question"]
            st.rerun()
    with right:
        if message.get("hits"):
            st.html(ui.evidence(message["hits"], "" if refused else message["content"], checks, turn))


def render_question(message: dict) -> None:
    text = html.escape(message["content"]).replace("\n", "<br>")
    searched = message.get("searched", message["content"])
    note = f'<p class="searched">Understood as: {html.escape(searched)}</p>' if searched != message["content"] else ""
    st.html(f'<h2 class="question">{text}</h2>{note}')


def index_summary(report, seconds: float) -> str:
    """'Added 1 file, updated 1 · 42 passages embedded in 9s · 4 files unchanged.'"""
    if report.full:
        return f"Rebuilt the index: {report.chunks} passages from {report.files} file(s) in {seconds:.0f}s."
    parts = [f"{verb} {len(files)} file{'s' if len(files) != 1 else ''}"
             for verb, files in (("added", report.added), ("updated", report.changed), ("removed", report.removed))
             if files]
    if not parts:
        return f"The index is up to date: {report.files} file(s), {report.chunks} passages, nothing to embed."
    text = ", ".join(parts).capitalize() + f" · {report.embedded} passages embedded in {seconds:.0f}s"
    return text + (f" · {report.unchanged} file(s) unchanged." if report.unchanged else ".")


def reindex(pipeline: RAGPipeline, label: str, notes: list[tuple[str, str]] | None = None, full: bool = False) -> None:
    """Update the index (only new, changed and removed files; `full` rebuilds everything) and leave
    a message for the next run. On failure the old index is kept."""
    start = time.perf_counter()
    try:
        with st.spinner(label):
            report = pipeline.ingest(reset=True) if full else pipeline.update()
    except Exception as exc:
        st.session_state.flash = [
            ("error", f"Indexing failed: {friendly_error(exc)} Your previous index is unchanged."), *(notes or [])]
    else:
        flash = [("success", index_summary(report, time.perf_counter() - start))]
        flash += notes or []
        flash += [("warning", f"Skipped **{s}**: no extractable text (empty, unreadable, or a scanned PDF "
                              "that needs OCR).") for s in report.skipped]
        flash += [("warning", f"Couldn't open **{s}**, so its latest version isn't indexed. {LOCKED_HINT}") for s in report.locked]
        flash += [("warning", f"**{s}**: {scanned_note(pages)}.") for s, pages in report.scanned_pages.items()]
        if report.unsupported:
            flash.append(("warning", f"Ignored {len(report.unsupported)} unsupported file(s): "
                                     f"{', '.join(report.unsupported)}. Supported: {SUPPORTED_LABEL}."))
        st.session_state.flash = flash
        st.session_state.skipped = set(report.skipped)  # known-unreadable files aren't "pending"
    st.rerun()


def docs_on_disk(settings: Settings) -> set[str]:
    if not settings.docs_dir.exists():
        return set()
    return set(document_files(settings.docs_dir))  # without hidden files and Word's lock files


# ---------- sidebar ----------

try:
    defaults = Settings()
    bootstrap = get_pipeline(defaults.llm_model)
except Exception as exc:  # a damaged index or a wrong setting: say what to do, not a traceback
    st.error(f"DocChat can't start. {friendly_error(exc)}")
    st.stop()
models = bootstrap.installed_models() or [defaults.llm_model]

with st.sidebar:
    st.html('<div class="wordmark"><i></i>DocChat</div><p class="private">Runs on this computer. Your documents never leave it.</p>')
    if st.session_state.get("messages") and st.button("New conversation", icon=":material/add:", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    library = st.container()  # filled below: which index is shown follows from the model
    st.subheader("Answers", anchor=False)
    mode_label = st.segmented_control("Length", ["Detailed", "Concise"], default="Detailed",
                                      help="Detailed reads more passages and writes a full, structured answer. Concise is faster.")
    mode = (mode_label or "Detailed").lower()
    model = st.selectbox("Model", models, index=models.index(defaults.llm_model) if defaults.llm_model in models else 0,
                         help="Any chat model installed in Ollama. Bigger models are smarter but slower.") \
        or defaults.llm_model  # None only for an empty list
    with st.expander("Search settings"):
        top_k = st.slider("Passages to read", 1, 20, MODES[mode].k,
                          help="More passages give the model more to work with, but answers take longer.")
        search_label = st.radio("Search by", ["Words and meaning", "Meaning only"],
                                help="With words, exact IDs and names such as D13 or BR-05 are found too.") or "Words and meaning"
        retrieval = "hybrid" if search_label == "Words and meaning" else "vector"
        rerank = st.toggle("Sort results by a second model", value=bool(defaults.rerank) and defaults.rerank != "off",
                           help="A small model reads the question with each of the top 20 passages and puts the best first. About a second "
                                "per question; the model (~91 MB) is downloaded the first time.")
        rebuild = st.button("Rebuild the index", use_container_width=True,
                            help="Reads every document again. Only needed if something looks wrong with the search.")

    pipeline = get_pipeline(model)
    passages = pipeline.store.passages_by_source()
    indexed = set(passages)
    on_disk = docs_on_disk(pipeline.settings)

    if rebuild:
        reindex(pipeline, "Reading every document again (about 1 s per 5 passages)", full=True)

with library:
    st.subheader("Library", anchor=False)
    uploads = st.file_uploader("Add documents", type=[s.lstrip(".") for s in SUPPORTED_SUFFIXES],
                               accept_multiple_files=True, label_visibility="collapsed",
                               key="uploads")
    new_uploads = [u for u in uploads or [] if u.file_id not in st.session_state.setdefault("saved_uploads", set())]
    if new_uploads:
        pipeline.settings.docs_dir.mkdir(parents=True, exist_ok=True)
        notes = []
        for u in new_uploads:
            st.session_state.saved_uploads.add(u.file_id)  # also when saving fails: don't try again on every rerun
            try:
                if save_document(pipeline.settings.docs_dir, u.name, u.getbuffer()):
                    notes.append(("info", f"Replaced the existing **{u.name}** with the uploaded version."))
            except OSError as exc:
                notes.append(("error", f"Couldn't save **{u.name}** ({exc.strerror or type(exc).__name__}). If the "
                                       "document is open in another program, close it there and add it again."))
        reindex(pipeline, f"Reading {ui.plural(len(new_uploads), 'new file')}", notes)

    for kind, message in st.session_state.pop("flash", []):
        getattr(st, kind)(message)

    pending = on_disk - indexed - st.session_state.get("skipped", set())
    missing = indexed - on_disk
    if pending:
        st.warning(f"{ui.plural(len(pending), 'file')} in your folder can't be searched yet. Click Update index.")
    if missing:
        st.warning(f"{ui.plural(len(missing), 'document')} no longer in your folder. Click Update index to drop them.")
    if st.button("Update index", use_container_width=True, type="primary" if pending or missing else "secondary",
                 help="Reads new and edited files and drops removed ones, also when you changed them outside the app."):
        reindex(pipeline, "Updating the index (about 1 s per 5 new passages)")
    if passages:
        rows = "".join(f'<li title="{html.escape(s)}, {ui.plural(passages[s], "passage")}"><span>{html.escape(pretty_source(s))}</span><small>{passages[s]:,}</small></li>'
                       for s in sorted(passages, key=lambda s: pretty_source(s).lower()))
        st.html(f'<ul class="docs">{rows}</ul>')

# ---------- conversation ----------

messages: list[dict] = st.session_state.setdefault("messages", [])
question = st.chat_input("Ask a question about your documents", disabled=not indexed) or st.session_state.pop("pending_question", None)


@st.cache_data(show_spinner=False)
def starter_questions(fingerprint: str, _store, sources: list[str]) -> list[str]:
    return [starter.question for starter in ui.starters(_store, sources)]


start_page = st.empty()  # emptied as soon as a question is asked
if not messages and not question:
    with start_page.container():
        if indexed:
            st.html('<div class="start"><h1>Ask your documents</h1><p>Every answer comes from your own files, with <mark>the sentence that '
                    f"proves it</mark> marked next to it.</p></div>{ui.shelf(passages)}")
            for i, starter in enumerate(starter_questions(pipeline.store.fingerprint(), pipeline.store, sorted(indexed))):
                if st.button(starter, key=f"starter-{i}", use_container_width=True):
                    st.session_state.pending_question = starter
                    st.rerun()
        else:
            st.html('<div class="start"><h1>Put your first document on the shelf</h1><p>Add PDFs, Word files, web pages, '
                    "Markdown or text on the left. They stay on this computer, and you can ask about them as soon as they are read.</p></div>"
                    '<div class="shelf"><div class="spine empty"></div><div class="spine empty"></div><div class="spine empty"></div></div>')

for i in range(0, len(messages), 2):  # a question and its answer
    with st.container(key=f"turn-{i}"):
        render_question(messages[i])
        for answer in messages[i + 1:i + 2]:
            render_answer(answer, f"t{i}")

if question:
    if len(messages) % 2:  # the last answer was interrupted
        messages.pop()
    # Earlier questions, as they were searched, so a follow-up can be rewritten (rag/followup.py).
    history = [m.get("searched") or m["content"] for m in messages if m["role"] == "user"]
    # The answer to each of them, None when there wasn't one (no documents, an error).
    answers = [next((a["content"] for a in messages[i + 1:i + 2] if a["role"] == "assistant" and a.get("hits")), None)
               for i, m in enumerate(messages) if m["role"] == "user"]
    turn = f"t{len(messages)}"
    user_message = {"role": "user", "content": question}
    messages.append(user_message)
    with st.container(key=f"turn-{len(messages) - 1}"):
        asked = st.empty()
        with asked:
            render_question(user_message)
        if not st.session_state.pop("skip_rewrite", False) and indexed and history:
            try:
                with st.spinner("Reading your question together with the conversation"):
                    question = pipeline.standalone_question(question, history, answers[-1], answers[:-1])
            except Exception:  # Ollama problems are reported by the answer step below
                pass
        user_message["searched"] = question
        # A rewritten follow-up is answered with the conversation in view, so a wrong rewrite can't steer it.
        conversation = Conversation(tuple(history), user_message["content"]) \
            if question != user_message["content"] else None
        with asked:
            render_question(user_message)

        page = st.empty()  # the answer while it is written, then the finished one
        reply: dict[str, Any]
        if not indexed:
            reply = {"role": "assistant", "content": "Your library is empty. Add files on the left, then click **Update index**."}
        elif saved := (pipeline.cache.get(pipeline.answer_key(question, top_k, mode, retrieval, rerank,
                                                                   conversation=conversation))
                       if pipeline.cache and not st.session_state.pop("regenerate", False) else None):
            when = time.strftime("%d %B, %H:%M", time.localtime(saved.created)).lstrip("0")
            reply = {"role": "assistant", "content": saved.answer, "hits": saved.hits, "question": question,
                     "took": f"Saved answer from {when}",
                     "details": ["Same question, settings and documents", f"Writing it took {saved.seconds:.0f} seconds"],
                     "checks": pipeline.check_citations(saved.answer, saved.hits, question=question),
                            "unsourced": (own := pipeline.unsourced(saved.answer, saved.hits, question)), "summed": pipeline.summed(own, saved.answer, saved.hits, question),
                     "rules": rules_to_check(question, saved.answer, saved.hits)}
        else:
            try:
                start = time.perf_counter()
                with page, st.spinner("Searching your documents"):
                    hits = pipeline.retrieve(question, top_k, retrieval, rerank)
                with page.container():
                    left, right = st.columns([1.7, 1], gap="large")
                    with left:
                        with st.container(key=f"answer-{turn}-draft"):
                            placeholder = st.empty()
                        busy = st.empty()
                    with right:
                        beside = st.empty()
                beside.html(ui.reading(hits))
                text, last_paint = "", 0.0
                with busy, st.spinner("Writing the answer", show_time=True):
                    for token in pipeline.stream(question, hits, mode=mode, conversation=conversation):
                        text += token
                        if time.perf_counter() - last_paint > 0.08:
                            placeholder.markdown(shown(text, turn))
                            last_paint = time.perf_counter()
                found_again = False
                if is_refusal(text):
                    placeholder.markdown(shown(text, turn))
                    with busy, st.spinner("Not found. Searching again in words your documents may use (about a minute)", show_time=True):
                        if more := pipeline.search_again(question, hits, text, retrieval, rerank):
                            beside.html(ui.reading(more))
                            second = "".join(pipeline.stream(question, more, mode=mode, conversation=conversation))
                            if not is_refusal(second):
                                text, hits, found_again = second, more, True
                left_out, shortened = pipeline.last_stats.left_out, pipeline.last_stats.shortened  # before any repair
                n_filler, n_repaired = len(filler_headings(text)), 0
                if n_filler:
                    placeholder.markdown(shown(text, turn))
                    with busy, st.spinner(f"Filling in {ui.plural(n_filler, 'section')} the model left empty", show_time=True):
                        text, n_repaired = pipeline.repair_filler(question, hits, text)
                text = citations.tidy_citations(text, len(hits), [h.text for h in hits])  # runnable code, real links
                text, corrected = pipeline.fix_citations(text, hits)
                stats, seconds = pipeline.last_stats, time.perf_counter() - start
                took = f"Took {seconds:.0f} seconds"
                details = [f"{model} read {ui.plural(len(hits), 'passage')}",
                           f"{ui.plural(stats.tokens, 'token')}, {stats.tokens_per_second:.1f} per second"]
                if not stats.tokens:  # what changed between two versions (rag.changes)
                    details = [f"Compared {ui.plural(len(hits), 'passage')} without the model"]
                if found_again:
                    details.append("Found on a second search")
                if left_out:
                    details.append(f"No room for the last {ui.plural(left_out, 'passage')}")
                if shortened:
                    details.append(f"{ui.plural(shortened, 'passage')} shortened to fit")
                if n_repaired:
                    details.append(f"{ui.plural(n_repaired, 'empty section')} filled in")
                if corrected:
                    details.append("Citation numbers corrected: " + ", ".join(f"{', '.join(map(str, c.cited))} to {c.fix}" for c in corrected))
                reply = {"role": "assistant", "content": text.strip(), "hits": hits, "took": took, "details": details,
                         "checks": pipeline.check_citations(text, hits, question=question), "unsourced": (own := pipeline.unsourced(text, hits, question)), "summed": pipeline.summed(own, text, hits, question), "rules": rules_to_check(question, text, hits)}
                if pipeline.cache:  # keyed after retrieval: re-ranking may have switched itself off
                    pipeline.cache.put(pipeline.answer_key(question, top_k, mode, retrieval, rerank, conversation=conversation),
                                       reply["content"], hits, seconds)
            except Exception as exc:  # most often: Ollama is not running or the model isn't pulled
                reply = {"role": "assistant", "content": friendly_error(exc)}
        messages.append(reply)
        with page.container():
            render_answer(reply, turn)
