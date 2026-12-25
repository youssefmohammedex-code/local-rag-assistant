"""Streamlit chat UI. Run with: streamlit run app.py"""

from __future__ import annotations

import dataclasses
import html
import re
import threading
import time
import uuid
from typing import Any

import streamlit as st

from rag import citations
from rag.config import Settings
from rag.display import CITATION, shown, without_images
from rag.errors import LOCKED_HINT, friendly_error
from rag.exceptions import rules_to_check
from rag.filler import filler_headings
from rag.loaders import SUPPORTED_LABEL, SUPPORTED_SUFFIXES, document_files, pretty_source, save_document
from rag.pdf import scanned_note
from rag.pipeline import MODES, Conversation, RAGPipeline
from rag.second_search import is_refusal
from rag.store import Hit

st.set_page_config(page_title="DocChat · Local RAG", page_icon="📚", layout="centered")

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2.2rem; max-width: 820px;}

.hero h1 {font-size: 2.1rem; font-weight: 750; margin: 0 0 .2rem 0; letter-spacing: -.02em;}
.hero h1 span {background: linear-gradient(90deg, #4f46e5, #0ea5e9); -webkit-background-clip: text;
               background-clip: text; color: transparent;}
.hero p {opacity: .7; margin: 0 0 .9rem 0;}
.pills {display: flex; flex-wrap: wrap; gap: .4rem; margin-bottom: 1.2rem;}
.pill {font-size: .78rem; padding: .18rem .65rem; border-radius: 999px;
       border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07);}
.pill b {font-weight: 650;}
.pill.ok::before {content: "●"; color: #10b981; margin-right: .35rem;}
.pill.warn::before {content: "●"; color: #f59e0b; margin-right: .35rem;}

.welcome {border: 1px solid rgba(128,128,128,.22); border-radius: 14px; padding: 1.1rem 1.25rem;
          background: linear-gradient(135deg, rgba(79,70,229,.07), rgba(14,165,233,.05)); margin-bottom: .8rem;}
.welcome h3 {margin: 0 0 .3rem 0; font-size: 1.1rem;}
.welcome p {margin: 0; opacity: .75; font-size: .92rem;}

.meta {font-size: .76rem; opacity: .6; margin-top: .4rem;}

.src {border: 1px solid rgba(128,128,128,.22); border-radius: 10px; padding: .6rem .8rem; margin-bottom: .55rem;}
.src.cited {border-left: 3px solid #4f46e5;}
.src-head {display: flex; justify-content: space-between; gap: .6rem; align-items: baseline;}
.src-title {font-weight: 650; font-size: .88rem;}
.src-score {font-size: .72rem; opacity: .65; white-space: nowrap;}
.src-path {font-size: .75rem; opacity: .65; margin: .1rem 0 .35rem 0;}
.src {overflow: hidden;}
.src-text {font-size: .8rem; opacity: .85; overflow-wrap: anywhere;}
.src-title {overflow-wrap: anywhere;}
.bar {height: 3px; border-radius: 3px; background: rgba(128,128,128,.18); margin-top: .45rem;}
.bar > div {height: 100%; border-radius: 3px; background: linear-gradient(90deg, #4f46e5, #0ea5e9);}

section[data-testid="stSidebar"] .doc {font-size: .84rem; padding: .3rem .1rem;
       border-bottom: 1px solid rgba(128,128,128,.15); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

VIA_LABEL = {"keyword": "keyword match · ", "both": "keyword + meaning · ", "meaning": "", "entry": "list entry · ",
             "section": "list item · ", "table": "worked out from the whole table · "}

EXAMPLES = [
    "Give me an overview of what these documents cover.",
    "What are the key decisions, and why were they made?",
    "List the main components and how they interact.",
]


# ---------- helpers ----------

@st.cache_resource(show_spinner=False)
def get_pipeline(model: str) -> RAGPipeline:
    pipeline = RAGPipeline(dataclasses.replace(Settings(), llm_model=model))
    # Load the models while the user reads the page and types, not on their first question (~10 s on a CPU).
    threading.Thread(target=pipeline.warm_up, daemon=True).start()
    return pipeline


def cited_ids(text: str) -> set[int]:
    return {int(n) for m in CITATION.finditer(text) for n in re.findall(r"\d+", m.group(1))}


def source_cards(hits: list[Hit], answer: str) -> str:
    used = cited_ids(answer)
    order = sorted(range(len(hits)), key=lambda i: (i + 1 not in used, i))
    cards = []
    for i in order:
        h = hits[i]
        body = h.text.split("\n\n", 1)[1] if h.section and "\n\n" in h.text else h.text
        body = re.sub(r"\*\*|__|`|\|", " ", body)  # drop Markdown emphasis/table syntax for a clean snippet
        body = re.sub(r"\s+", " ", body).strip()
        path = h.section.split(" > ") if h.section else []
        # Markdown docs: use the real "# Title" (export file names are often truncated).
        title = path[0] if path else pretty_source(h.source)
        where = " › ".join(path[1:]) or (f"Page {h.page}" if not path else "Introduction")
        if path and h.source.lower().endswith(".pdf"):
            where += f" · page {h.page}"
        if h.edition:  # two versions of one document look the same otherwise
            where += f" · {pretty_source(h.source)}" + (f", {h.edition} version" if h.edition in ("newest", "older") else "")
        snippet = body[:360] + ("…" if len(body) > 360 else "")
        cards.append(
            f'<div class="src {"cited" if i + 1 in used else ""}">'
            f'<div class="src-head"><span class="src-title">[{i + 1}] {html.escape(title)}</span>'
            f'<span class="src-score">{"cited · " if i + 1 in used else ""}{VIA_LABEL.get(h.via, "")}'
            f'{h.score:.0%} match</span></div>'
            f'<div class="src-path">{html.escape(where)}</div>'
            f'<div class="src-text">{html.escape(snippet)}</div>'
            f'<div class="bar"><div style="width:{max(h.score, 0) * 100:.0f}%"></div></div></div>'
        )
    return "".join(cards)


def render_assistant(message: dict) -> None:
    st.markdown(shown(message["content"]))
    if rules := message.get("rules"):
        quotes = "".join(f'<div class="src-text">“{html.escape(rule)}” [{i}]</div>' for i, rule in rules)
        st.markdown(f'<div class="src"><div class="src-head"><span class="src-title">⚖️ This rule has an exception. Check it yourself: the model '
                    f'often draws the wrong conclusion from one.</span></div>{quotes}</div>', unsafe_allow_html=True)
    if message.get("meta"):
        st.markdown(f'<div class="meta">{message["meta"]}</div>', unsafe_allow_html=True)
    if message.get("question") and st.button("↻ Regenerate", key=f"regen-{message['id']}",
                                             help="Write a new answer instead of the saved one."):
        st.session_state.regenerate = True
        st.session_state.skip_rewrite = True  # message["question"] is already the standalone question
        st.session_state.pending_question = message["question"]
        st.rerun()
    checks = message.get("checks") or []
    problems = citations.issues(checks)
    if problems:
        with st.expander(f"⚠️ Citation check · {citations.summary(checks)}"):
            st.caption("Checked by word overlap with each passage, so a flag means \"verify this\", not \"wrong\".")
            st.markdown("\n".join(f"- {html.escape(without_images(line))}" for line in problems))
    elif checks:
        st.markdown(f'<div class="meta">✓ Citation check · {citations.summary(checks)}</div>',
                    unsafe_allow_html=True)
    if message.get("hits"):
        n_cited = len(cited_ids(message["content"]) & set(range(1, len(message["hits"]) + 1)))
        n_list = sum(h.via == "section" for h in message["hits"])
        list_note = f" · {n_list} added as list items" if n_list else ""
        with st.expander(f"Sources · {n_cited} cited of {len(message['hits'])} retrieved{list_note}"):
            st.markdown(source_cards(message["hits"], message["content"]), unsafe_allow_html=True)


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
    st.markdown("### ⚙️ Answer settings")
    mode_label = st.segmented_control("Answer length", ["Detailed", "Concise"], default="Detailed",
                                      help="Detailed retrieves more passages and writes a full, structured answer.")
    mode = (mode_label or "Detailed").lower()
    model = st.selectbox("Model", models, index=models.index(defaults.llm_model) if defaults.llm_model in models else 0,
                         help="Any chat model installed in Ollama. Bigger models are smarter but slower on CPU.") \
        or defaults.llm_model  # None only for an empty list
    with st.expander("Advanced"):
        top_k = st.slider("Passages to retrieve", 1, 20, MODES[mode].k,
                          help="More passages give the model more to work with, but answers take longer.")
        search_label = st.radio("Search", ["Hybrid", "Meaning only"], horizontal=True,
                                help="Hybrid combines meaning-based search with keyword search, so exact "
                                     "IDs and names (e.g. D13, BR-05) are found too.") or "Hybrid"
        retrieval = "hybrid" if search_label == "Hybrid" else "vector"
        rerank = st.toggle("Re-rank results", value=bool(defaults.rerank) and defaults.rerank != "off",
                           help="A small cross-encoder reads the question and each of the top 20 passages "
                                "together and re-orders them. About a second per question; the model "
                                "(~91 MB) is downloaded the first time.")

    pipeline = get_pipeline(model)
    indexed = set(pipeline.store.sources())
    on_disk = docs_on_disk(pipeline.settings)

    st.markdown("### 📚 Library")
    uploads = st.file_uploader("Add documents", type=[s.lstrip(".") for s in SUPPORTED_SUFFIXES],
                               accept_multiple_files=True, label_visibility="collapsed")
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
        reindex(pipeline, f"Indexing {len(new_uploads)} new file(s)…", notes)

    for kind, message in st.session_state.pop("flash", []):
        getattr(st, kind)(message)

    pending = on_disk - indexed - st.session_state.get("skipped", set())
    missing = indexed - on_disk
    if pending:
        st.warning(f"{len(pending)} file(s) not indexed yet.")
    if missing:
        st.warning(f"{len(missing)} indexed file(s) were removed from disk. Update the index to drop them.")
    if st.button("Update index", use_container_width=True, type="primary" if pending or missing else "secondary",
                 help="Embeds only new and edited files and drops removed ones. Edits made outside the app "
                      "are picked up too."):
        reindex(pipeline, "Updating the index… (about 1 s per 5 new passages)")
    if st.button("Rebuild from scratch", use_container_width=True,
                 help="Re-embeds every document. Only needed if something looks wrong with the index."):
        reindex(pipeline, "Embedding every document… (about 1 s per 5 passages)", full=True)

    for source in sorted(indexed):
        st.markdown(f'<div class="doc" title="{html.escape(source)}">📄 {html.escape(pretty_source(source))}</div>',
                    unsafe_allow_html=True)

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- header ----------

chunk_count = pipeline.store.count()
status = "ok" if chunk_count else "warn"
st.markdown(
    f"""<div class="hero"><h1>📚 <span>DocChat</span></h1>
    <p>Ask questions about your documents. Everything runs locally on this machine.</p></div>
    <div class="pills">
      <span class="pill {status}"><b>{len(indexed)}</b>&nbsp;documents · <b>{chunk_count}</b>&nbsp;passages</span>
      <span class="pill">Model&nbsp;<b>{html.escape(model)}</b></span>
      <span class="pill">Mode&nbsp;<b>{mode}</b> · k={top_k} · {search_label.lower()} search{" + re-ranking" if rerank and pipeline.store.reranker else ""}</span>
    </div>""",
    unsafe_allow_html=True,
)

# ---------- conversation ----------

messages: list[dict] = st.session_state.setdefault("messages", [])
question = st.chat_input("Ask something about your documents…") or st.session_state.pop("pending_question", None)

if not messages and not question:
    st.markdown(
        '<div class="welcome"><h3>👋 What would you like to know?</h3>'
        "<p>Answers come only from your documents, with numbered citations you can check in "
        "<b>Sources</b>. Try one of these:</p></div>",
        unsafe_allow_html=True,
    )
    for example in EXAMPLES:
        if st.button(f"💬 {example}", use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()

for message in messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "📚"):
        if message["role"] == "user":
            st.markdown(message["content"])
            if message.get("searched", message["content"]) != message["content"]:
                st.markdown(f'<div class="meta">🔎 Searched for: {html.escape(message["searched"])}</div>',
                            unsafe_allow_html=True)
        else:
            render_assistant(message)

if question:
    # Earlier questions, as they were searched, so a follow-up can be rewritten (rag/followup.py).
    history = [m.get("searched") or m["content"] for m in messages if m["role"] == "user"]
    # The answer to each of them, None when there wasn't one (no documents, an error).
    answers = [next((a["content"] for a in messages[i + 1:i + 2] if a["role"] == "assistant" and a.get("hits")), None)
               for i, m in enumerate(messages) if m["role"] == "user"]
    user_message = {"role": "user", "content": question}
    messages.append(user_message)
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
        if not st.session_state.pop("skip_rewrite", False) and chunk_count and history:
            try:
                with st.spinner("Reading your question in the context of the conversation…"):
                    question = pipeline.standalone_question(question, history, answers[-1], answers[:-1])
            except Exception:  # Ollama problems are reported by the answer step below
                pass
        user_message["searched"] = question
        # A rewritten follow-up is answered with the conversation in view, so a wrong rewrite can't steer it.
        conversation = Conversation(tuple(history), user_message["content"]) \
            if question != user_message["content"] else None
        if conversation:
            st.markdown(f'<div class="meta">🔎 Searched for: {html.escape(question)}</div>', unsafe_allow_html=True)

    with st.chat_message("assistant", avatar="📚"):
        reply: dict[str, Any]
        if chunk_count == 0:
            reply = {"role": "assistant",
                     "content": "Your library is empty. Add files in the sidebar, "
                                "then click **Update index**."}
            render_assistant(reply)
        elif saved := (pipeline.cache.get(pipeline.answer_key(question, top_k, mode, retrieval, rerank,
                                                                   conversation=conversation))
                       if pipeline.cache and not st.session_state.pop("regenerate", False) else None):
            when = time.strftime("%d %b %H:%M", time.localtime(saved.created))
            reply = {"role": "assistant", "content": saved.answer, "hits": saved.hits, "question": question,
                     "id": uuid.uuid4().hex,
                     "meta": f"⚡ Saved answer from {when} (it took {saved.seconds:.0f}s): same question, settings "
                             "and documents", "checks": pipeline.check_citations(saved.answer, saved.hits),
                     "rules": rules_to_check(question, saved.answer, saved.hits)}
            render_assistant(reply)
        else:
            try:
                start = time.perf_counter()
                with st.spinner("Searching your documents…"):
                    hits = pipeline.retrieve(question, top_k, retrieval, rerank)
                placeholder, text, last_paint = st.empty(), "", 0.0
                placeholder.markdown('<span class="meta">Thinking…</span>', unsafe_allow_html=True)
                for token in pipeline.stream(question, hits, mode=mode, conversation=conversation):
                    text += token
                    if time.perf_counter() - last_paint > 0.08:
                        placeholder.markdown(shown(text) + " ▍")
                        last_paint = time.perf_counter()
                found_again = False
                if is_refusal(text):
                    placeholder.markdown(shown(text))
                    with st.spinner("Not found. Searching again, in the words your documents may use… (about a minute)"):
                        if more := pipeline.search_again(question, hits, text, retrieval, rerank):
                            second = "".join(pipeline.stream(question, more, mode=mode, conversation=conversation))
                            if not is_refusal(second):
                                text, hits, found_again = second, more, True
                left_out, shortened = pipeline.last_stats.left_out, pipeline.last_stats.shortened  # before any repair
                n_filler, n_repaired = len(filler_headings(text)), 0
                if n_filler:
                    placeholder.markdown(shown(text))
                    with st.spinner(f"Filling in {n_filler} section(s) the model left empty…"):
                        text, n_repaired = pipeline.repair_filler(question, hits, text)
                text = citations.tidy_citations(text, len(hits), [h.text for h in hits])  # runnable code, real links
                text, corrected = pipeline.fix_citations(text, hits)
                placeholder.empty()
                stats = pipeline.last_stats
                meta = (f"{html.escape(model)} · {len(hits)} passages · {stats.tokens} tokens · "
                        f"{stats.tokens_per_second:.1f} tok/s · {time.perf_counter() - start:.0f}s")
                if not stats.tokens:  # what changed between two versions (rag.changes)
                    meta = f"Compared without the model · {len(hits)} passages · {time.perf_counter() - start:.0f}s"
                if found_again:
                    meta += " · found on a second search"
                if left_out:
                    meta += f" · no room for the last {left_out} passage(s)"
                if shortened:
                    meta += f" · {shortened} passage(s) shortened to fit"
                if n_repaired:
                    meta += f" · {n_repaired} empty section(s) filled in"
                if corrected:
                    changes = ", ".join(f"[{', '.join(map(str, c.cited))}] → [{c.fix}]" for c in corrected)
                    meta += (f' · <span title="{html.escape(changes)}">{len(corrected)} citation number(s) '
                             "corrected</span>")
                checks = pipeline.check_citations(text, hits)
                reply = {"role": "assistant", "content": text.strip(), "hits": hits, "meta": meta,
                         "checks": checks, "rules": rules_to_check(question, text, hits)}
                if pipeline.cache:  # keyed after retrieval: re-ranking may have switched itself off
                    pipeline.cache.put(pipeline.answer_key(question, top_k, mode, retrieval, rerank, conversation=conversation),
                                       reply["content"], hits, time.perf_counter() - start)
                render_assistant(reply)
            except Exception as exc:  # most often: Ollama is not running or the model isn't pulled
                reply = {"role": "assistant", "content": f"⚠️ {friendly_error(exc)}"}
                st.markdown(reply["content"])
    messages.append(reply)
