"""The web app's server: the page, the library, conversations, and answers as a stream of JSON lines.

It has no password, so it only answers this computer: requests must name it as localhost (a web page elsewhere could otherwise reach it
under a name of its own), and whatever changes something needs a header that other sites can't send."""

from __future__ import annotations

import asyncio
import dataclasses
import html
import json
import os
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from rag import citations, ui, unsourced
from rag.answering import Event, Options, Turn, answer_events
from rag.config import Settings
from rag.conversations import Conversations, new_id
from rag.display import without_citations
from rag.errors import LOCKED_HINT, friendly_error
from rag.loaders import SUPPORTED_LABEL, SUPPORTED_SUFFIXES, document_files, pretty_source, save_document
from rag.pdf import scanned_note
from rag.pdf_pages import PdfPages, version
from rag.pipeline import MODES, IngestReport, RAGPipeline
from rag.store import Hit
from rag.web.markup import answer_html, document_html

STATIC = Path(__file__).with_name("static")
MAX_UPLOAD = 200 * 1024 * 1024
MAX_BODY = 1024 * 1024  # of a request with JSON
DRAFT_EVERY = 0.1  # seconds between two states of an answer that is being written
BEST = 2  # passages shown while the answer is written
AROUND = 200  # characters of a passage next to its answer: what proves it, and a little around it
LOCAL_NAMES = frozenset({"localhost", "127.0.0.1", "[::1]"})
HEADERS = {
    "content-security-policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; connect-src 'self'; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "x-content-type-options": "nosniff", "referrer-policy": "no-referrer", "cross-origin-resource-policy": "same-origin",
}
_KINDS = {".pdf": "PDF", ".docx": "Word", ".html": "Web", ".htm": "Web", ".md": "Notes", ".txt": "Text"}  # on the books
_BAD_NAME = re.compile(r'[<>:"|?*\\/\x00-\x1f]')


def book_name(source: str) -> str:
    """A file's name as a title: "student-handbook" becomes "Student handbook". Names with spaces, dates (2024-05) and codes (BR-05) stay as they are."""
    name = pretty_source(source)
    if " " in name:
        return name
    letter = r"[^\W\d_]"
    words = re.sub(rf"_+|(?<={letter})-(?={letter})|(?<={letter}{{4}})-(?=\d)|(?<=\d)-(?={letter}{{4}})", " ", name).strip()
    return words[:1].upper() + words[1:] if " " in words else name


class Guard:
    """Turns away requests that don't come from the page itself, and adds the headers that keep it from loading anything else."""

    def __init__(self, app: ASGIApp, any_host: bool = False):
        self.app, self.any_host = app, any_host

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        name = re.sub(r":\d+$", "", headers.get("host", "")).lower()
        if not self.any_host and name not in LOCAL_NAMES:
            await JSONResponse({"error": "DocChat only answers on this computer."}, 403)(scope, receive, send)
            return
        if scope["method"] not in ("GET", "HEAD") and "x-docchat" not in headers:
            await JSONResponse({"error": "This request didn't come from DocChat's page."}, 403)(scope, receive, send)
            return

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *((k.encode(), v.encode()) for k, v in HEADERS.items())]
            await send(message)
        await self.app(scope, receive, send_with_headers)


class Job:
    """An answer being written in a thread of its own: it is finished and saved also when the page is closed meanwhile."""

    def __init__(self, conversation: str, question: str):
        self.conversation, self.question = conversation, question
        self.stopped = threading.Event()
        self.listeners: list[Callable[[dict | None], None]] = []


class DocChat:
    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline
        self.conversations = Conversations(pipeline.settings.db_dir / "conversations.sqlite3")
        self.busy = threading.Lock()  # one answer or one update of the index at a time: a laptop has no room for two
        self.indexing = False
        self.job: Job | None = None
        self.stops = 0  # how often Stop was pressed
        self.unreadable: set[str] = set()  # files without text aren't "new" every time
        self.pages = PdfPages()
        self._starters: tuple[str, list[ui.Starter]] = ("", [])
        self._models: tuple[float, list[str]] = (float("-inf"), [])

    # ---------- what the page shows ----------

    def state(self) -> dict:
        store, settings = self.pipeline.store, self.pipeline.settings
        passages = store.passages_by_source()
        on_disk = set(document_files(settings.docs_dir)) if settings.docs_dir.exists() else set()
        if time.monotonic() - self._models[0] > 30:  # when Ollama isn't running, asking takes two seconds
            self._models = (time.monotonic(), self.pipeline.installed_models())
        models = self._models[1] or [settings.llm_model]
        job = self.job
        return {
            "library": [{"source": s, "name": book_name(s), "passages": passages[s], "kind": _KINDS[Path(s).suffix.lower()]} for s in sorted(passages, key=lambda s: book_name(s).lower())],
            "pending": len(on_disk - set(passages) - self.unreadable), "missing": len(set(passages) - on_disk), "indexing": self.indexing,
            "models": models, "model": settings.llm_model if settings.llm_model in models else models[0],
            "passages": {name: self.pipeline.default_k(name) for name in MODES}, "mode": settings.answer_mode,
            "retrieval": settings.retrieval, "rerank": store.reranker is not None, "starters": [s._asdict() for s in self.starters(sorted(passages))],
            "conversations": self.conversations.all(), "supported": sorted(SUPPORTED_SUFFIXES),
            "writing": {"conversation": job.conversation, "question": job.question} if job and not job.stopped.is_set() else None,
        }

    def starters(self, sources: list[str]) -> list[ui.Starter]:
        if not sources:
            return []
        fingerprint = self.pipeline.store.fingerprint()
        if self._starters[0] != fingerprint:
            self._starters = (fingerprint, ui.starters(self.pipeline.store, sources))
        return self._starters[1]

    def document(self, source: str) -> dict | None:
        parts = self.pipeline.store.texts_by_section(source)
        if not parts:
            return None
        markdown = not source.lower().endswith((".pdf", ".txt"))
        title = parts[0][0].split(" > ")[0] if parts[0][0] else book_name(source)
        pages: dict = {}
        if path := self.pdf_path(source):
            try:
                pages = {"pages": self.pages.sizes(path), "version": version(path)}
            except Exception:  # PDFium can't read every file that pypdf can: then the text has to do
                pass
        return {"source": source, "title": title, "pdf": source.lower().endswith(".pdf"), **pages,
                "sections": [{"section": section, "name": section.split(" > ")[-1], "depth": section.count(" > "), "page": page,
                              "html": document_html(text, markdown)} for section, page, text in parts]}

    def pdf_path(self, source: str) -> Path | None:
        docs = self.pipeline.settings.docs_dir.resolve()
        path = (docs / source).resolve()
        return path if path.is_relative_to(docs) and path.suffix.lower() == ".pdf" and path.is_file() else None

    # ---------- answers ----------

    def ask(self, conversation: str, question: str, options: Options, model: str, fresh: bool, listener: Callable[[dict | None], None]) -> bool:
        """Start answering; False when another answer is being written or documents are being read."""
        stops = self.stops
        if self.job and self.job.stopped.is_set():
            if not self.busy.acquire(timeout=90):  # the model only notices a stop with its next word
                return False
        elif not self.busy.acquire(blocking=False):
            return False
        if self.stops != stops:  # stopped again while it waited for the answer before
            self.busy.release()
            listener(None)
            return True
        job = self.job = Job(conversation, question)
        job.listeners.append(listener)
        if model != self.pipeline.settings.llm_model:
            self.pipeline.settings = dataclasses.replace(self.pipeline.settings, llm_model=model)
        threading.Thread(target=self._write, args=(job, options, fresh), daemon=True).start()
        return True

    def _write(self, job: Job, options: Options, fresh: bool) -> None:
        def tell(message: dict | None) -> None:
            for listener in job.listeners:
                listener(message)
        try:
            earlier = self.conversations.turns(job.conversation)
            if again := fresh and bool(earlier) and earlier[-1].question == job.question:  # a new answer takes the old one's place
                earlier = earlier[:-1]
            events = answer_events(self.pipeline, job.question, earlier, options, fresh)
            last_draft, last_status = 0.0, ""
            for event in events:
                if job.stopped.is_set():
                    events.close()  # type: ignore[attr-defined]  # a generator; this ends the model's work
                    break
                if event.kind == "draft":
                    if time.perf_counter() - last_draft < DRAFT_EVERY:
                        continue
                    last_draft = time.perf_counter()
                elif event.kind == "status":
                    if event.text == last_status:
                        continue
                    last_status = event.text
                if event.turn:
                    self.conversations.add(job.conversation, event.turn, replace=again)
                tell(event_json(event, len(earlier)))
        except Exception as exc:  # most often: Ollama is not running or the model isn't pulled
            tell({"kind": "error", "text": friendly_error(exc)})
        finally:
            if self.job is job:
                self.job = None
            self.busy.release()
            tell(None)

    def stop(self) -> None:
        self.stops += 1
        if self.job:
            self.job.stopped.set()

    # ---------- the library ----------

    def update_index(self, full: bool) -> list[dict]:
        if not self.busy.acquire(blocking=False):
            return [{"kind": "warning", "text": "An answer is being written. Update the index when it is finished."}]
        self.indexing, start = True, time.perf_counter()
        try:
            report = self.pipeline.ingest(reset=True) if full else self.pipeline.update()
        except Exception as exc:
            return [{"kind": "error", "text": f"{friendly_error(exc)} Your documents can be searched as before."}]
        finally:
            self.indexing = False
            self.busy.release()
        self.unreadable = set(report.skipped)
        return report_messages(report, time.perf_counter() - start)


# ---------- JSON for the page ----------

def report_messages(report: IngestReport, seconds: float) -> list[dict]:
    changes = [f"{verb} {ui.plural(len(files), 'document')}" for verb, files in
               (("added", report.added), ("updated", report.changed), ("removed", report.removed)) if files]
    took = ui.plural(max(1, round(seconds)), "second")
    if report.full:
        text = f"Read {ui.plural(report.files, 'document')} in {took}."
    elif changes:
        text = f"{', '.join(changes).capitalize()} in {took}."
    else:
        text = "Everything is up to date."
    warnings = [f"{s} has no text that can be read. It may be empty or scanned." for s in report.skipped]
    warnings += [f"{s} couldn't be opened. {LOCKED_HINT}" for s in report.locked]
    warnings += [f"{s}: {scanned_note(pages)}." for s, pages in report.scanned_pages.items()]
    if report.unsupported:
        warnings.append(f"{ui.plural(len(report.unsupported), 'file')} of another type left out: {', '.join(report.unsupported)}. "
                        f"DocChat reads {SUPPORTED_LABEL}.")
    return [{"kind": "success", "text": text}, *({"kind": "warning", "text": w} for w in warnings)]


def passage_json(hits: list[Hit], n: int, claims: list[str], near: bool = False) -> dict:
    """`claims`: the sentences whose proof is marked. `near`: the passage doesn't clearly say them, so only what comes closest is."""
    hit = hits[n - 1]
    title, place = ui._title_and_place(hit)
    text = ui._passage(hit, claims, AROUND)
    return {"n": n, "title": title, "place": place, "source": hit.source, "section": hit.section, "page": hit.page,
            "html": text.replace("<mark>", '<mark class="near">') if near else text, "near": near,
            "marks": [html.unescape(m) for m in re.findall(r"<mark>(.*?)</mark>", text)]}


def turn_json(turn: Turn, index: int) -> dict:
    name = f"t{index}"
    cited = [] if turn.refused else [n for n in ui.cited_ids(turn.answer) if 1 <= n <= len(turn.hits)]
    claims = {n: [c.claim for c in turn.checks if n in c.cited and c.status == "supported" and not c.loose] for n in cited}
    near = {n: [c.claim for c in turn.checks if n in c.cited and c.loose] for n in cited if not claims[n]}
    return {
        "name": name, "question": turn.question, "searched": turn.searched, "saved": turn.saved, "took": turn.took, "details": turn.details,
        "html": answer_html(without_citations(turn.answer), name) if turn.refused else answer_html(turn.answer, name, turn.checks, turn.unsourced), "text": turn.answer,
        "cited": [passage_json(turn.hits, n, claims[n] or near[n], bool(near.get(n))) for n in cited],
        "others": [passage_json(turn.hits, n, []) for n in range(1, len(turn.hits) + 1) if n not in cited],
        "books": turn.proving(), "verdict": ui.verdict(turn.checks) if turn.checks else "", "good": all(c.status == "supported" and not c.loose for c in turn.checks),
        "issues": citations.issues(turn.checks), "rules": [{"n": n, "text": rule} for n, rule in turn.rules],
        "unsourced": unsourced.note(turn.unsourced, turn.summed) if turn.unsourced else "",
    }


def event_json(event: Event, index: int) -> dict:
    if event.turn:
        return {"kind": "done", "turn": turn_json(event.turn, index)}
    if event.kind == "reading":
        places: dict[str, list[str]] = {}
        sources: dict[str, str] = {}
        for hit in event.hits:
            title, place = ui._title_and_place(hit)
            sources.setdefault(title, hit.source)
            if place not in places.setdefault(title, []):
                places[title].append(place)
        return {"kind": "reading", "passages": len(event.hits), "documents": [{"title": t, "source": sources[t], "places": p} for t, p in places.items()],
                "best": [passage_json(event.hits, n, []) for n in range(1, min(BEST, len(event.hits)) + 1)]}
    if event.kind == "draft":
        return {"kind": "draft", "html": answer_html(event.text, f"t{index}")}
    return {"kind": event.kind, "text": event.text}


# ---------- routes ----------

def create_app(pipeline: RAGPipeline, any_host: bool = False) -> Starlette:
    chat = DocChat(pipeline)

    async def page(request: Request) -> Response:
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})

    async def body_of(request: Request) -> dict:
        raw = b""
        async for part in request.stream():
            raw += part
            if len(raw) > MAX_BODY:
                raise ValueError("The question is too long.")
        data = json.loads(raw or b"{}")
        if not isinstance(data, dict):
            raise ValueError("A JSON object was expected.")
        return data

    async def state(request: Request) -> Response:
        try:
            return JSONResponse(await run_in_threadpool(chat.state))
        except Exception as exc:
            return JSONResponse({"error": friendly_error(exc)}, 500)

    async def conversation(request: Request) -> Response:
        name = request.path_params["name"]
        if request.method == "DELETE":
            await run_in_threadpool(chat.conversations.delete, name)
            return JSONResponse({})
        turns = await run_in_threadpool(chat.conversations.turns, name)
        return JSONResponse({"turns": await run_in_threadpool(lambda: [turn_json(t, i) for i, t in enumerate(turns)])})

    async def document(request: Request) -> Response:
        found = await run_in_threadpool(chat.document, request.query_params.get("source", ""))
        return JSONResponse(found) if found else JSONResponse({"error": "This document is no longer in your library."}, 404)

    async def pdf_page(request: Request) -> Response:
        try:
            path = chat.pdf_path(request.query_params["source"])
            if path is None:
                raise FileNotFoundError
            picture = await run_in_threadpool(chat.pages.picture, path, int(request.query_params["page"]), int(request.query_params["width"]))
        except Exception:  # a page that isn't there or can't be drawn
            return JSONResponse({"error": "This page can't be shown."}, 404)
        return Response(picture, media_type="image/png", headers={"cache-control": "private, max-age=604800"})  # the address holds the version

    async def proof(request: Request) -> Response:
        try:
            data = await body_of(request)
            path, page, marks = chat.pdf_path(str(data.get("source"))), data.get("page"), data.get("marks")
            if path is None or type(page) is not int or not isinstance(marks, list) or len(marks) > 100:
                raise ValueError("The page or its marks are missing.")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 400)
        try:
            places = await run_in_threadpool(chat.pages.find, path, page, [str(m)[:5000] for m in marks])
        except Exception:
            places = []
        return JSONResponse({"places": [dataclasses.asdict(p) for p in places]})

    async def ask(request: Request) -> Response:
        try:
            data = await body_of(request)
            question = str(data.get("question", "")).strip()
            mode, retrieval, top_k = data.get("mode"), data.get("retrieval"), data.get("top_k")
            if not question or mode not in MODES or retrieval not in ("hybrid", "vector") or not (top_k is None or type(top_k) is int and 1 <= top_k <= 20):
                raise ValueError("The question or a setting is missing.")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 400)
        options = Options(mode, top_k, retrieval, bool(data.get("rerank", True)))
        name = data.get("conversation")
        name = name if isinstance(name, str) and re.fullmatch(r"[0-9a-f]{32}", name) else new_id()
        loop, queue = asyncio.get_running_loop(), asyncio.Queue[dict | None]()

        def listener(message: dict | None) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, message)
            except RuntimeError:  # the server is shutting down
                pass
        model = str(data.get("model") or chat.pipeline.settings.llm_model)
        if not await run_in_threadpool(chat.ask, name, question, options, model, bool(data.get("fresh")), listener):
            why = "Your documents are being read." if chat.indexing else "Another answer is still being written."
            return JSONResponse({"error": f"{why} Ask again in a moment."}, 409)

        async def lines() -> AsyncIterator[str]:
            yield json.dumps({"kind": "started", "conversation": name}) + "\n"
            while (message := await queue.get()) is not None:
                yield json.dumps(message, ensure_ascii=False) + "\n"
        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"cache-control": "no-store"})

    async def stop(request: Request) -> Response:
        chat.stop()
        return JSONResponse({})

    async def upload(request: Request) -> Response:
        name = request.path_params["name"]
        if _BAD_NAME.search(name) or name.startswith((".", "~$")) or Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            return JSONResponse({"error": f"DocChat can't read {name}. It reads {SUPPORTED_LABEL}."}, 415)
        data = bytearray()
        try:
            async for part in request.stream():
                data += part
                if len(data) > MAX_UPLOAD:
                    return JSONResponse({"error": f"{name} is larger than 200 MB."}, 413)
        except ClientDisconnect:
            return Response(status_code=400)

        def save() -> bool:
            docs = chat.pipeline.settings.docs_dir
            docs.mkdir(parents=True, exist_ok=True)
            return save_document(docs, name, bytes(data))
        try:
            return JSONResponse({"replaced": await run_in_threadpool(save)})
        except OSError as exc:
            return JSONResponse({"error": f"{name} couldn't be saved ({exc.strerror or type(exc).__name__}). If it is open in another program, "
                                          "close it there and add it again."}, 409)

    async def index(request: Request) -> Response:
        try:
            full = bool((await body_of(request)).get("full"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 400)
        return JSONResponse({"messages": await run_in_threadpool(chat.update_index, full)})

    async def health(request: Request) -> Response:
        return Response("ok", media_type="text/plain")

    routes: Iterable[Any] = [
        Route("/", page), Route("/c/{name}", page), Route("/health", health),
        Route("/api/state", state), Route("/api/ask", ask, methods=["POST"]), Route("/api/stop", stop, methods=["POST"]),
        Route("/api/conversations/{name}", conversation, methods=["GET", "DELETE"]),
        Route("/api/document", document), Route("/api/page", pdf_page), Route("/api/proof", proof, methods=["POST"]),
        Route("/api/documents/{name}", upload, methods=["PUT"]), Route("/api/index", index, methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC)),
    ]
    app = Starlette(routes=list(routes), middleware=[Middleware(Guard, any_host=any_host)])
    app.state.chat = chat
    return app


def serve(host: str = "127.0.0.1", port: int = 8500, open_page: bool = True) -> None:
    import webbrowser

    import uvicorn
    pipeline = RAGPipeline(Settings())
    # Load the models while the user reads the page and types, not on their first question (~10 s on a CPU).
    threading.Thread(target=pipeline.warm_up, daemon=True).start()
    here = ("127.0.0.1", "localhost", "::1")
    local = host in here or os.getenv("DOCCHAT_BIND") in here  # a container listens everywhere, and Docker decides who gets in
    address = f"http://localhost:{port}"
    print(f"DocChat is ready: {address}" + ("" if local else f"\nAnyone on your network can open it too, on port {port}: it has no password."))
    if open_page:
        threading.Timer(1, webbrowser.open, [address]).start()
    uvicorn.run(create_app(pipeline, any_host=not local), host=host, port=port, log_level="warning")
