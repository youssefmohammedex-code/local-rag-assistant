"""Chroma vector store with embeddings computed locally by Ollama."""

from __future__ import annotations

import contextlib
import hashlib
import re
import warnings
from collections import Counter
from dataclasses import dataclass, replace

import chromadb
import numpy as np
import ollama

from rag import tables
from rag.bm25 import BM25, identifiers, reciprocal_rank_fusion
from rag.chunking import Chunk, without_lookahead
from rag.config import Settings
from rag.entries import embedded_text
from rag.errors import IndexDamagedError
from rag.rerank import CrossEncoder, RerankUnavailable

SEARCH_MODES = ("hybrid", "vector")
CANDIDATE_POOL = 50  # candidates taken from each ranking before fusion
# An exact code found in at most this many passages says where the answer is; two passages may share one by overlap.
RARE_CODE = 3
# Vector indexes Chroma may keep in memory. DocChat opens two, but Chroma's own limit (a fifth of the open files allowed,
# 102 on Windows) is split over 64 slots of one index each: two collections in the same slot, 1 index in 64, push each
# other out, and a small one can't be read again before a restart (chroma-core/chroma issue 7946).
INDEX_CACHE = 20480
_ORDER = re.compile(r"::s(\d+)::c(\d+)$")  # section index and chunk index inside a chunk id


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    page: int
    score: float  # cosine similarity, higher is better
    section: str = ""
    # "meaning" (vector), "keyword" (BM25), "both", "section" (list expansion), "entry" (rag.entries) or "table" (rag.extremes)
    via: str = "meaning"
    id: str = ""
    note: str = ""  # what the prompt says about it, for a row found by comparing a table (rag.extremes)
    # Set when passages of another version of its document were found too (rag.versions):
    version: str = ""  # what the document says about its own date
    edition: str = ""  # "newest", "older", "unknown", or "separate" when the question names what only one of them is about
    not_in: str = ""  # "brio-2": the documents of the same kind, found too, that have no such section (rag.similar)

    def truncated(self, max_chars: int) -> Hit:
        if len(self.text) <= max_chars:
            return self
        return replace(self, text=self.text[:max_chars].rsplit(" ", 1)[0] + " …")


def open_client(path: str):
    """A Chroma client in this process with room for INDEX_CACHE indexes; Chroma has no setting for it."""
    try:
        from chromadb.api.rust import RustBindingsAPI
    except ImportError:  # Chroma before 1.0 doesn't have this cache
        return chromadb.PersistentClient(path=path)
    if not hasattr(RustBindingsAPI, "_docchat_start"):
        start = RustBindingsAPI.start

        def start_with_room(self) -> None:
            self.hnsw_cache_size = max(INDEX_CACHE, getattr(self, "hnsw_cache_size", 0))
            start(self)

        setattr(RustBindingsAPI, "_docchat_start", start)
        setattr(RustBindingsAPI, "start", start_with_room)
    return chromadb.PersistentClient(path=path)


class VectorStore:
    def __init__(self, settings: Settings, collection_name: str | None = None):
        self.settings = settings
        self.name = collection_name or settings.collection_name
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._client = open_client(str(settings.db_dir))
            self._collection = self._get_collection()
            self._entries = self._get_collection("_entries")
        except Exception as exc:
            if any(sign in str(exc) for sign in ("malformed", "not a database")):  # SQLite's codes 11 and 26
                raise IndexDamagedError(
                    f"The search index is damaged and can't be read. Your documents are not affected. Close DocChat, delete "
                    f"the file {settings.db_dir / 'chroma.sqlite3'}, start it again and update the index.") from exc
            raise
        self._ollama = ollama.Client(host=settings.ollama_host)
        self._bm25: tuple[list[str], BM25] | None = None
        self._heading_ids: dict[str, set[str]] = {}
        self._bm25_key: tuple | None = None
        self._fingerprint_key: tuple | None = None
        self._fingerprint = ""
        # (query, texts) -> relevance scores, or None to keep the fused ranking. Replaceable in tests.
        self.reranker = CrossEncoder(settings.rerank) if settings.rerank not in ("", "off") else None

    def _get_collection(self, suffix: str = ""):
        # The embedding model is recorded so an index built with another model is rebuilt, not mixed.
        return self._client.get_or_create_collection(
            self.name + suffix, metadata={"hnsw:space": "cosine", "embed_model": self.settings.embed_model})

    def built_with_current_model(self) -> bool:
        return (self._collection.metadata or {}).get("embed_model") == self.settings.embed_model

    def file_hashes(self) -> dict[str, str]:
        """{source: fingerprint of the file it was indexed from}; "" for indexes built before
        fingerprints were stored."""
        if self.count() == 0:
            return {}
        return {m["source"]: m.get("file_hash", "") for m in self._collection.get(include=["metadatas"])["metadatas"]}

    def fingerprint(self) -> str:
        """Changes whenever the indexed content does: any file added, edited or removed, or another
        collection or embedding model. Re-read only when the index was written."""
        stamp = (self.name, self.count(), self._db_stamp())
        if self._fingerprint_key != stamp:
            files = sorted(self.file_hashes().items())
            payload = repr((self.name, self.settings.embed_model, self.count(), files)).encode()
            self._fingerprint = hashlib.sha256(payload).hexdigest()[:16]
            self._fingerprint_key = stamp
        return self._fingerprint

    def delete_sources(self, sources: list[str]) -> None:
        for source in sources:
            self._collection.delete(where={"source": source})
            self._entries.delete(where={"source": source})
        self._bm25_key = self._fingerprint_key = None

    # nomic-embed-text is trained with task prefixes; using them noticeably improves retrieval.
    def _prefix(self, kind: str) -> str:
        if "nomic" not in self.settings.embed_model:
            return ""
        return "search_query: " if kind == "query" else "search_document: "

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        prefix = self._prefix(kind)
        response = self._ollama.embed(model=self.settings.embed_model, input=[prefix + t for t in texts],
                                      keep_alive=self.settings.keep_alive)
        return response["embeddings"]

    def count(self) -> int:
        return self._collection.count()

    def sources(self) -> list[str]:
        """Distinct document paths currently in the index."""
        return sorted(self.passages_by_source())

    def passages_by_source(self) -> dict[str, int]:
        """How many passages each document in the index has."""
        if self.count() == 0:
            return {}
        return dict(Counter(str(m["source"]) for m in self._collection.get(include=["metadatas"])["metadatas"]))

    def reset(self) -> None:
        for name in (self.name, f"{self.name}_entries"):
            with contextlib.suppress(Exception):  # collection did not exist
                self._client.delete_collection(name)
        self._collection = self._get_collection()
        self._entries = self._get_collection("_entries")
        self._bm25_key = self._fingerprint_key = None

    def embed_chunks(self, chunks: list[Chunk], batch_size: int = 32) -> list[list[float]]:
        return self._embed_texts([c.text for c in chunks], batch_size)

    def embed_entries(self, entries: list[Chunk], batch_size: int = 32) -> list[list[float]]:
        return self._embed_texts([embedded_text(e) for e in entries], batch_size)

    def _embed_texts(self, texts: list[str], batch_size: int) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            vectors.extend(self.embed(texts[i : i + batch_size], kind="document"))
        return vectors

    def add(self, chunks: list[Chunk], embeddings: list[list[float]] | None = None, batch_size: int = 256,
            hashes: dict[str, str] | None = None) -> None:
        """Store chunks. Pass precomputed `embeddings` to separate the slow, failure-prone
        embedding step from the write, and `hashes` ({source: file fingerprint}) so later updates
        can tell which files changed."""
        hashes = hashes or {}
        if embeddings is None:
            embeddings = self.embed_chunks(chunks)
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks must have the same length")
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._collection.add(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                embeddings=embeddings[i : i + batch_size],
                metadatas=[{"source": c.source, "page": c.page, "section": c.section,
                            "file_hash": hashes.get(c.source, "")} for c in batch],
            )
        self._bm25_key = self._fingerprint_key = None

    def add_entries(self, entries: list[Chunk], embeddings: list[list[float]], batch_size: int = 256) -> None:
        """Store list entries (rag.entries), apart from the passages: they are never ranked against each other."""
        for i in range(0, len(entries), batch_size):
            batch = entries[i : i + batch_size]
            self._entries.add(ids=[e.id for e in batch], documents=[e.text for e in batch],
                              embeddings=embeddings[i : i + batch_size],
                              metadatas=[{"source": e.source, "page": e.page, "section": e.section} for e in batch])

    def closest_entries(self, query: str, k: int, shown: list[Hit]) -> list[Hit]:
        """The k entries closest to the query in the documents of `shown`, without those whose text a hit of `shown`
        already holds: entries of other documents were mostly changelog lines about something else. Entries of one
        section come as one hit. Ranked by similarity alone: the re-ranker put the right entry lower."""
        n = min(k, self._entries.count())
        if n == 0 or not shown:
            return []
        got = self._entries.query(query_embeddings=[self.embed([query], kind="query")[0]], n_results=n,
                                  where={"source": {"$in": sorted({h.source for h in shown})}},
                                  include=["documents", "metadatas", "distances"])
        have = [" ".join(h.text.split()) for h in shown]
        hits: dict[tuple, Hit] = {}
        for cid, text, meta, distance in zip(got["ids"][0], got["documents"][0], got["metadatas"][0],
                                             got["distances"][0], strict=True):
            if any(" ".join(text.split()) in t for t in have):
                continue
            key = (meta["source"], meta["page"], meta["section"])
            if key in hits:
                hits[key] = replace(hits[key], text=f"{hits[key].text}\n{text}")
            else:
                full = f"{meta['section']}\n\n{text}" if meta["section"] else text
                hits[key] = Hit(full, meta["source"], int(meta["page"]), 1 - distance, meta["section"], "entry", cid)
        return list(hits.values())

    def _db_stamp(self) -> tuple[int, ...]:
        """Changes whenever any process writes the index (Chroma keeps it in SQLite)."""
        files = [self.settings.db_dir / "chroma.sqlite3", self.settings.db_dir / "chroma.sqlite3-wal"]
        return tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)

    def _keyword_index(self) -> tuple[list[str], BM25]:
        """BM25 over every stored chunk, rebuilt only when the index changes."""
        key = (self.name, self.count(), self._db_stamp())
        if self._bm25_key != key:
            data = self._collection.get(include=["documents", "metadatas"])
            # Title boost: the heading path is already the chunk's first line; adding it once more
            # lets the section *named* "D13" outrank sections that only mention D13 in passing.
            corpus = [f"{m.get('section', '')}\n{d}" for d, m in zip(data["documents"], data["metadatas"], strict=True)]
            self._bm25 = (data["ids"], BM25(corpus))
            self._heading_ids = {cid: identifiers(m.get("section", "").split(" > ")[-1])
                                 for cid, m in zip(data["ids"], data["metadatas"], strict=True)}
            self._words: dict[str, set[str]] = {}
            for m, tf in zip(data["metadatas"], self._bm25[1].term_freqs, strict=True):
                self._words.setdefault(m["source"], set()).update(tf)
            self._bm25_key = key
        assert self._bm25 is not None  # set above on the first call
        return self._bm25

    def search(self, query: str, k: int, mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        """Top-k chunks. "vector" ranks by embedding similarity only; "hybrid" fuses that ranking
        with BM25 keyword ranking (Reciprocal Rank Fusion). Then, if a reranker is set and `rerank`,
        a cross-encoder re-orders the first results. Hit.score is always cosine similarity."""
        reranker = self.reranker if rerank else None
        if mode not in SEARCH_MODES:
            raise ValueError(f"search mode must be one of {SEARCH_MODES}")
        n = self.count()
        if n == 0:
            return []
        query_vector = self.embed([query], kind="query")[0]
        rerank_pool = max(self.settings.rerank_pool, k) if reranker else 0
        # Fixed candidate pool so the ranking doesn't depend on k: top-4 is always a prefix of top-10.
        pool = min(n, max(k, rerank_pool) if mode == "vector" else max(CANDIDATE_POOL, k, rerank_pool))
        vector_ids = self._collection.query(query_embeddings=[query_vector], n_results=pool, include=[])["ids"][0]

        pinned: list[str] = []
        exact: set[str] = set()
        if mode == "vector":
            ranked, keyword_ids = vector_ids, []
        else:
            all_ids, bm25 = self._keyword_index()
            keyword_ids = [all_ids[i] for i in bm25.top(query, pool)]
            # Exact identifiers (D13, BR-05, 0.10.0) are where embeddings are weakest, so trust keywords more.
            query_ids = identifiers(query)
            keyword_weight = 2.0 if query_ids else 1.0
            fused = reciprocal_rank_fusion([vector_ids, keyword_ids], weights=[1.0, keyword_weight])
            # A section whose own heading carries the exact code asked about ("0.10.0", "D13 — ...")
            # goes first. Fusion alone favours passages that appear in both rankings, so many
            # near-misses (0.10.1, 0.10.2, ...) outranked the exact match.
            pinned = [cid for cid in keyword_ids if query_ids & self._heading_ids.get(cid, set())]
            ranked = pinned + [cid for cid in fused if cid not in pinned]
            for code in query_ids:
                having = [cid for cid, tf in zip(all_ids, bm25.term_freqs, strict=True) if code in tf]
                exact.update(having if len(having) <= RARE_CODE else [])
        if reranker:
            ranked = self._rerank(query, ranked[:rerank_pool], pinned, exact)
        ids = ranked[:k]

        via = {i: "both" if i in vector_ids and i in keyword_ids else ("keyword" if i in keyword_ids else "meaning")
               for i in ids}
        return self._hits(ids, query_vector, via)

    def _rerank(self, query: str, ids: list[str], pinned: list[str], exact: set[str]) -> list[str]:
        """Re-order the first candidates by the cross-encoder. Sections whose heading carries the
        exact code asked about stay first: that match is certain, a model score is not. A passage in `exact` holds such
        a code, one that few passages have: it may move up but not down. The model can't read tables of codes and
        numbers, and put the only passage with "P-673" 5th."""
        if self.reranker is None:
            return ids
        rest = [cid for cid in ids if cid not in pinned]
        texts = dict(zip(*self._documents(rest), strict=True))
        try:
            scores = self.reranker.score(query, [texts[cid] for cid in rest])
        except RerankUnavailable as exc:  # e.g. offline before the model was ever downloaded
            warnings.warn(f"Re-ranking is off for this session: {exc}", stacklevel=2)
            self.reranker = None
            return ids
        order = sorted(range(len(rest)), key=lambda i: -scores[i])  # stable: ties keep the fused order
        ranked = [cid for cid in ids if cid in pinned] + [rest[i] for i in order]
        for place, cid in enumerate(ids):
            if cid in exact and ranked.index(cid) > place:
                ranked.remove(cid)
                ranked.insert(place, cid)
        return ranked

    def _documents(self, ids: list[str]) -> tuple[list[str], list[str]]:
        got = self._collection.get(ids=ids, include=["documents"]) if ids else {"ids": [], "documents": []}
        return got["ids"], got["documents"]

    def _hits(self, ids: list[str], query_vector: list[float], via: dict[str, str]) -> list[Hit]:
        """Build Hits in the given order, scoring each by cosine similarity to the query."""
        got = self._collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        by_id = dict(zip(got["ids"], zip(got["documents"], got["metadatas"], got["embeddings"], strict=True),
                         strict=True))
        q = np.asarray(query_vector, dtype=float)
        hits = []
        for chunk_id in ids:
            doc, meta, emb = by_id[chunk_id]
            e = np.asarray(emb, dtype=float)
            cosine = float(e @ q / ((np.linalg.norm(e) * np.linalg.norm(q)) or 1.0))
            section = meta.get("section", "")
            hits.append(Hit(text=self._with_table_head(chunk_id, doc, section), source=meta["source"], page=int(meta["page"]),
                            score=cosine, section=section, via=via[chunk_id], id=chunk_id))
        return hits

    def _with_table_head(self, chunk_id: str, text: str, section: str) -> str:
        """The passage with the column names of a table that began in an earlier passage of its section (rag.tables)."""
        match = _ORDER.search(chunk_id)
        if not match or match.group(2) == "0" or not tables.starts_inside_table(text, section):
            return text
        before = [f"{chunk_id[:match.start(2)]}{i}" for i in range(int(match.group(2)))]
        texts = dict(zip(*self._documents(before), strict=True))
        for cid in reversed(before):
            earlier = texts.get(cid, "")
            if head := tables.last_head(earlier):
                return tables.with_head(text, section, head, texts.get(before[-1], ""))
            if not tables.starts_inside_table(earlier, section):
                break  # the table can't have begun before this passage
        return text

    def section_texts(self, source: str, section: str) -> list[tuple[int, str]]:
        """(page, text) of a section. A PDF's section has one text per page."""
        return [(page, text) for own, page, text in self.texts_by_section(source) if own == section]

    def texts_by_section(self, source: str) -> list[tuple[str, int, str]]:
        """(section, page, text) for every part of a document in its order, put together again from the passages, without the text
        a tiny section borrows from the next one."""
        got = self._collection.get(where={"source": source}, include=["documents", "metadatas"])
        pieces: dict[int, list[tuple[int, str]]] = {}
        about: dict[int, tuple[int, str]] = {}
        for chunk_id, text, meta in zip(got["ids"], got["documents"], got["metadatas"], strict=True):
            if match := _ORDER.search(chunk_id):
                own, part = meta.get("section", ""), int(match.group(1))
                body = text[len(own):].lstrip("\n") if own and text.startswith(own) else text
                pieces.setdefault(part, []).append((int(match.group(2)), body))
                about[part] = (int(meta["page"]), own)
        out = []
        order = sorted(pieces)
        if not order:  # not in the index
            return []
        for part, after in zip(order, [*order[1:], None], strict=True):
            page, own = about[part]
            whole = ""
            for _, body in sorted(pieces[part]):
                shared = next((n for n in range(min(len(whole), len(body), self.settings.chunk_overlap), 0, -1)
                               if whole.endswith(body[:n])), 0)
                whole += body[shared:] if shared or not whole else f"\n{body}"
            if after is not None and len(pieces[part]) == 1:
                whole = without_lookahead(whole, about[after][1], min(pieces[after])[1])
            out.append((own, page, whole))
        return out

    def outline(self, source: str) -> list[tuple[str, str]]:
        """(chunk_id, section path) for every chunk of `source`, in document order."""
        data = self._collection.get(where={"source": source}, include=["metadatas"])
        rows = []
        for chunk_id, meta in zip(data["ids"], data["metadatas"], strict=True):
            match = _ORDER.search(chunk_id)
            order = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
            rows.append((order, chunk_id, meta.get("section", "")))
        return [(chunk_id, section) for _, chunk_id, section in sorted(rows)]

    def words(self, source: str) -> set[str]:
        """Every keyword (as BM25 tokenizes it) that occurs anywhere in `source`, headings included."""
        self._keyword_index()
        return self._words.get(source, set())

    def hits_for(self, ids: list[str], query: str, via: str) -> list[Hit]:
        if not ids:
            return []
        return self._hits(ids, self.embed([query], kind="query")[0], dict.fromkeys(ids, via))

    def similarities(self, query: str, texts: list[str]) -> list[float]:
        """Cosine similarity between a query and short texts, using the same embedding model."""
        q = np.asarray(self.embed([query], kind="query")[0], dtype=float)
        vectors = np.asarray(self.embed(texts, kind="document"), dtype=float)
        norms = np.linalg.norm(vectors, axis=1) * (np.linalg.norm(q) or 1.0)
        return [float(s) for s in (vectors @ q) / np.where(norms == 0, 1.0, norms)]


def children_in_outline(outline: list[tuple[str, str]], parent: str) -> list[tuple[str, str]]:
    """Direct sub-sections of `parent` as (name, first chunk id), in document order.
    parent "" means the top level of the file, for documents without a single title heading."""
    first: dict[str, str] = {}
    for chunk_id, section in outline:
        if not section:
            continue
        if parent:
            if not section.startswith(parent + " > "):
                continue
            child = section[len(parent) + 3:].split(" > ")[0]
        else:
            child = section.split(" > ")[0]
        first.setdefault(child, chunk_id)
    return list(first.items())
