"""Central configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import overload

ROOT = Path(__file__).resolve().parent.parent

# Bump when chunking/loading changes so old indexes are not silently reused.
INDEX_VERSION = 4  # v4: list entries are indexed on their own too (rag/entries.py)


@overload
def _env_int(name: str, default: int) -> int: ...
@overload
def _env_int(name: str, default: None) -> int | None: ...
def _env_int(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    try:
        return int(value) if value else default
    except ValueError:
        raise ValueError(f"The setting {name} must be a whole number, not '{value}'.") from None


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_DOCS_DIR", ROOT / "data" / "docs")))
    db_dir: Path = field(default_factory=lambda: Path(os.getenv("RAG_DB_DIR", ROOT / "data" / "chroma")))
    # Not "localhost": Windows tries that over IPv6 first, where Ollama doesn't listen, and loses 2 s on every new connection.
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"))
    embed_model: str = field(default_factory=lambda: os.getenv("RAG_EMBED_MODEL", "nomic-embed-text"))
    llm_model: str = field(default_factory=lambda: os.getenv("RAG_LLM_MODEL", "qwen2.5:7b"))
    chunk_size: int = field(default_factory=lambda: _env_int("RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("RAG_CHUNK_OVERLAP", 150))
    # "detailed" or "concise". Each mode has its own default number of passages (see pipeline.MODES).
    answer_mode: str = field(default_factory=lambda: os.getenv("RAG_ANSWER_MODE", "detailed"))
    top_k: int | None = field(default_factory=lambda: _env_int("RAG_TOP_K", None))
    # "hybrid" (embeddings + BM25 keyword search) or "vector" (embeddings only).
    retrieval: str = field(default_factory=lambda: os.getenv("RAG_RETRIEVAL", "hybrid"))
    # Cross-encoder that re-orders the first `rerank_pool` search results: "minilm", "bge" or "off".
    # Chosen on one question set, then checked on held-out ones (docs/EVALUATION.md). The model
    # (~91 MB) is downloaded on first use; if that fails, search keeps its own ranking.
    rerank: str = field(default_factory=lambda: os.getenv("RAG_RERANK", "minilm"))
    rerank_pool: int = field(default_factory=lambda: _env_int("RAG_RERANK_POOL", 20))
    # Also show the list entries closest to a question, each found on its own (rag/entries.py): "1" on, "0" off.
    entry_search: bool = field(default_factory=lambda: os.getenv("RAG_ENTRY_SEARCH", "1") != "0")
    # After an "I don't know", search once more in the documents' likely words (rag/second_search.py): "1" on, "0" off.
    second_search: bool = field(default_factory=lambda: os.getenv("RAG_SECOND_SEARCH", "1") != "0")
    # Meaning check of the citation check shown with an answer (rag/entailment.py): "1" on, "0" off.
    # The model (~87 MB) is downloaded on first use; if that fails, the word check is used alone.
    entailment: bool = field(default_factory=lambda: os.getenv("RAG_ENTAILMENT", "1") != "0")
    # Follow-up questions ("Which Python version does it need?") are rewritten into standalone ones
    # before searching (rag/followup.py): one short model call per question after the first. "0" turns it off.
    followups: bool = field(default_factory=lambda: os.getenv("RAG_FOLLOWUPS", "1") != "0")
    # Chat model that rewrites follow-ups; empty: the answer model (llm_model).
    rewrite_model: str = field(default_factory=lambda: os.getenv("RAG_REWRITE_MODEL", ""))
    # Reuse the saved answer when the same question is asked with the same settings and documents
    # (rag/cache.py). "0" turns it off.
    answer_cache: bool = field(default_factory=lambda: os.getenv("RAG_ANSWER_CACHE", "1") != "0")
    # List questions ("describe every module") get one extra passage per sub-section on top of the
    # normal top-k, within a total budget (~20k characters, about 5k tokens) that leaves room in
    # num_ctx for a long answer.
    expand_lists: bool = field(default_factory=lambda: os.getenv("RAG_EXPAND_LISTS", "1") != "0")
    list_char_budget: int = field(default_factory=lambda: _env_int("RAG_LIST_CHAR_BUDGET", 20000))
    # How detailed answers to list questions are generated: "checklist" (the model is shown the
    # outline of the expanded sections so it cannot silently skip one), "single" or "per-item".
    list_answers: str = field(default_factory=lambda: os.getenv("RAG_LIST_ANSWERS", "checklist"))
    # Show passages without the text they repeat from each other (rag.prompts.compact_texts, and list_texts for
    # list answers): about 18% less prompt for the model to read. Repairs see passages cut to their own section.
    compact_prompt: bool = field(default_factory=lambda: os.getenv("RAG_COMPACT_PROMPT", "1") != "0")
    # Ollama's default context window is small; 10 passages + a long answer needs more room.
    num_ctx: int = field(default_factory=lambda: _env_int("RAG_NUM_CTX", 8192))
    # Cap on answer length (tokens). Without it a 7B model that falls into repetition never stops:
    # one list answer ran for 55 minutes and 8,600+ tokens. The longest normal answer seen is ~1,700.
    max_answer_tokens: int = field(default_factory=lambda: _env_int("RAG_MAX_ANSWER_TOKENS", 3000))
    temperature: float = 0.1
    # Fixed sampling seed for reproducible answers (benchmarks set it with temperature 0). None: random.
    seed: int | None = field(default_factory=lambda: _env_int("RAG_SEED", None))
    # How long Ollama keeps the models loaded after a call (Ollama's default is 5m). Loading qwen2.5:7b takes
    # about 10 s on a laptop CPU, paid again by the first question after every pause longer than this.
    keep_alive: str = field(default_factory=lambda: os.getenv("RAG_KEEP_ALIVE", "30m"))
    # Unload the model after every call, so no call reuses another's cached prompt. A seed alone
    # didn't make answers repeat: a second run with a cached prompt changed a few words. Slow; for
    # benchmarks only.
    cold_calls: bool = field(default_factory=lambda: os.getenv("RAG_COLD_CALLS", "0") == "1")

    @property
    def collection_name(self) -> str:
        """One collection per chunking config, so different configs can be compared side by side."""
        return f"docs_v{INDEX_VERSION}_cs{self.chunk_size}_ov{self.chunk_overlap}"
