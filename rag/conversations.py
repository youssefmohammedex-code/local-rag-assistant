"""Saved conversations, in one SQLite file next to the index. They hold text from your documents, so they stay on this computer."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from rag.answering import Turn

MAX_TITLE = 80
_TABLES = ("CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, updated REAL NOT NULL)",
           "CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, conversation TEXT NOT NULL, data TEXT NOT NULL)")


class Conversations:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run(*((sql, ()) for sql in _TABLES))

    def _run(self, *statements: tuple[str, tuple]) -> list:
        """Run statements in one transaction and close the file again. Returns the rows of the last one."""
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                rows = []
                for sql, params in statements:
                    rows = db.execute(sql, params).fetchall()
                return rows
        finally:
            db.close()

    def all(self) -> list[dict]:
        """The latest first."""
        rows = self._run(("SELECT id, title, updated FROM conversations ORDER BY updated DESC, rowid DESC", ()))
        return [{"id": i, "title": title, "updated": updated} for i, title, updated in rows]

    def turns(self, conversation: str) -> list[Turn]:
        rows = self._run(("SELECT data FROM turns WHERE conversation = ? ORDER BY id", (conversation,)))
        return [Turn.from_dict(json.loads(data)) for (data,) in rows]

    def add(self, conversation: str, turn: Turn, replace: bool = False) -> None:
        """Save a turn; the first one starts the conversation and names it. `replace`: in place of the last one."""
        title = " ".join(turn.question.split())
        title = title if len(title) <= MAX_TITLE else title[:MAX_TITLE].rsplit(" ", 1)[0] + "…"
        drop = [("DELETE FROM turns WHERE id = (SELECT MAX(id) FROM turns WHERE conversation = ?)", (conversation,))] if replace else []
        self._run(*drop, ("INSERT INTO conversations VALUES (?, ?, ?) ON CONFLICT (id) DO UPDATE SET updated = excluded.updated",
                   (conversation, title, time.time())),
                  ("INSERT INTO turns (conversation, data) VALUES (?, ?)", (conversation, json.dumps(turn.to_dict(), ensure_ascii=False))))

    def delete(self, conversation: str) -> None:
        self._run(("DELETE FROM turns WHERE conversation = ?", (conversation,)), ("DELETE FROM conversations WHERE id = ?", (conversation,)))


def new_id() -> str:
    return uuid.uuid4().hex
