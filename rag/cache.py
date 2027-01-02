"""Answer cache: asking the same question again returns the saved answer instantly.

An answer takes 1-5 minutes on a laptop CPU, so a repeated question shouldn't cost that again.
The key covers everything that shapes an answer: the question (case and spacing ignored), the
model and answer settings, and a fingerprint of the indexed files. Editing, adding or removing
a document changes the fingerprint, so no answer outlives the documents it came from. Stored in
SQLite next to the index.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from rag.store import Hit

# Bump when prompts or answer post-processing change, so old answers aren't served by new code.
CACHE_VERSION = 41  # 2: citation numbers corrected; 3: broken links restored; 4: nested lists, unbacked sections;
# 5: a rewritten section gets its own list item's passages, not an outer item's; 6: list answers from the chosen
# list only and releases by name or place (1.13.0, which missed this bump), less padding;
# 7: fewer ordinary questions read as list questions; 8: prompts that fit the context window; 9: table rows and column names;
# 10: highest and lowest values compared by code; 11: totals, averages and counts too; 12: per group and ranges; 13: versions of one document;
# 14: lists follow one version; 15: what changed between two versions; 16: unrelated documents left out;
# 17: documents like the one named left out; 18: says what the passages don't say;
# 19: the second highest, the top 3, medians, two groups at once and limits on a group's result; 30: wrong calculations pointed out;
# 31: calculations done before the answer is written; 35: dates counted; 36: by the rule for the case in the question;
# 37: from a date whose month was misread; 38: from the day of the rule's event, and added when the answer leaves it out;
# 39: the calculation shown below an answer that gives only its result; 40: conditions of a price looked up; 41: and said in the request
MAX_ENTRIES = 500
_TABLE = ("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, answer TEXT, hits TEXT, "
          "seconds REAL, created REAL)")


@dataclass
class CachedAnswer:
    answer: str
    hits: list[Hit]
    seconds: float  # how long the answer originally took
    created: float  # unix time


def normalize_question(question: str) -> str:
    return " ".join(question.split()).casefold()


def cache_key(question: str, **settings) -> str:
    payload = json.dumps({"q": normalize_question(question), "v": CACHE_VERSION, **settings},
                         sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


class AnswerCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._run(_TABLE)
        except sqlite3.OperationalError:  # locked or read-only: get and put cope with it
            pass
        except sqlite3.DatabaseError:  # damaged: it only holds copies, so start again
            with contextlib.suppress(OSError, sqlite3.Error):
                self.path.unlink()
                self._run(_TABLE)

    def _run(self, *statements: tuple | str) -> list:
        """Run statements in one transaction and close the file again (Windows keeps open files
        locked). Returns the rows of the last one."""
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                rows = []
                for statement in statements:
                    sql, params = (statement, ()) if isinstance(statement, str) else statement
                    rows = db.execute(sql, params).fetchall()
                return rows
        finally:
            db.close()

    def get(self, key: str) -> CachedAnswer | None:
        """The saved answer, or None. None too when the file can't be read: the question is then answered anew."""
        try:
            rows = self._run(("SELECT answer, hits, seconds, created FROM answers WHERE key = ?", (key,)))
        except sqlite3.Error:
            return None
        if not rows:
            return None
        answer, hits, seconds, created = rows[0]
        return CachedAnswer(answer, [Hit(**h) for h in json.loads(hits)], seconds, created)

    def put(self, key: str, answer: str, hits: list[Hit], seconds: float) -> None:
        """Save an answer. A full disk or a locked file costs the copy, never the answer itself."""
        hits_json = json.dumps([dataclasses.asdict(h) for h in hits], ensure_ascii=False)
        with contextlib.suppress(sqlite3.Error):
            self._run(("INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?)",
                       (key, answer, hits_json, seconds, time.time())),
                      ("DELETE FROM answers WHERE key NOT IN (SELECT key FROM answers ORDER BY created DESC, rowid DESC "
                       "LIMIT ?)",  # rowid: answers saved within one clock tick keep their order
                       (MAX_ENTRIES,)))

    def clear(self) -> None:
        self._run("DELETE FROM answers")

    def __len__(self) -> int:
        return self._run("SELECT COUNT(*) FROM answers")[0][0]

    def __bool__(self) -> bool:
        # Without this an empty cache is falsy (it has __len__), and `if pipeline.cache:` never saved
        # the first answer, so the cache never filled.
        return True
