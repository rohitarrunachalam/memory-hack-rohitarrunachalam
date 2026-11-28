"""SQLite store for raw notes (word for word, with id and timestamp) plus an FTS5 index.

secure_delete is on and the journal is the plain rollback journal (no WAL), so deleted text is
overwritten and no old pages linger in side files. reset() removes the database files outright.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading

from .notes import render_text

DEFAULT_PATH = "/tmp/memory-hack/memory.db"


class Store:
    def __init__(self, path: str | None = None):
        self.path = path or os.environ.get("MEMORY_DB") or DEFAULT_PATH
        self._lock = threading.RLock()
        self._db: sqlite3.Connection | None = None
        self._open()

    def _open(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        db.execute("PRAGMA secure_delete=ON")
        db.execute("PRAGMA journal_mode=DELETE")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS notes(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT UNIQUE NOT NULL,
                ts TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                raw TEXT NOT NULL,
                text TEXT NOT NULL);
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                id UNINDEXED, text, tokenize='porter unicode61');
        """)
        self._db = db

    def reset(self) -> None:
        """Wipe everything: close, delete the database files, start empty."""
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
            for suffix in ("", "-journal", "-wal", "-shm"):
                try:
                    os.remove(self.path + suffix)
                except FileNotFoundError:
                    pass
            self._open()

    def add_note(self, msg: dict) -> bool:
        """Store one message verbatim. Returns False if the id was already stored."""
        mid = str(msg.get("id") or "")
        if not mid:
            raise ValueError("message without id")
        text = render_text(msg)
        with self._lock:
            db = self._db
            db.execute("BEGIN")
            try:
                cur = db.execute(
                    "INSERT OR IGNORE INTO notes(id, ts, kind, source, raw, text) VALUES (?,?,?,?,?,?)",
                    (mid, str(msg.get("ts") or ""), str(msg.get("type") or ""),
                     str(msg.get("source") or ""), json.dumps(msg, ensure_ascii=False), text))
                new = cur.rowcount == 1
                if new:
                    db.execute("INSERT INTO notes_fts(id, text) VALUES (?,?)", (mid, text))
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
            return new

    def search(self, terms: list[str], limit: int = 20) -> list[dict]:
        """BM25 over raw notes. `terms` are OR-ed; each is quoted so FTS syntax in text is inert."""
        terms = [t.replace('"', "") for t in terms if t]
        if not terms:
            return []
        q = " OR ".join(f'"{t}"' for t in terms)
        with self._lock:
            rows = self._db.execute(
                "SELECT n.id, n.ts, n.kind, n.source, n.text, bm25(notes_fts) AS score "
                "FROM notes_fts JOIN notes n ON n.id = notes_fts.id "
                "WHERE notes_fts MATCH ? ORDER BY score LIMIT ?", (q, limit)).fetchall()
        return [dict(zip(("id", "ts", "kind", "source", "text", "score"), r)) for r in rows]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]

    def now(self) -> str:
        """'Now' = the timestamp of the latest message received (messages arrive in time order)."""
        with self._lock:
            row = self._db.execute("SELECT ts FROM notes ORDER BY seq DESC LIMIT 1").fetchone()
            return row[0] if row else ""
