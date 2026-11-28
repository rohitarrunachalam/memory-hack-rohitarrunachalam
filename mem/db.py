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
FTS_TABLES = ("notes_fts", "cards_fts", "state_fts")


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
            CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v BLOB);
            CREATE TABLE IF NOT EXISTS cards(
                n INTEGER PRIMARY KEY AUTOINCREMENT, cid TEXT UNIQUE NOT NULL, type TEXT NOT NULL,
                key TEXT NOT NULL, subject TEXT NOT NULL, family TEXT NOT NULL DEFAULT '',
                parent TEXT NOT NULL DEFAULT '', obj_id TEXT NOT NULL DEFAULT '');
            CREATE TABLE IF NOT EXISTS card_versions(
                cid TEXT NOT NULL, v INTEGER NOT NULL, value TEXT NOT NULL, quote TEXT NOT NULL,
                source TEXT NOT NULL, said_at TEXT NOT NULL, said_by TEXT NOT NULL, attribution TEXT NOT NULL,
                effective_from TEXT NOT NULL DEFAULT '', start TEXT NOT NULL DEFAULT '', end TEXT NOT NULL DEFAULT '',
                rec TEXT NOT NULL DEFAULT '', status TEXT NOT NULL, cat TEXT NOT NULL, imp INTEGER NOT NULL,
                meta TEXT NOT NULL DEFAULT '', PRIMARY KEY(cid, v));
            CREATE TABLE IF NOT EXISTS state(
                obj TEXT PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL, data TEXT NOT NULL,
                log TEXT NOT NULL, src TEXT NOT NULL);
            CREATE VIRTUAL TABLE IF NOT EXISTS state_fts USING fts5(
                obj UNINDEXED, text, tokenize='porter unicode61');
            CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
                cid UNINDEXED, text, tokenize='porter unicode61');
            CREATE TABLE IF NOT EXISTS tombstones(
                id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, label TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS fingerprints(
                h TEXT PRIMARY KEY, tomb INTEGER NOT NULL, kind TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0,
                retold TEXT NOT NULL DEFAULT '');
        """)
        for fts in FTS_TABLES:          # FTS5 (SQLite >= 3.42): overwrite deleted index content
            try:
                db.execute(f"INSERT INTO {fts}({fts}, rank) VALUES('secure-delete', 1)")
            except sqlite3.Error:
                pass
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

    # ---- forget support: notes by id, deletion, redaction, tombstones, fingerprints ----
    def salt(self) -> bytes:
        """Per-run salt for fingerprint hashes; a fresh one exists after every reset()."""
        with self._lock:
            row = self._db.execute("SELECT v FROM meta WHERE k='salt'").fetchone()
            if row:
                return bytes(row[0])
            s = os.urandom(16)
            self._db.execute("INSERT INTO meta(k, v) VALUES('salt', ?)", (s,))
            return s

    def seq_of(self, note_id: str) -> int | None:
        with self._lock:
            row = self._db.execute("SELECT seq FROM notes WHERE id=?", (note_id,)).fetchone()
            return row[0] if row else None

    def recent(self, n: int, before_seq: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, ts, kind, source, text FROM notes WHERE seq < ? ORDER BY seq DESC LIMIT ?",
                (before_seq, n)).fetchall()
        return [dict(zip(("id", "ts", "kind", "source", "text"), r)) for r in rows]

    def all_notes(self, exclude: set[str] = frozenset()) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT id, ts, kind, source, text FROM notes ORDER BY seq").fetchall()
        return [dict(zip(("id", "ts", "kind", "source", "text"), r)) for r in rows if r[0] not in exclude]

    def get_note(self, note_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT id, ts, kind, source, raw, text FROM notes WHERE id=?",
                                   (note_id,)).fetchone()
        return dict(zip(("id", "ts", "kind", "source", "raw", "text"), row)) if row else None

    def delete_notes(self, ids: list[str]) -> None:
        """Delete notes and their FTS rows, then compact so no deleted bytes remain in the file."""
        if not ids:
            return
        with self._lock:
            db = self._db
            db.execute("BEGIN")
            try:
                for i in ids:
                    db.execute("DELETE FROM notes WHERE id=?", (i,))
                    db.execute("DELETE FROM notes_fts WHERE id=?", (i,))
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
            self._scrub()

    def replace_note(self, note_id: str, raw: str, text: str) -> None:
        """Overwrite a note's stored content (used to redact the forget request)."""
        with self._lock:
            db = self._db
            db.execute("BEGIN")
            try:
                db.execute("UPDATE notes SET raw=?, text=? WHERE id=?", (raw, text, note_id))
                db.execute("DELETE FROM notes_fts WHERE id=?", (note_id,))
                db.execute("INSERT INTO notes_fts(id, text) VALUES (?,?)", (note_id, text))
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
            self._scrub()

    def scrub(self) -> None:
        with self._lock:
            self._scrub()

    def _scrub(self) -> None:
        for fts in FTS_TABLES:                                   # merge away old index segments in EVERY index
            self._db.execute(f"INSERT INTO {fts}({fts}) VALUES('optimize')")
        self._db.execute("VACUUM")

    def add_tombstone(self, ts: str, label: str) -> int:
        with self._lock:
            return self._db.execute("INSERT INTO tombstones(ts, label) VALUES (?,?)", (ts, label)).lastrowid

    def tombstone_ts(self, tomb: int) -> str:
        with self._lock:
            row = self._db.execute("SELECT ts FROM tombstones WHERE id=?", (tomb,)).fetchone()
            return row[0] if row else ""

    def add_fingerprints(self, rows: list[tuple[str, int, str, int]]) -> None:
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO fingerprints(h, tomb, kind, hits, retold) VALUES (?,?,?,?,'')", rows)

    def fingerprints(self) -> dict[str, tuple[int, str, int, str]]:
        """h -> (tombstone id, kind rare|plain, kept-note hits, retold timestamp or '')."""
        with self._lock:
            rows = self._db.execute("SELECT h, tomb, kind, hits, retold FROM fingerprints").fetchall()
        return {h: (t, k, n, r) for h, t, k, n, r in rows}

    def mark_retold(self, h: str, ts: str) -> None:
        """The user told us this again in their own words at `ts`: notes from then on may use it."""
        with self._lock:
            self._db.execute("UPDATE fingerprints SET retold=? WHERE h=? AND retold=''", (ts or "-", h))

    def bump_fingerprint(self, h: str) -> int:
        with self._lock:
            self._db.execute("UPDATE fingerprints SET hits = hits + 1 WHERE h=?", (h,))
            row = self._db.execute("SELECT hits FROM fingerprints WHERE h=?", (h,)).fetchone()
            return row[0] if row else 0

    def mark_plain_retold(self, tomb: int, ts: str) -> None:
        """The user retold part of a forgotten fact: its plain topic words (not names or identifiers) are unlocked too."""
        with self._lock:
            self._db.execute("UPDATE fingerprints SET retold=? WHERE tomb=? AND kind='plain' AND retold=''", (ts or "-", tomb))

    def drop_fingerprint(self, h: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM fingerprints WHERE h=?", (h,))

    def table_count(self, table: str) -> int:
        """Row count of one of our own tables (whitelisted)."""
        if table not in ("notes", "cards", "state", "tombstones", "fingerprints"):
            raise ValueError("unknown table")
        with self._lock:
            return self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM notes").fetchone()[0]

    def now(self) -> str:
        """'Now' = the timestamp of the latest message received (messages arrive in time order)."""
        with self._lock:
            row = self._db.execute("SELECT ts FROM notes ORDER BY seq DESC LIMIT 1").fetchone()
            return row[0] if row else ""
