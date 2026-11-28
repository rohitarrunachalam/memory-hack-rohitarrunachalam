"""Local sentence embeddings (fastembed + all-MiniLM-L6-v2, baked into /opt/models) and a small
vector index kept in the SQLite store. Offline at runtime; no public function ever raises, and
no text is ever logged. When fastembed/numpy/the model is missing everything is a no-op."""
from __future__ import annotations

import os
import sqlite3
import threading

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_DIR = os.environ.get("MODELS_DIR", "/opt/models")
MAX_CHARS = 1000
DIM = 384

_lock = threading.Lock()
_embedder = None          # object with .embed(list[str]) -> iterable of vectors, or None
_failed = False


def _load():
    global _embedder, _failed
    if _embedder is not None or _failed:
        return _embedder
    with _lock:
        if _embedder is not None or _failed:
            return _embedder
        try:
            import numpy  # noqa: F401
            from fastembed import TextEmbedding
            _embedder = TextEmbedding(MODEL_NAME, cache_dir=MODEL_DIR, threads=2,
                                      local_files_only=True)
        except Exception:
            _failed = True
            _embedder = None
        return _embedder


def available() -> bool:
    try:
        return _load() is not None
    except Exception:
        return False


def set_embedder(obj) -> None:
    """Inject an embedder (tests). obj.embed(list[str]) -> iterable of float vectors; None resets."""
    global _embedder, _failed
    with _lock:
        _embedder = obj
        _failed = False


def embed(texts: list[str]):
    """-> float32 array (n, dim), L2-normalised rows; empty (0, dim) array when unavailable."""
    try:
        import numpy as np
    except Exception:
        return None
    empty = np.zeros((0, DIM), dtype=np.float32)
    try:
        m = _load()
        if m is None or not texts:
            return empty
        clipped = [(str(t) or " ")[:MAX_CHARS] for t in texts]
        arr = np.asarray(list(m.embed(clipped)), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            return empty
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32)
    except Exception:
        return empty


class VectorIndex:
    """Vectors stored in table vectors(kind, id, vec) of the store's SQLite database."""

    def __init__(self, store):
        self.store = store
        self._cache: dict[str, tuple] = {}     # kind -> (ids list, matrix)
        self._conn_id = None

    # -- internals --
    def _db(self):
        """Connection, with table ensured and cache dropped whenever the connection changed
        (Store.reset() reopens the database)."""
        db = self.store._db
        if db is None:
            return None
        if self._conn_id != id(db):
            db.execute("CREATE TABLE IF NOT EXISTS vectors("
                       "kind TEXT, id TEXT, vec BLOB, PRIMARY KEY(kind, id))")
            self._conn_id = id(db)
            self._cache = {}
        return db

    def add(self, kind: str, id: str, text: str) -> None:
        try:
            if not available():
                return
            v = embed([text])
            if v is None or len(v) != 1:
                return
            with self.store._lock:
                db = self._db()
                if db is None:
                    return
                db.execute("INSERT OR REPLACE INTO vectors(kind, id, vec) VALUES (?,?,?)",
                           (kind, str(id), v[0].tobytes()))
                self._cache.pop(kind, None)
        except Exception:
            pass

    def delete(self, kind: str, ids) -> None:
        try:
            ids = [str(i) for i in ids]
            if not ids:
                return
            with self.store._lock:
                db = self._db()
                if db is None:
                    return
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    db.execute(f"DELETE FROM vectors WHERE kind=? AND id IN ({','.join('?' * len(chunk))})",
                               [kind, *chunk])
                self._cache.pop(kind, None)
        except Exception:
            pass

    def _matrix(self, kind: str):
        import numpy as np
        with self.store._lock:
            db = self._db()
            if db is None:
                return [], None
            hit = self._cache.get(kind)
            if hit is not None:
                return hit
            rows = db.execute("SELECT id, vec FROM vectors WHERE kind=?", (kind,)).fetchall()
            ids = [r[0] for r in rows]
            mat = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                   if rows else np.zeros((0, DIM), dtype=np.float32))
            self._cache[kind] = (ids, mat)
            return ids, mat

    def search(self, kind: str, query_text: str, limit: int = 10) -> list[tuple[str, float]]:
        try:
            if not available() or limit <= 0:
                return []
            ids, mat = self._matrix(kind)
            if not ids:
                return []
            q = embed([query_text])
            if q is None or len(q) != 1:
                return []
            import numpy as np
            scores = mat @ q[0]
            order = np.argsort(-scores)[:limit]
            return [(ids[int(i)], float(scores[int(i)])) for i in order]
        except Exception:
            return []

    def count(self, kind: str) -> int:
        try:
            with self.store._lock:
                db = self._db()
                if db is None:
                    return 0
                return int(db.execute("SELECT COUNT(*) FROM vectors WHERE kind=?", (kind,)).fetchone()[0])
        except Exception:
            return 0
