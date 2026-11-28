"""Retrieval = BM25 (FTS5) UNION vectors (MiniLM via fastembed), not rank fusion.

Results of the two lists are interleaved (best of each first) and de-duplicated. A vector hit must reach
MIN_SCORE (cosine); with no embedding model available only BM25 is used. Deleted notes and cards are
removed from the vector index by the forget path (shared VectorIndex instance), and every hit is
re-checked against the store, so a stale vector can never surface a deleted item. Nothing logs text.
"""
from __future__ import annotations

from collections import Counter
from itertools import zip_longest

from .text import STOP, words

MIN_SCORE = 0.30          # cosine below this is not a match (MiniLM: unrelated sentences score about 0-0.2)
VEC_LIMIT = 8


def _text_of_card(c: dict) -> str:
    vs = c["versions"]
    return " ".join([c["subject"], c["key"]] + [f'{v["value"]} {v["quote"]}' for v in vs][-3:])


class Retriever:
    def __init__(self, store, cards, vindex):
        self.store, self.cards, self.vi = store, cards, vindex
        self._synced: dict[str, int] = {}
        self._conn = id(store._db)

    # ---- notes -------------------------------------------------------------------------------
    def index_note(self, note_id: str, text: str) -> None:
        self.vi.add("note", note_id, text)

    def notes(self, question: str, terms: list[str], limit: int) -> list[dict]:
        bm = self.store.search(terms, limit)
        vec = [i for i, s in self.vi.search("note", question, VEC_LIMIT) if s >= MIN_SCORE]
        out, seen = [], set()
        for a, b in zip_longest(bm, vec):
            for item in (a, self._note(b) if b else None):
                if item and item["id"] not in seen:
                    seen.add(item["id"])
                    out.append(item)
        # query expansion without keywords: words that the best vector matches use (pseudo-relevance feedback)
        prf = self._expansion_terms(vec[:2], terms)
        for item in (self.store.search(prf, 5) if prf else []):
            if item["id"] not in seen:
                seen.add(item["id"])
                out.append(item)
        return out[:limit]

    def _expansion_terms(self, ids: list[str], terms: list[str], n: int = 5) -> list[str]:
        """Distinctive words of the top vector matches (frequent there, rare elsewhere): they pull in lexical
        neighbours of a question that shares no vocabulary with the stored evidence."""
        count: Counter = Counter()
        for nid in ids:
            note = self.store.get_note(nid)
            for w, _, _ in words((note or {}).get("text", "").lower()):
                if len(w) >= 5 and w not in STOP and w not in terms and not w.isdigit():
                    count[w] += 1
        if not count:
            return []
        corpus = [x["text"].lower() for x in self.store.all_notes()]
        df = {w: sum(1 for t in corpus if w in t) for w in count}
        ranked = sorted(count, key=lambda w: (-(count[w] / (1 + df[w])), w))
        return [w for w in ranked if df[w] <= max(8, len(corpus) // 10)][:n]

    def _note(self, nid: str) -> dict | None:
        n = self.store.get_note(nid)
        return None if n is None else {k: n[k] for k in ("id", "ts", "kind", "source", "text")} | {"score": 0.0}

    # ---- cards -------------------------------------------------------------------------------
    def sync_cards(self) -> None:
        """Embed cards that are new or changed since the last question (cheap: only the difference)."""
        if id(self.store._db) != self._conn:                       # /reset replaced the database
            self._synced.clear()
            self._conn = id(self.store._db)
        for c in self.cards.all():
            n = len(c["versions"])
            if self._synced.get(c["cid"]) != n:
                self.vi.add("card", c["cid"], _text_of_card(c))
                self._synced[c["cid"]] = n

    def cards_for(self, question: str, terms: list[str], limit: int) -> list[dict]:
        self.sync_cards()
        bm = self.cards.search(terms, limit)
        vec = [self.cards.get(i) for i, s in self.vi.search("card", question, VEC_LIMIT) if s >= MIN_SCORE]
        out, seen = [], set()
        for a, b in zip_longest(bm, vec):
            for item in (a, b):
                if item and item["cid"] not in seen:
                    seen.add(item["cid"])
                    out.append(item)
        out = out[:limit]
        return out + self._linked(out, seen)                      # facts linked to what was retrieved come along

    def _linked(self, found: list[dict], seen: set[str], limit: int = 6) -> list[dict]:
        """Cards tied to the best hits: their parent, their children, and cards of the same family (the flight of a
        trip, the to-dos of a dinner) so an answer about one event sees what depends on it."""
        extra: list[dict] = []
        allc = self.cards.all()
        for c in found[:6]:
            for o in allc:
                if o["cid"] in seen or o["cid"] == c["cid"]:
                    continue
                if (c["parent"] and o["cid"] == c["parent"]) or o["parent"] == c["cid"] or \
                        (o["family"] and o["family"] == c["family"]):
                    seen.add(o["cid"])
                    extra.append(o)
        return extra[:limit]

    # ---- forget ------------------------------------------------------------------------------
    def delete(self, note_ids: list[str], card_ids: list[str]) -> None:
        self.vi.delete("note", note_ids)
        self.vi.delete("card", card_ids)
        for c in card_ids:
            self._synced.pop(c, None)
