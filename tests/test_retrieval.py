import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except Exception:
    HAVE_NUMPY = False

from mem import vectors
from mem.cards import CardStore
from mem.db import Store
from mem.forget import ForgetGuard
from mem.retrieval import Retriever


class BagOfWords:
    """Deterministic fake embedder: hashed bag of lower-case words (cosine = word overlap)."""
    DIM = 64

    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in str(t).lower().split():
                v[int(hashlib.md5(w.strip(".,?!").encode()).hexdigest(), 16) % self.DIM] += 1.0
            out.append(v)
        return out


def ver(value, source="m1"):
    return {"value": value, "quote": value, "source": source, "said_at": "2026-11-01T10:00:00+05:30",
            "said_by": "user", "attribution": "user", "status": "active", "cat": "other", "imp": 2}


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed on this Python (run in the Docker image)")
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        vectors.set_embedder(BagOfWords())
        self.addCleanup(vectors.set_embedder, None)
        self.store = Store(os.path.join(tempfile.mkdtemp(), "r.db"))
        self.cards = CardStore(self.store)
        self.vi = vectors.VectorIndex(self.store)
        self.r = Retriever(self.store, self.cards, self.vi)
        for i, t in enumerate(["we booked the venue for the wedding anniversary dinner",
                               "my lucky number is seventeen",
                               "gym session moved to evening"], 1):
            self.store.add_note({"id": f"m{i}", "ts": f"2026-11-0{i}T10:00:00+05:30", "type": "chat",
                                 "turns": [{"role": "user", "content": t}]})
            self.r.index_note(f"m{i}", t)

    def ids(self, q, terms):
        return [n["id"] for n in self.r.notes(q, terms, 10)]

    def test_vector_finds_what_bm25_misses_and_the_union_has_both(self):
        # no shared stemmed word with the note, so BM25 finds nothing; the shared words give a vector match
        self.assertEqual(self.store.search(["marriage"], 5), [])
        self.assertEqual(self.ids("venue wedding anniversary dinner", ["zzz"])[:1], ["m1"])
        both = self.ids("gym evening wedding", ["gym"])
        self.assertIn("m3", both)                                            # BM25 hit
        self.assertIn("m1", both)                                            # vector-only hit

    def test_a_weak_vector_match_is_not_a_match(self):
        self.assertEqual(self.ids("completely unrelated words here", ["zzz"]), [])

    def test_deleted_notes_and_cards_never_surface(self):
        cid = self.cards.create({"type": "fact", "key": "anniversary", "subject": "user", "family": "a"},
                                ver("wedding anniversary dinner at the venue"))
        self.assertEqual([c["cid"] for c in self.r.cards_for("wedding anniversary dinner venue", [], 5)], [cid])
        guard = ForgetGuard(self.store, self.vi)
        doomed = self.cards.delete_by_sources(["m1"])
        self.vi.delete("note", ["m1"])
        self.vi.delete("card", doomed)
        self.store.delete_notes(["m1"])
        self.assertNotIn("m1", self.ids("venue wedding anniversary dinner", ["wedding"]))
        self.assertEqual(self.r.cards_for("wedding anniversary dinner venue", [], 5), [])
        self.assertEqual(self.vi.count("note"), 2)
        self.assertIsNotNone(guard)

    def test_forget_removes_vectors_through_the_guard(self):
        guard = ForgetGuard(self.store, self.vi)
        self.cards.create({"type": "fact", "key": "x", "subject": "user", "family": "x"}, ver("lucky number seventeen", "m2"))
        guard._apply({"id": "m9", "ts": "2026-11-05T10:00:00+05:30"}, "m9", ["m2"], {})
        self.assertEqual(self.vi.count("note"), 2)
        self.assertNotIn("m2", self.ids("lucky number seventeen", ["lucky"]))

    def test_card_vectors_follow_changes_and_survive_a_reset(self):
        cid = self.cards.create({"type": "plan", "key": "dentist", "subject": "user", "family": "d"}, ver("dentist thursday"))
        self.assertEqual([c["cid"] for c in self.r.cards_for("dentist thursday", [], 5)], [cid])
        self.cards.add_version(cid, ver("harbour cruise saturday", "m2"))
        self.assertEqual([c["cid"] for c in self.r.cards_for("harbour cruise saturday", [], 5)], [cid])   # re-embedded
        self.store.reset()
        self.assertEqual(self.r.cards_for("dentist thursday", [], 5), [])                                # fresh run: empty
        cid2 = self.cards.create({"type": "plan", "key": "dentist", "subject": "user", "family": "d"}, ver("dentist friday"))
        self.assertEqual([c["cid"] for c in self.r.cards_for("dentist friday", [], 5)], [cid2])


class NoVectors(unittest.TestCase):
    def test_without_an_embedder_retrieval_is_bm25_only_and_never_raises(self):
        vectors.set_embedder(None)
        store = Store(os.path.join(tempfile.mkdtemp(), "n.db"))
        r = Retriever(store, CardStore(store), vectors.VectorIndex(store))
        store.add_note({"id": "m1", "ts": "2026-11-01T10:00:00+05:30", "type": "chat",
                        "turns": [{"role": "user", "content": "gym at seven"}]})
        r.index_note("m1", "gym at seven")
        self.assertEqual([n["id"] for n in r.notes("gym?", ["gym"], 5)], ["m1"])
        self.assertEqual(r.cards_for("gym?", ["gym"], 5), [])


if __name__ == "__main__":
    unittest.main()
