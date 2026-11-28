import hashlib
import os
import tempfile
import unittest

from mem import vectors
from mem.db import Store

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder (384 dims)."""
    def embed(self, texts):
        for t in texts:
            v = [0.0] * vectors.DIM
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % vectors.DIM] += 1.0
            yield v


@unittest.skipIf(np is None, "numpy missing")
class FakeIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(os.path.join(self.tmp.name, "m.db"))
        vectors.set_embedder(FakeEmbedder())
        self.ix = vectors.VectorIndex(self.store)

    def tearDown(self):
        vectors.set_embedder(None)
        vectors._failed = False
        self.tmp.cleanup()

    def test_add_search(self):
        self.ix.add("note", "a", "dentist appointment on friday")
        self.ix.add("note", "b", "buy milk and eggs")
        self.ix.add("card", "c", "dentist appointment on friday")
        self.assertEqual(self.ix.count("note"), 2)
        res = self.ix.search("note", "dentist friday", 5)
        self.assertEqual(res[0][0], "a")
        self.assertGreater(res[0][1], res[1][1])
        self.assertNotIn("c", [i for i, _ in res])

    def test_delete_removes_rows(self):
        self.ix.add("note", "a", "alpha beta")
        self.ix.add("note", "b", "gamma delta")
        self.ix.search("note", "alpha", 3)          # warm cache
        self.ix.delete("note", ["a"])
        self.assertEqual(self.ix.count("note"), 1)
        self.assertEqual([i for i, _ in self.ix.search("note", "alpha beta", 5)], ["b"])
        rows = self.store._db.execute("SELECT id FROM vectors").fetchall()
        self.assertEqual(rows, [("b",)])

    def test_replace_and_reset(self):
        self.ix.add("note", "a", "one")
        self.ix.add("note", "a", "two")
        self.assertEqual(self.ix.count("note"), 1)
        self.store.reset()
        self.assertEqual(self.ix.count("note"), 0)
        self.assertEqual(self.ix.search("note", "one"), [])

    def test_embed_normalised(self):
        m = vectors.embed(["hello world", "x"])
        self.assertEqual(m.shape, (2, vectors.DIM))
        self.assertAlmostEqual(float(np.linalg.norm(m[0])), 1.0, places=4)


class UnavailableTests(unittest.TestCase):
    def test_noop(self):
        class Boom:
            def embed(self, texts):
                raise RuntimeError("no model")
        vectors.set_embedder(Boom())
        try:
            with tempfile.TemporaryDirectory() as d:
                store = Store(os.path.join(d, "m.db"))
                ix = vectors.VectorIndex(store)
                ix.add("note", "a", "text")
                ix.delete("note", ["a"])
                self.assertEqual(ix.search("note", "text"), [])
                self.assertEqual(ix.count("note"), 0)
        finally:
            vectors.set_embedder(None)
            vectors._failed = False


class RealEmbeddingTests(unittest.TestCase):
    def setUp(self):
        vectors.set_embedder(None)
        if not vectors.available():
            self.skipTest("fastembed/model unavailable")

    def test_similarity(self):
        m = vectors.embed(["I have a dentist appointment tomorrow",
                           "Tomorrow I need to see the dentist",
                           "The stock market rallied in Tokyo"])
        self.assertGreater(float(m[0] @ m[1]), float(m[0] @ m[2]) + 0.1)


if __name__ == "__main__":
    unittest.main()
