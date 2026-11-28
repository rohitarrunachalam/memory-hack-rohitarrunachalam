import contextlib
import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem.db import Store
from mem.notes import render_text
import memory

CHAT = {"id": "m001", "ts": "2026-11-02T06:10:00+05:30", "type": "chat",
        "turns": [{"role": "user", "content": "locker is 214 zebrafish-secret"},
                  {"role": "assistant", "content": "noted"}]}
EVENT = {"id": "m002", "ts": "2026-11-02T09:17:00+05:30", "type": "event", "source": "inbound",
         "op": "add_message", "data": {"channel": "#c", "from": "@x", "text": "settlement ran clean"}}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = Store(os.path.join(self.dir, "t.db"))

    def test_store_search_and_now(self):
        self.assertTrue(self.store.add_note(CHAT))
        self.assertTrue(self.store.add_note(EVENT))
        self.assertFalse(self.store.add_note(CHAT))                 # same id twice: ignored
        self.assertEqual(self.store.count(), 2)
        self.assertEqual(self.store.now(), EVENT["ts"])
        rows = self.store._db.execute("SELECT id FROM notes_fts WHERE notes_fts MATCH 'locker'").fetchall()
        self.assertEqual(rows, [("m001",)])

    def test_raw_is_verbatim(self):
        self.store.add_note(CHAT)
        raw = self.store._db.execute("SELECT raw FROM notes WHERE id='m001'").fetchone()[0]
        import json
        self.assertEqual(json.loads(raw), CHAT)

    def test_reset_wipes_rows_and_bytes(self):
        self.store.add_note(CHAT)
        self.store.reset()
        self.assertEqual(self.store.count(), 0)
        for name in os.listdir(self.dir):
            with open(os.path.join(self.dir, name), "rb") as f:
                self.assertNotIn(b"zebrafish", f.read())

    def test_render_text(self):
        self.assertIn("user: locker is 214", render_text(CHAT))
        self.assertIn("text: settlement ran clean", render_text(EVENT))


class MemorySystemTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        os.environ["MEMORY_DB"] = os.path.join(self.dir, "m.db")
        self.m = memory.MemorySystem()

    def test_valid_shapes_with_no_memories(self):
        a = self.m.answer("anything?")
        self.assertEqual(set(a), {"answer", "evidence", "trace"})
        self.assertIsInstance(a["answer"], str)
        self.assertEqual(a["evidence"], [])
        r = self.m.act("do it", {"mcp_url": None, "tools_url": None})
        self.assertEqual(set(r), {"reply", "trace"})
        self.assertIsInstance(r["reply"], str)

    def test_add_message_never_raises_and_stores(self):
        self.m.add_message(CHAT)
        self.assertEqual(self.m.store.count(), 1)
        for bad in ({}, {"id": "x"}, {"id": "y", "ts": None, "type": "chat", "turns": "oops"}, None, 5):
            with contextlib.redirect_stderr(io.StringIO()):
                self.m.add_message(bad)                              # must not raise

    def test_logs_contain_ids_not_text(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            self.m.reset()
            self.m.add_message(CHAT)
            self.m.add_message({"id": "m9", "ts": "t", "type": "chat", "turns": "zebrafish-secret"})
            self.m.answer("zebrafish-secret?")
            self.m.act("zebrafish-secret", {})
        out = buf.getvalue()
        self.assertIn("id=m001", out)
        self.assertNotIn("zebrafish", out)
        self.assertNotIn("214", out)

    def test_reset_then_question_still_valid(self):
        self.m.add_message(CHAT)
        self.m.reset()
        self.assertEqual(self.m.store.count(), 0)
        self.assertEqual(self.m.answer("q")["evidence"], [])


if __name__ == "__main__":
    unittest.main()
