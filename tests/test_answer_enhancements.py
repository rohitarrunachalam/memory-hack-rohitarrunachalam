"""Answer-side enhancements: open loops, linked facts, query expansion, evidence-bound prompt."""
import contextlib
import hashlib
import io
import json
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

from mem import answer as ans
from mem import vectors
from mem.cards import CardStore, open_line, open_loops
from mem.db import Store
from mem.forget import ForgetGuard
from mem.retrieval import Retriever
from tests.test_answer_cards import Scripted, ver
from tests.test_retrieval import BagOfWords

NOW = "2026-11-10T09:00:00+05:30"


class Base(unittest.TestCase):
    def setUp(self):
        self.store = Store(os.path.join(tempfile.mkdtemp(), "e.db"))
        self.cards = CardStore(self.store)
        self.guard = ForgetGuard(self.store)
        for i, text in enumerate(["we talked about nothing special", "morning"], 1):
            self.store.add_note({"id": f"m{i}", "ts": f"2026-11-0{i}T10:00:00+05:30", "type": "chat",
                                 "turns": [{"role": "user", "content": text}]})

    def card(self, type_, key, value, source="m1", subject="user", **kw):
        return self.cards.create({"type": type_, "key": key, "subject": subject, "family": kw.pop("family", key),
                                  "parent": kw.pop("parent", "")}, ver(value, source, **kw))

    def ask(self, q, llm, retriever=None):
        with contextlib.redirect_stderr(io.StringIO()):
            return ans.answer_question(q, self.store, llm, self.guard, None, self.cards, None, retriever)


class OpenLoops(Base):
    def test_every_open_commitment_is_listed_even_when_the_question_shares_no_words(self):
        self.card("todo", "renew passport", "before the trip", end="2026-11-20", imp=3)
        self.card("todo", "call the landlord", "about the lease")                       # undated, owed to someone
        self.card("todo", "finish my own draft", "owed to myself", imp=1)               # owed to yourself
        self.card("plan", "team offsite", "all day", start="2026-12-01T09:00:00+05:30")
        done = self.card("todo", "old chore", "x")
        self.cards.add_version(done, ver("x", "m2", status="done"))
        cancelled = self.card("plan", "cancelled thing", "x", start="2026-11-12T10:00:00+05:30")
        self.cards.add_version(cancelled, ver("x", "m2", status="cancelled"))
        llm = Scripted("ok", ["m1"])
        self.ask("What do I still have on my plate?", llm)                              # no word in common with the cards
        p = llm.prompts[0]
        self.assertIn("OPEN LOOPS", p)
        for key in ("renew passport", "call the landlord", "finish my own draft", "team offsite"):
            self.assertIn(key, p)
        self.assertNotIn("old chore", p)                                                # done: closed by evidence
        self.assertNotIn("cancelled thing", p)

    def test_the_compact_line_shows_due_date_importance_and_repeated_mentions(self):
        cid = self.card("todo", "renew passport", "before the trip", end="2026-11-20", imp=3, source="m1")
        self.cards.add_version(cid, ver("before the trip", "m2", end="2026-11-20", imp=3))
        line = open_line(self.cards.get(cid), NOW)
        self.assertIn("due 2026-11-20 (in 10 days)", line)
        self.assertIn("imp 3", line)
        self.assertIn("mentioned in 2 messages", line)

    def test_dated_loops_come_first_overdue_before_future_then_undated_by_importance(self):
        self.card("todo", "undated low", "x", imp=1)
        self.card("todo", "undated high", "x", imp=3)
        self.card("todo", "future", "x", end="2026-11-30")
        self.card("todo", "overdue", "x", end="2026-11-01")
        keys = [c["key"] for c in open_loops(self.cards.all(), NOW)]
        self.assertEqual(keys, ["overdue", "future", "undated high", "undated low"])

    def test_loops_already_shown_as_upcoming_are_not_repeated(self):
        a = self.card("todo", "shown", "x", end="2026-11-11")
        keys = [c["key"] for c in open_loops(self.cards.all(), NOW, exclude={a})]
        self.assertEqual(keys, [])


class EvidenceBoundPrompt(unittest.TestCase):
    def test_the_prompt_demands_support_and_separates_no_record_from_recorded_as_off(self):
        s = ans.SYSTEM
        self.assertIn("must come from a line below", s)
        self.assertIn("Never extend a status stated for one item to other items", s)
        self.assertIn("Separate past from future using Now", s)
        self.assertIn("cancelled, declined, postponed or is not happening", s)
        self.assertIn("ONLY when there is no record", s)
        self.assertIn("including things the user owes themselves", s)


class LinkedFacts(Base):
    def test_cards_linked_to_a_hit_come_along(self):
        trip = self.card("plan", "jaipur trip", "family function", family="trip")
        self.card("plan", "flight", "evening departure", family="trip", parent=trip)           # child + same family
        self.card("todo", "buy gift", "a frame", family="trip")                                  # same family
        self.card("fact", "locker", "214", family="gym")                                         # unrelated
        r = Retriever(self.store, self.cards, vectors.VectorIndex(self.store))
        keys = [c["key"] for c in r.cards_for("jaipur trip", ["jaipur"], 5)]
        self.assertEqual(keys[0], "jaipur trip")
        self.assertIn("flight", keys)
        self.assertIn("buy gift", keys)
        self.assertNotIn("locker", keys)


@unittest.skipUnless(HAVE_NUMPY, "numpy not installed on this Python (run in the Docker image)")
class QueryExpansion(Base):
    def test_a_question_with_no_shared_vocabulary_still_reaches_lexical_neighbours(self):
        vectors.set_embedder(BagOfWords())
        self.addCleanup(vectors.set_embedder, None)
        notes = {"n1": "the anniversary dinner reservation was moved because the restaurant flooded",
                 "n2": "restaurant owner promised a refund after the flooded kitchen",     # shares only 'restaurant'/'flooded'
                 "n3": "my lucky number is seventeen"}
        for i, (nid, t) in enumerate(notes.items()):
            self.store.add_note({"id": nid, "ts": f"2026-11-0{i + 3}T10:00:00+05:30", "type": "chat",
                                 "turns": [{"role": "user", "content": t}]})
        r = Retriever(self.store, self.cards, vectors.VectorIndex(self.store))
        for nid, t in notes.items():
            r.index_note(nid, t)
        got = [n["id"] for n in r.notes("anniversary dinner reservation", ["anniversary", "dinner", "reservation"], 10)]
        self.assertEqual(got[0], "n1")                                                           # the vector match
        self.assertIn("n2", got)                                                                 # reached through its words
        self.assertNotIn("n3", got)


if __name__ == "__main__":
    unittest.main()


class DontKnowGuard(Base):
    class Twice:
        def __init__(self, first, second):
            self.replies, self.calls = [first, second], 0

        def chat(self, messages, budget, **kw):
            budget.charge(100)
            r = self.replies[min(self.calls, 1)]
            self.calls += 1
            return json.dumps(r)

    def test_a_dont_know_with_retrieved_evidence_gets_one_second_look(self):
        self.card("fact", "partner job", "teaches maths", "m1")
        llm = self.Twice({"answer": "I don't know.", "used": []}, {"answer": "Teaches maths.", "used": ["m1"]})
        out = self.ask("what does my partner do", llm)
        self.assertEqual(llm.calls, 2)
        self.assertIn("maths", out["answer"])

    def test_a_confirmed_dont_know_stays_an_abstention(self):
        self.card("fact", "partner job", "teaches maths", "m1")
        llm = self.Twice({"answer": "I don't know.", "used": []}, {"answer": "I don't know.", "used": []})
        out = self.ask("what does my partner do", llm)
        self.assertEqual(llm.calls, 2)
        self.assertEqual(out["answer"], ans.ABSTAIN)
