import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import answer as ans
from mem.cards import CardStore, upcoming
from mem.db import Store
from mem.forget import ForgetGuard

NOW = "2026-11-10T09:00:00+05:30"


class Scripted:
    def __init__(self, answer="ok", used=None):
        self.answer, self.used, self.prompts = answer, used, []

    def chat(self, messages, budget, **kw):
        budget.charge(max(1, len(json.dumps(messages)) // 4))
        self.prompts.append(messages[1]["content"])
        used = self.used if self.used is not None else []
        return json.dumps({"answer": self.answer, "used": used})


def ver(value, source, **kw):
    d = {"value": value, "quote": kw.pop("quote", value), "source": source, "said_at": NOW, "said_by": "user",
         "attribution": "user", "status": "active", "cat": "other", "imp": 2}
    d.update(kw)
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self.store = Store(os.path.join(tempfile.mkdtemp(), "a.db"))
        self.cards = CardStore(self.store)
        self.guard = ForgetGuard(self.store)
        for i, (ts, text) in enumerate([("2026-11-03T10:00:00+05:30", "Booked my flight to Jaipur, Friday 13th at 6:15 pm"),
                                        ("2026-11-10T08:00:00+05:30", "morning")], 1):
            self.store.add_note({"id": f"m{i}", "ts": ts, "type": "chat", "turns": [{"role": "user", "content": text}]})

    def card(self, type_, key, value, source="m1", subject="user", **kw):
        return self.cards.create({"type": type_, "key": key, "subject": subject, "family": key},
                                 ver(value, source, **kw))

    def ask(self, q, llm):
        with contextlib.redirect_stderr(io.StringIO()):
            return ans.answer_question(q, self.store, llm, self.guard, None, self.cards)


class Upcoming(Base):
    def test_which_cards_are_upcoming(self):
        self.card("plan", "flight", "6E 2134", start="2026-11-13T18:15:00+05:30", imp=3)         # in 3 days
        self.card("plan", "old trip", "x", start="2026-10-01T10:00:00+05:30")                   # long past
        self.card("plan", "far", "x", start="2027-03-01T10:00:00+05:30")                        # beyond 14 days
        self.card("todo", "buy gift", "silver frame")                                           # undated to-do
        self.card("fact", "allergy", "peanuts", subject="kavya", imp=3)                          # important fact
        self.card("fact", "locker", "214")                                                       # ordinary fact
        cid = self.card("plan", "cancelled", "x", start="2026-11-12T10:00:00+05:30")
        self.cards.add_version(cid, ver("x", "m2", status="cancelled"))
        keys = [c["key"] for c in upcoming(self.cards.all(), NOW)]
        self.assertEqual(keys, ["flight", "buy gift", "allergy"])                               # soonest first, then undated, then important


class Context(Base):
    def test_order_is_upcoming_then_cards_then_raw_notes(self):
        self.card("plan", "flight", "6E 2134 to Jaipur", start="2026-11-13T18:15:00+05:30", quote="flight to Jaipur")
        self.card("fact", "jaipur hotel", "booked at Taj", source="m2", quote="hotel in Jaipur")
        llm = Scripted("Flight is Friday.", ["m1"])
        out = self.ask("When is my flight to Jaipur?", llm)
        p = llm.prompts[0]
        self.assertLess(p.index("UPCOMING"), p.index("CARDS"))
        self.assertLess(p.index("CARDS"), p.index("NOTES:"))
        self.assertIn("[c1] plan | user: flight = 6E 2134 to Jaipur | when 2026-11-13T18:15:00+05:30 (in 3 days) | active", p)
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m1"])

    def test_status_history_and_pending_changes_are_shown(self):
        cid = self.card("plan", "dentist", "Thu 5 pm")
        self.cards.add_version(cid, ver("Fri 6 pm", "m2"))
        cid2 = self.card("plan", "dinner", "saturday")
        self.cards.add_version(cid2, ver("saturday", "m2", status="cancelled", said_by="@rohan", attribution="other"))
        cid3 = self.card("fact", "gym", "6:30 am")
        self.cards.add_version(cid3, ver("7 pm", "m2", effective_from="2026-11-16"))
        llm = Scripted("x", ["m2"])
        self.ask("dentist dinner gym", llm)
        p = llm.prompts[0]
        self.assertIn("dentist = Fri 6 pm", p)
        self.assertIn("was: Thu 5 pm", p)
        self.assertIn("| cancelled | said by @rohan (other)", p)
        self.assertIn("gym = 6:30 am", p)                                    # the old value is current until then
        self.assertIn("pending change from 2026-11-16: 7 pm", p)

    def test_a_source_id_shown_on_a_card_can_be_cited(self):
        self.card("fact", "locker", "214", source="m2", quote="locker is 214")
        out = self.ask("what is my locker?", Scripted("214", ["m2"]))
        self.assertEqual(out["answer"], "214")
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m2"])
        self.assertTrue(out["evidence"][0]["text"])
        out = self.ask("what is my locker?", Scripted("214", ["m999"]))      # an id nobody showed the model
        self.assertEqual(out["answer"], ans.ABSTAIN)

    def test_a_shown_card_id_stands_for_its_sources(self):
        self.card("fact", "locker", "214", source="m2", quote="locker is 214")
        out = self.ask("what is my locker?", Scripted("214", ["c1"]))
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m2"])
        out = self.ask("what is my locker?", Scripted("214", ["c77"]))     # a card nobody showed
        self.assertEqual(out["answer"], ans.ABSTAIN)

    def test_upcoming_items_never_force_an_answer(self):
        self.card("plan", "flight", "6E", start="2026-11-13T18:15:00+05:30")
        out = self.ask("What's my sister's name?", Scripted("I don't know", []))   # cites nothing -> abstain, no evidence
        self.assertEqual((out["answer"], out["evidence"]), (ans.ABSTAIN, []))

    def test_forget_hooks_apply_to_card_lines(self):
        self.card("fact", "locker", "locker code 214", quote="locker 214")

        class G(ForgetGuard):
            def redact(self, text, ts=None):
                return text.replace("214", "[forgotten]")
        llm = Scripted("x", ["m1"])
        with contextlib.redirect_stderr(io.StringIO()):
            out = ans.answer_question("locker?", self.store, llm, G(self.store), None, self.cards)
        self.assertNotIn("214", llm.prompts[0])
        self.assertNotIn("214", json.dumps(out))

    def test_many_cards_stay_inside_the_4000_token_budget(self):
        for i in range(120):
            self.card("fact", f"thing {i}", "lorem ipsum dolor sit amet " * 6, quote="locker " * 10)
        llm = Scripted("x", ["m1"])
        out = self.ask("locker thing lorem?", llm)
        self.assertNotEqual(out["answer"], ans.ABSTAIN)
        from mem.tokens import approx_tokens
        self.assertLessEqual(approx_tokens(llm.prompts[0]) + 400, 4000)


if __name__ == "__main__":
    unittest.main()
