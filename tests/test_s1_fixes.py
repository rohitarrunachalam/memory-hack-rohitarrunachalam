"""Regression tests for the general causes found by running a synthetic persona through the system."""
import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import agent
from mem.answer import clip_note, people_lines
from mem.cards import card_line
from tests.test_agent import FakeWorld, ScriptedLLM, call, multi
from tests.test_cards import CardBase, add, chat, event
from tests.test_gate_cards import CardGate, FLIGHT_DAY, NOW, ver


class Clipping(unittest.TestCase):
    def test_a_long_note_keeps_its_tail_and_the_sentences_that_match_the_question(self):
        text = ("Intro line about the week. " + "Filler sentence about nothing in particular. " * 120 +
                "The chairs arrive on Thursday afternoon. " + "More filler about other things entirely. " * 120 +
                "P.S. Someone must be at the office to sign for the delivery.")
        out = clip_note(text, 350, ["chairs", "delivery"])
        self.assertIn("Intro line", out)                                  # head
        self.assertIn("P.S. Someone must be at the office to sign", out)  # tail: the late line survives
        self.assertIn("The chairs arrive on Thursday afternoon", out)     # a matching sentence from the middle
        from mem.tokens import approx_tokens
        self.assertLessEqual(approx_tokens(out), 350 + 20)
        self.assertEqual(clip_note("short note", 350, []), "short note")

    def test_one_huge_unpunctuated_block_keeps_both_ends(self):
        text = "START " + "word " * 3000 + "END"
        out = clip_note(text, 200, [])
        self.assertTrue(out.startswith("START") and out.endswith("END"))


class People(CardBase):
    def test_first_names_shared_by_several_people_are_called_out(self):
        self.feed(event("m1", "add_message", {"from": "@tiago.n", "text": "hi from the front-end team"}))
        self.feed(chat("m2", "Tiago Ribeiro is my partner"), add("fact", "partner", "partner", "Tiago Ribeiro is my partner",
                                                                 subject="Tiago Ribeiro"))
        lines = people_lines(self.m.store, self.m.cards, ["tiago"])
        self.assertEqual(len(lines), 1)
        self.assertIn("tiago ribeiro", lines[0])
        self.assertIn("tiago.n", lines[0])
        self.assertEqual(people_lines(self.m.store, self.m.cards, ["nobody"]), [])


class OneObjectManyFacts(CardBase):
    def test_an_email_thread_does_not_merge_unrelated_facts_into_one_card(self):
        mail = {"id": "e1", "thread_id": "T1", "from": "ops@x.co", "text": "closure friday. label the jackets."}
        self.feed(event("m1", "add_email", mail), add("fact", "closure", "closed Fri", "closure friday"))
        self.feed(event("m2", "add_email", dict(mail, id="e2")), add("todo", "jackets", "label the jackets", "label the jackets"))
        self.assertEqual(sorted(c["key"] for c in self.cards), ["closure", "jackets"])           # two cards, not two versions
        self.assertEqual([len(c["versions"]) for c in self.cards], [1, 1])

    def test_an_event_id_still_means_one_card(self):
        self.feed(event("m1", "add_event", {"id": "e9", "title": "Standup"}), add("plan", "standup", "10:00", "title: Standup"))
        self.feed(event("m2", "update_event", {"id": "e9", "title": "Standup 2"}), add("plan", "sync", "11:00", "title: Standup 2"))
        self.assertEqual(len(self.cards), 1)


class ForgetScope(CardBase):
    def test_a_name_mentioned_in_many_notes_is_not_fingerprinted_or_swept(self):
        for i in range(5):
            self.m.add_message(chat(f"n{i}", f"Sofia sent the design review notes number {i}"))
        self.m.add_message(chat("s0", "Sofia is leaving the company in March, keep it secret"))
        self.r.other = lambda system, user: json.dumps({"delete": ["s0"], "terms": ["Sofia", "leaving the company"]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("f1", "please forget what I said about her leaving"))
        ids = {n["id"] for n in self.m.store.all_notes()}
        self.assertNotIn("s0", ids)
        self.assertTrue({"n0", "n1", "n2", "n3", "n4"} <= ids)                # the colleague's other notes survive
        self.assertFalse(self.m.guard.leaks("send Sofia a thank-you"))        # her name is not blocked
        self.assertTrue(self.m.guard.leaks("she is leaving the company"))      # the secret's phrase is

    def test_withdrawing_a_rule_is_not_an_erase(self):
        self.feed(chat("m1", "never message Nikhil after 9 pm"),
                  add("rule", "nikhil late", "no msgs after 9", "never message Nikhil after 9 pm", subject="nikhil"))
        cid = self.cards[0]["cid"]
        self.r.other = lambda system, user: json.dumps({"delete": [], "terms": []})             # the confirm call: not an erase
        self.r.queue.append({"forget": False, "ops": [{"op": "cancel", "id": cid, "quote": "forget the nikhil rule"}]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m2", "forget the nikhil rule, message him any time"))
        self.assertEqual(self.cur(self.cards[0])["status"], "cancelled")                        # the rule is off ...
        self.assertIn("m1", {n["id"] for n in self.m.store.all_notes()})                        # ... nothing was erased
        self.assertEqual(self.m.store.fingerprints(), {})

    def test_retelling_unlocks_the_plain_topic_words_of_the_same_forget(self):
        self.feed(chat("m1", "We plan a surprise party for Alfama on the 31st"))
        self.r.other = lambda system, user: json.dumps({"delete": ["m1"], "terms": ["surprise party", "Alfama"]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m2", "forget the party plans please"))
        self.assertTrue(self.m.guard.leaks("a surprise party"))
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m3", "Update: the party is in Alfama after all"))                # the user retells a rare piece
        self.assertFalse(self.m.guard.leaks("a surprise party in Alfama"))                         # topic words come back too


class GuardsAndReplies(CardGate):
    def message(self, g, text, to="@ines"):
        return g.check("slack_send_message", {"to": to, "text": text})

    def make_cancelled_dinner(self):
        dinner = self.cards.create({"type": "plan", "key": "dinner with ines", "subject": "ines", "family": "d"},
                                   ver("dinner at 20:30", start="2026-11-11T20:30:00+05:30"))
        self.cards.add_version(dinner, ver("dinner at 20:30", "m2", status="cancelled", start="2026-11-11T20:30:00+05:30"))
        return dinner

    def test_a_reminder_about_a_cancelled_plan_is_blocked_by_code(self):
        self.make_cancelled_dinner()
        g = self.gate()
        g.request = "Send Ines a quick reminder about our dinner tomorrow at 20:30"
        ok, why = g.precheck("slack_send_message", {"to": "@ines", "text": "Reminder: dinner tomorrow 20:30"})
        self.assertFalse(ok)
        self.assertIn("was cancelled", why)
        ok, _ = g.precheck("slack_send_message", {"to": "@ines", "text": "Sorry, dinner tomorrow is cancelled"})
        self.assertTrue(ok)                                                        # saying it is off is fine
        ok, _ = g.precheck("slack_send_message", {"to": "@priya", "text": "lunch on friday?"})
        self.assertTrue(ok)                                                        # unrelated message

    def test_no_block_when_the_plan_was_made_again(self):
        self.make_cancelled_dinner()
        self.cards.create({"type": "plan", "key": "dinner with ines", "subject": "ines", "family": "d"},
                          ver("dinner Thursday 20:30", "m9", start="2026-11-12T20:30:00+05:30"))
        g = self.gate()
        g.request = "Send Ines a reminder about our dinner"
        self.assertTrue(g.precheck("slack_send_message", {"to": "@ines", "text": "Reminder: dinner Thursday 20:30"})[0])

    def test_moving_an_event_is_not_blocked_by_its_own_plan_card(self):
        self.cards.create({"type": "plan", "key": "dinner with ines", "subject": "ines", "family": "d"},
                          ver("dinner", start=f"{FLIGHT_DAY}T20:30:00+05:30", end=f"{FLIGHT_DAY}T22:00:00+05:30"))

        class W(FakeWorld):
            def call(self, name, args):
                self.calls.append((name, args))
                if name == "calendar_list_events":
                    return True, []                                               # the event is on ANOTHER day
                if name == "calendar_get_event":
                    return True, {"id": "e5", "title": "Dinner with Ines"}
                return True, {}
        ok, _ = self.gate(W()).check("calendar_update_event", {"event_id": "e5", "start": f"{FLIGHT_DAY}T20:00:00+05:30",
                                                                "end": f"{FLIGHT_DAY}T21:30:00+05:30"})
        self.assertTrue(ok)

    def test_the_reply_never_says_nothing_changed_after_a_write_succeeded(self):
        self.store.add_note({"id": "m1", "ts": NOW, "type": "chat", "turns": [{"role": "user", "content": "hi"}]})
        from mem import forget as F
        tomb = self.store.add_tombstone(NOW, "forgotten")
        self.store.add_fingerprints([(F._fph(self.store.salt(), "w:ricardo"), tomb, "rare", 0)])
        llm = ScriptedLLM([multi(("reminders_create", {"text": "x", "due": NOW})),
                           {"role": "assistant", "content": "Done, I wrote to Ricardo."}],
                          plan={"act": True, "apps": ["reminders"], "note": "x"})
        world = FakeWorld()
        w, orig = world, agent.World
        agent.World = lambda url: w
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                out = agent.run_job("note it", {"tools_url": "x"}, self.store, llm, self.guard, cards=self.cards)
        finally:
            agent.World = orig
        self.assertIn("1 change", out["reply"])
        self.assertNotIn("didn't change anything", out["reply"])


class CardLines(unittest.TestCase):
    def test_importance_is_shown(self):
        card = {"cid": "c1", "type": "todo", "key": "k", "subject": "user",
                "versions": [dict(ver("do it", imp=3, status="active"), v=1, effective_from="", start="", end="", rec="", meta="")]}
        self.assertIn("| imp 3", card_line(card, NOW))


if __name__ == "__main__":
    unittest.main()
