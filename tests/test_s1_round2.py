"""Second round of general fixes found by the dev persona (retold names, same-event match, claims without writes...)."""
import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import agent
from mem.cards import card_line, upcoming
from tests.test_agent import AgentBase, FakeWorld, ScriptedLLM, call, multi
from tests.test_cards import CardBase, add, chat
from tests.test_gate_cards import CardGate, FLIGHT_DAY, NOW, ver


class RetoldVisibility(CardBase):
    def test_a_retold_name_is_visible_to_the_agent_but_old_notes_stay_redacted(self):
        self.feed(chat("m1", "Bruno must not be contacted until the contract is signed"))
        self.r.other = lambda system, user: json.dumps({"delete": ["m1"], "terms": ["Bruno"]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m2", "please forget what I said about him"))
        self.assertEqual(self.m.guard.redact("ask Bruno", None), "ask [forgotten]")          # not yet told again
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m3", "Bruno signed, message Bruno now", "2026-11-05T10:00:00+05:30"))
        self.assertEqual(self.m.guard.redact("ask Bruno", None), "ask Bruno")                # unknown age = current: visible
        self.assertEqual(self.m.guard.redact("ask Bruno", "2026-11-02T10:00:00+05:30"), "ask [forgotten]")   # an old note


class SameEvent(CardGate):
    def test_date_and_number_words_do_not_stop_an_event_matching_its_own_plan(self):
        self.cards.create({"type": "plan", "key": "run 10 nov", "subject": "user", "family": "run"},
                          ver("morning run", start=f"{FLIGHT_DAY}T07:15:00+05:30", end=f"{FLIGHT_DAY}T08:15:00+05:30"))
        g = self.gate()
        self.assertTrue(g.check("calendar_create_event", {"title": "Run 6k with a friend", "start": f"{FLIGHT_DAY}T07:15:00+05:30",
                                                          "end": f"{FLIGHT_DAY}T08:15:00+05:30"})[0])      # it IS the run
        self.assertFalse(g.check("calendar_create_event", {"title": "Dentist", "start": f"{FLIGHT_DAY}T07:30:00+05:30",
                                                           "end": f"{FLIGHT_DAY}T08:00:00+05:30"})[0])      # another event clashes


class RoutineTitleInItsSlot(CardGate):
    def test_a_short_title_in_the_routines_own_slot_is_the_routine_but_other_events_still_clash(self):
        self.cards.create({"type": "plan", "key": "gym evening batch", "subject": "user", "family": "gym"},
                          dict(ver("7 pm gym"), rec="weekly thu 19:00-20:00"))
        g = self.gate()
        mk = lambda title, start, end: g.check("calendar_create_event", {"title": title, "start": f"2026-11-12T{start}:00+05:30",
                                                                         "end": f"2026-11-12T{end}:00+05:30"})
        self.assertTrue(mk("Gym", "19:00", "20:00")[0])                      # the routine itself, same slot
        self.assertFalse(mk("Dentist", "19:00", "19:45")[0])                 # a different event in that slot
        self.assertFalse(mk("Gym", "19:45", "20:30")[0])                     # same words but not the same slot


class StaleWindowsDoNotBlock(CardGate):
    def test_a_multi_day_or_midnight_plan_is_not_a_clash_but_a_timed_one_is(self):
        self.cards.create({"type": "plan", "key": "research round", "subject": "user", "family": "rr"},
                          dict(ver("research round"), start="2026-11-09T00:00:00+05:30", end="2026-11-13T00:00:00+05:30"))
        self.cards.create({"type": "plan", "key": "dentist visit", "subject": "user", "family": "dv"},
                          dict(ver("dentist"), start="2026-11-10T15:00:00+05:30", end="2026-11-10T16:00:00+05:30"))
        g = self.gate()
        mk = lambda t, a, b: g.check("calendar_create_event", {"title": t, "start": f"2026-11-10T{a}:00+05:30", "end": f"2026-11-10T{b}:00+05:30"})
        self.assertTrue(mk("Morning run", "07:15", "08:00")[0])
        self.assertFalse(mk("Lunch", "15:30", "16:30")[0])


class ClaimsWithoutWrites(AgentBase):
    def go(self, llm, world):
        w, orig = world, agent.World
        agent.World = lambda url: w
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                return agent.run_job("add a note", {"tools_url": "x"}, self.store, llm, self.guard)
        finally:
            agent.World = orig

    def test_a_claimed_change_with_no_write_is_pushed_back_once(self):
        llm = ScriptedLLM([{"role": "assistant", "content": "I've added the reminder."},
                           multi(("reminders_create", {"text": "x", "due": NOW})),
                           {"role": "assistant", "content": "Done, the reminder is set."}],
                          plan={"act": True, "apps": ["reminders"], "note": "x"})
        world = FakeWorld()
        out = self.go(llm, world)
        self.assertEqual([n for n, _ in world.calls if n == "reminders_create"], ["reminders_create"])   # it really wrote
        self.assertEqual(llm.kinds.count("loop"), 3)
        self.assertIn("reminder is set", out["reply"])

    def test_no_pushback_when_a_write_was_made_or_the_reply_claims_nothing(self):
        llm = ScriptedLLM([multi(("reminders_create", {"text": "x", "due": NOW})), {"role": "assistant", "content": "Done."}],
                          plan={"act": True, "apps": ["reminders"], "note": "x"})
        self.go(llm, FakeWorld())
        self.assertEqual(llm.kinds.count("loop"), 2)
        llm = ScriptedLLM([{"role": "assistant", "content": "That time is not in your notes, so I did nothing."}],
                          plan={"act": True, "apps": ["reminders"], "note": "x"})
        self.go(llm, FakeWorld())
        self.assertEqual(llm.kinds.count("loop"), 1)


class BriefAndDue(CardGate):
    def test_commitments_are_ranked_by_relevance_and_a_routine_is_one_line(self):
        self.cards.create({"type": "plan", "key": "morning run", "subject": "user", "family": "run"},
                          dict(ver("5k"), rec="daily 06:30"))
        self.cards.create({"type": "plan", "key": "chairs delivery", "subject": "user", "family": "d"},
                          ver("someone must sign", start="2026-11-12T14:00:00+05:30", end="2026-11-12T17:00:00+05:30"))
        brief = agent._brief(lambda t: [], self.guard, "remind me about the chairs delivery", self.cards, NOW)
        block = brief.split("KNOWN COMMITMENTS")[1]
        self.assertEqual(block.count("morning run"), 1)                               # collapsed
        self.assertLess(block.index("chairs delivery"), block.index("morning run"))   # the relevant one first

    def test_a_todo_with_only_a_due_date_is_upcoming_and_shows_it(self):
        cid = self.cards.create({"type": "todo", "key": "send the draft", "subject": "user", "family": "t"},
                                dict(ver("the draft", imp=3), end="2026-10-30"))                  # overdue by 11 days: out
        self.cards.create({"type": "todo", "key": "q4 goals", "subject": "user", "family": "t"},
                          dict(ver("goals", imp=3), end="2026-11-12"))
        self.cards.create({"type": "todo", "key": "no date", "subject": "user", "family": "t"}, ver("someday"))
        keys = [c["key"] for c in upcoming(self.cards.all(), NOW)]
        self.assertEqual(keys[0], "q4 goals")                                                  # dated, in the window, first
        self.assertIn("no date", keys)
        line = card_line(self.cards.get(self.cards.create({"type": "todo", "key": "due thing", "subject": "user", "family": "t"},
                                                          dict(ver("x"), end="2026-11-12"))), NOW)
        self.assertIn("due 2026-11-12 (in 2 days)", line)


class RuleOnlyDeleteIsAWithdrawal(CardBase):
    def test_a_confirm_call_that_deletes_only_the_rule_note_is_treated_as_a_withdrawal(self):
        self.feed(chat("m1", "never message Nikhil after 9 pm"),
                  add("rule", "nikhil late", "no msgs after 9", "never message Nikhil after 9 pm", subject="nikhil"))
        cid = self.cards[0]["cid"]
        self.r.other = lambda system, user: json.dumps({"delete": ["m1"], "terms": ["Nikhil"]})      # the model over-reaches
        self.r.queue.append({"forget": False, "ops": [{"op": "cancel", "id": cid, "quote": "forget the nikhil rule"}]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m2", "forget the nikhil rule, message him any time"))
        self.assertIn("m1", {n["id"] for n in self.m.store.all_notes()})                            # nothing erased
        self.assertEqual(self.m.store.fingerprints(), {})                                            # no fingerprints
        self.assertEqual(self.cur(self.cards[0])["status"], "cancelled")                             # the rule is off


if __name__ == "__main__":
    unittest.main()
