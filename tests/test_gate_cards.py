import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import agent
from mem.cards import CardStore, active_rules, busy_windows
from mem.db import Store
from mem.forget import ForgetGuard
from mem.gate import WriteGate
from mem.llm import RequestBudget
from tests.test_agent import FakeWorld, ScriptedLLM, NOW, call

FLIGHT_DAY = "2026-11-13"


def ver(value, source="m1", **kw):
    d = {"value": value, "quote": value, "source": source, "said_at": NOW, "said_by": "user",
         "attribution": "user", "status": "active", "cat": "other", "imp": 2}
    d.update(kw)
    return d


class CardGate(unittest.TestCase):
    def setUp(self):
        self.store = Store(os.path.join(tempfile.mkdtemp(), "g.db"))
        self.cards = CardStore(self.store)
        self.guard = ForgetGuard(self.store)
        self.flight = self.cards.create({"type": "plan", "key": "jaipur flight", "subject": "user", "family": "trip"},
                                        ver("6E 2134", start=f"{FLIGHT_DAY}T18:15:00+05:30"))

    def gate(self, world=None, llm=None):
        return WriteGate(self.guard, llm or ScriptedLLM([]), RequestBudget.for_act(), world or FakeWorld(),
                         lambda t: [], NOW, "x", cards=self.cards, now_iso=NOW)

    def create(self, g, start, end, title="Gym"):
        return g.check("calendar_create_event", {"title": title, "start": f"{FLIGHT_DAY}T{start}:00+05:30",
                                                 "end": f"{FLIGHT_DAY}T{end}:00+05:30"})

    def test_a_chat_plan_is_a_busy_window_the_calendar_does_not_know(self):
        ok, why = self.create(self.gate(), "19:00", "20:00")                 # the gym block over the flight
        self.assertFalse(ok)
        self.assertIn("known commitment (jaipur flight", why)
        self.assertTrue(self.create(self.gate(), "10:00", "11:00")[0])         # hours before: fine
        self.assertTrue(self.create(self.gate(), "15:00", "16:00")[0])

    def test_travel_without_an_end_blocks_from_two_hours_before_until_midnight(self):
        self.cards.add_version(self.flight, ver("6E 2134", "m2", cat="travel", start=f"{FLIGHT_DAY}T18:15:00+05:30"))
        self.assertTrue(self.create(self.gate(), "14:00", "15:00")[0])        # well before the window
        self.assertFalse(self.create(self.gate(), "16:30", "17:00")[0])       # inside the 2 h before departure
        self.assertFalse(self.create(self.gate(), "22:00", "23:00")[0])       # after departure, same day
        nxt = self.gate().check("calendar_create_event", {"title": "Gym", "start": "2026-11-14T07:00:00+05:30",
                                                          "end": "2026-11-14T08:00:00+05:30"})
        self.assertTrue(nxt[0])                                                # the next day is free

    def test_plan_without_an_end_is_assumed_to_last_an_hour(self):
        self.assertFalse(self.create(self.gate(), "18:30", "19:00")[0])
        self.assertTrue(self.create(self.gate(), "19:15", "20:00")[0])         # after the assumed hour

    def test_cancelled_done_or_dateless_plans_are_not_busy(self):
        self.cards.add_version(self.flight, ver("6E 2134", "m2", status="cancelled", start=f"{FLIGHT_DAY}T18:15:00+05:30"))
        self.assertTrue(self.create(self.gate(), "18:30", "19:30")[0])
        self.cards.create({"type": "plan", "key": "party", "subject": "user", "family": "party"}, ver("sometime"))
        self.cards.create({"type": "plan", "key": "dayplan", "subject": "user", "family": "x"},
                          ver("all day", start=FLIGHT_DAY))                    # a date with no time is not a window
        self.assertEqual([c["key"] for *_, c in busy_windows(self.cards.all(), NOW)], [])   # nothing in force
        self.assertTrue(self.create(self.gate(), "10:00", "11:00")[0])

    def test_moving_the_event_that_is_the_plan_is_not_a_clash(self):
        self.cards.create({"type": "plan", "key": "dentist", "subject": "user", "family": "d"},
                          ver("Dr Shah", start=f"{FLIGHT_DAY}T10:00:00+05:30", end=f"{FLIGHT_DAY}T10:45:00+05:30"))
        world = FakeWorld([{"id": "evt_dentist", "title": "Dentist - Dr. Shah",
                            "start": f"{FLIGHT_DAY}T10:00:00+05:30", "end": f"{FLIGHT_DAY}T10:45:00+05:30"}])
        ok, _ = self.gate(world).check("calendar_update_event", {"event_id": "evt_dentist", "title": "Dentist - Dr. Shah",
                                       "start": f"{FLIGHT_DAY}T10:30:00+05:30", "end": f"{FLIGHT_DAY}T11:15:00+05:30"})
        self.assertTrue(ok)
        ok, why = self.gate(world).check("calendar_create_event", {"title": "Call", "start": f"{FLIGHT_DAY}T10:30:00+05:30",
                                                                    "end": f"{FLIGHT_DAY}T11:00:00+05:30"})
        self.assertFalse(ok)                                                   # something else over the dentist is a clash

    def test_active_rule_cards_reach_the_review_and_cancelled_ones_do_not(self):
        rule = self.cards.create({"type": "rule", "key": "nikhil late", "subject": "nikhil", "family": "r"},
                                 ver("never message Nikhil after 9 pm"))
        seen = []

        class Spy(ScriptedLLM):
            def chat(self, messages, budget, **kw):
                seen.append(messages[1]["content"])
                return super().chat(messages, budget, **kw)
        self.gate(llm=Spy([])).check("slack_send_message", {"to": "@nikhil", "text": "hi"})
        self.assertIn("STANDING RULES", seen[0])
        self.assertIn("never message Nikhil after 9 pm", seen[0])
        self.cards.add_version(rule, ver("never message Nikhil after 9 pm", "m3", status="cancelled"))
        self.assertEqual(active_rules(self.cards.all(), NOW), [])               # cancelling turns the rule off
        seen.clear()
        g = self.gate(llm=Spy([]))
        g.check("slack_send_message", {"to": "@nikhil", "text": "hi"})
        self.assertNotIn("never message Nikhil", seen[0])

    def test_routines_become_busy_windows_on_their_days(self):
        from mem.cards import expand_rec
        n = "2026-11-10T22:30:00+05:30"                                    # a Tuesday night
        self.assertEqual([(a.strftime("%a %H:%M"), b.strftime("%H:%M")) for a, b in expand_rec("weekly tue,thu 07:15", n, 7)],
                         [("Tue 07:15", "08:15"), ("Thu 07:15", "08:15"), ("Tue 07:15", "08:15")])
        self.assertEqual(expand_rec("weekly mon 11:00-11:30", n, 7)[0][1].strftime("%H:%M"), "11:30")
        self.assertTrue(len(expand_rec("weekdays 09:00", n, 7)) >= 5)
        for bad in ("", "sometimes", "weekly 25:00", "weekly 07:15", "every other day 7"):
            self.assertEqual(expand_rec(bad, n), [], bad)

    def test_a_weekly_routine_blocks_events_on_its_days_only(self):
        self.cards.create({"type": "plan", "key": "morning run", "subject": "user", "family": "run"},
                          dict(ver("5k run"), rec="weekly tue,thu 07:15"))
        g = self.gate()
        # NOW is Tue 2026-11-10; the next Thursday is the 12th
        ok, why = g.check("calendar_create_event", {"title": "Sync", "start": "2026-11-12T07:30:00+05:30",
                                                    "end": "2026-11-12T08:00:00+05:30"})
        self.assertFalse(ok)
        self.assertIn("known commitment (morning run", why)
        self.assertTrue(g.check("calendar_create_event", {"title": "Sync", "start": "2026-11-12T09:30:00+05:30",
                                                          "end": "2026-11-12T10:00:00+05:30"})[0])      # after the run
        self.assertTrue(g.check("calendar_create_event", {"title": "Sync", "start": "2026-11-11T07:30:00+05:30",
                                                          "end": "2026-11-11T08:00:00+05:30"})[0])      # Wednesday: no run

    def test_a_cancelled_routine_is_not_busy(self):
        cid = self.cards.create({"type": "plan", "key": "morning run", "subject": "user", "family": "run"},
                                dict(ver("5k run"), rec="weekly tue,thu 07:15"))
        self.cards.add_version(cid, dict(ver("5k run", "m2", status="cancelled"), rec="weekly tue,thu 07:15"))
        self.assertTrue(self.gate().check("calendar_create_event", {"title": "Sync", "start": "2026-11-12T07:30:00+05:30",
                                                                    "end": "2026-11-12T08:00:00+05:30"})[0])

    def test_day_offsets_are_computed_by_code(self):
        from mem.cards import rel_days
        self.assertEqual(rel_days("2026-11-13T18:15:00+05:30", NOW), "in 3 days")
        self.assertEqual(rel_days("2026-11-10T23:00:00+05:30", NOW), "today")
        self.assertEqual(rel_days("2026-11-09T01:00:00+05:30", NOW), "1 day ago")
        self.assertEqual(rel_days("2026-11-11", NOW), "in 1 day")
        self.assertEqual(rel_days("nonsense", NOW), "")
        from mem.cards import card_line
        self.assertIn("(in 3 days)", card_line(self.cards.get(self.flight), NOW))

    def test_cancelled_plans_are_shown_to_the_agent_and_the_review(self):
        dinner = self.cards.create({"type": "plan", "key": "dinner with ines", "subject": "ines", "family": "d"},
                                   ver("dinner at 20:30", start="2026-11-11T20:30:00+05:30"))
        self.cards.add_version(dinner, ver("dinner at 20:30", "m2", status="cancelled", start="2026-11-11T20:30:00+05:30"))
        brief = agent._brief(lambda t: [], self.guard, "send Ines a reminder about dinner", self.cards, NOW)
        self.assertIn("CANCELLED OR DONE - do NOT act on these", brief)
        self.assertIn("dinner with ines", brief)
        self.assertNotIn("dinner with ines", brief.split("KNOWN COMMITMENTS")[-1].split("NOTES:")[0] if "KNOWN COMMITMENTS" in brief else "")
        seen = []

        class Spy(ScriptedLLM):
            def chat(self, messages, budget, **kw):
                seen.append(messages[1]["content"])
                return super().chat(messages, budget, **kw)
        self.gate(llm=Spy([])).check("slack_send_message", {"to": "@ines", "text": "see you soon"})
        self.assertIn("CANCELLED OR DONE (never act on these)", seen[0])
        self.assertIn("dinner with ines", seen[0])
        self.assertIn("cancelled", seen[0])

    def test_brief_shows_rules_and_commitments(self):
        self.cards.create({"type": "rule", "key": "r", "subject": "nikhil", "family": "r"}, ver("never message Nikhil after 9 pm"))
        b = agent._brief(lambda t: [], self.guard, "x", self.cards, NOW)
        self.assertIn("STANDING RULES", b)
        self.assertIn("never message Nikhil after 9 pm", b)
        self.assertIn("KNOWN COMMITMENTS", b)
        self.assertIn("jaipur flight", b)

    def test_end_to_end_the_gym_block_is_blocked_by_code_without_the_model(self):
        llm = ScriptedLLM([call("calendar_create_event", {"title": "Gym", "start": f"{FLIGHT_DAY}T19:00:00+05:30",
                                                         "end": f"{FLIGHT_DAY}T20:00:00+05:30"}),
                           {"role": "assistant", "content": "Skipped Friday: your flight leaves at 6:15 pm."}],
                          plan={"act": True, "apps": ["calendar"], "note": "x"})
        world = FakeWorld()
        w, orig = world, agent.World
        agent.World = lambda url: w
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                out = agent.run_job("block gym on friday", {"tools_url": "x"}, self.store, llm, self.guard,
                                    cards=self.cards)
        finally:
            agent.World = orig
        self.assertEqual([n for n, _ in world.calls if n == "calendar_create_event"], [])
        self.assertNotIn("review", llm.kinds)                                   # blocked by the code check alone
        self.assertTrue(any(s.get("blocked") for s in out["trace"]))


if __name__ == "__main__":
    unittest.main()
