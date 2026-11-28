import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import agent
from mem import rules as R
from mem.cards import CardStore
from mem.db import Store
from mem.forget import ForgetGuard
from mem.gate import WriteGate
from mem.llm import RequestBudget
from tests.test_agent import FakeWorld, ScriptedLLM, call, multi

NOW = "2026-11-10T22:30:00+05:30"          # 10:30 pm: inside 21:00-06:00


def dt(s):
    return datetime.fromisoformat(s)


class World(FakeWorld):
    PEOPLE = {"nikhil": [{"id": "p_nikhil", "name": "Nikhil Bhat", "slack": "@nikhil", "email": "nikhil@corp.test"}],
              "priya": [{"id": "p_priya", "name": "Priya Rao", "slack": "@priya", "email": "priya@corp.test"}]}

    def call(self, name, args):
        self.calls.append((name, args))
        if name == "contacts_lookup":
            return True, self.PEOPLE.get(str(args.get("query", "")).lower(), [])
        if name == "email_read_thread":
            return True, {"messages": [{"from": "nikhil@corp.test", "to": ["me@corp.test"]}]}
        return True, {"done": name}


def ver(value, meta="", status="active", source="m1", **kw):
    d = {"value": value, "quote": value, "source": source, "said_at": NOW, "said_by": "user",
         "attribution": "user", "status": status, "cat": "work", "imp": 2, "meta": meta}
    d.update(kw)
    return d


class Parsing(unittest.TestCase):
    def test_clean_rule(self):
        q = json.loads(R.clean_rule({"kind": "quiet", "who": "Nikhil", "from": "21:00"}))
        self.assertEqual((q["who"], q["from"], q["to"]), ("nikhil", "21:00", "06:00"))     # no end: 21:00-06:00
        self.assertEqual(json.loads(R.clean_rule({"kind": "quiet", "to": "07:30"}))["from"], "21:00")
        for bad in (None, {}, {"kind": "weird"}, {"kind": "never"}, {"kind": "cc", "who": ""},
                    {"kind": "quiet", "from": "9pm"}, {"kind": "quiet"}, "text"):
            self.assertEqual(R.clean_rule(bad), "", bad)
        self.assertEqual(json.loads(R.clean_rule({"kind": "never", "who": "@Nikhil"}))["who"], "nikhil")

    def test_quiet_hours_and_deferral(self):
        rule = {"kind": "quiet", "who": "", "from": "21:00", "to": "06:00"}
        self.assertTrue(R.in_quiet(rule, dt("2026-11-10T22:30:00+05:30")))
        self.assertTrue(R.in_quiet(rule, dt("2026-11-11T03:00:00+05:30")))
        self.assertFalse(R.in_quiet(rule, dt("2026-11-10T07:00:00+05:30")))
        self.assertFalse(R.in_quiet(rule, dt("2026-11-10T20:59:00+05:30")))
        self.assertEqual(R.defer_time(rule, dt("2026-11-10T22:30:00+05:30")).isoformat(), "2026-11-11T09:00:00+05:30")
        self.assertEqual(R.defer_time(rule, dt("2026-11-11T03:00:00+05:30")).isoformat(), "2026-11-11T09:00:00+05:30")
        late = {"kind": "quiet", "who": "", "from": "21:00", "to": "10:30"}
        self.assertEqual(R.defer_time(late, dt("2026-11-10T22:30:00+05:30")).isoformat(), "2026-11-11T10:30:00+05:30")
        day = {"kind": "quiet", "who": "", "from": "13:00", "to": "14:00"}          # a non-overnight window
        self.assertTrue(R.in_quiet(day, dt("2026-11-10T13:30:00+05:30")))
        self.assertFalse(R.in_quiet(day, dt("2026-11-10T14:00:00+05:30")))


class Enforcement(unittest.TestCase):
    def setUp(self):
        self.store = Store(os.path.join(tempfile.mkdtemp(), "r.db"))
        self.cards = CardStore(self.store)
        self.guard = ForgetGuard(self.store)

    def rule(self, value, kind=None, status="active", **kw):
        meta = R.clean_rule(dict(kind=kind, **kw)) if kind else ""
        return self.cards.create({"type": "rule", "key": value[:30], "subject": kw.get("who", "user"), "family": "r"},
                                 ver(value, meta, status))

    def gate(self, world=None, now=NOW, fast=False):
        return WriteGate(self.guard, ScriptedLLM([]), RequestBudget.for_act(), world or World(), lambda t: [],
                         now, "x", fast=fast, cards=self.cards, now_iso=now)

    def test_a_message_to_that_person_in_quiet_hours_is_deferred_to_nine(self):
        self.rule("never message Nikhil after 9 pm", "quiet", who="nikhil", **{"from": "21:00"})
        name, args, note, why = self.gate().apply_rules("slack_send_message", {"to": "@nikhil", "text": "on track"})
        self.assertIsNone(why)
        self.assertEqual(name, "slack_schedule_message")
        self.assertEqual(args, {"to": "@nikhil", "text": "on track", "send_at": "2026-11-11T09:00:00+05:30"})
        self.assertIn("quiet hours", note)

    def test_other_people_channels_and_daytime_are_untouched(self):
        self.rule("never message Nikhil after 9 pm", "quiet", who="nikhil", **{"from": "21:00"})
        g = self.gate()
        self.assertEqual(g.apply_rules("slack_send_message", {"to": "@priya", "text": "x"})[0], "slack_send_message")
        self.assertEqual(g.apply_rules("slack_send_message", {"to": "#payments", "text": "x"})[0], "slack_send_message")
        day = self.gate(now="2026-11-10T15:00:00+05:30")
        self.assertEqual(day.apply_rules("slack_send_message", {"to": "@nikhil", "text": "x"})[0], "slack_send_message")

    def test_a_scheduled_message_inside_the_quiet_hours_is_moved(self):
        self.rule("quiet after 9 pm", "quiet", **{"from": "21:00"})                      # for everyone
        name, args, note, why = self.gate(now="2026-11-10T15:00:00+05:30").apply_rules(
            "slack_schedule_message", {"to": "@priya", "text": "x", "send_at": "2026-11-10T23:00:00+05:30"})
        self.assertEqual((name, args["send_at"]), ("slack_schedule_message", "2026-11-11T09:00:00+05:30"))
        ok = self.gate().apply_rules("slack_schedule_message", {"to": "@priya", "text": "x",
                                                                  "send_at": "2026-11-11T10:00:00+05:30"})
        self.assertEqual(ok[1]["send_at"], "2026-11-11T10:00:00+05:30")                  # outside the window: kept

    def test_email_in_quiet_hours_is_blocked_with_a_reminder_advice(self):
        self.rule("quiet after 9 pm", "quiet", **{"from": "21:00"})
        *_, why = self.gate().apply_rules("email_send", {"to": "nikhil@corp.test", "subject": "s", "body": "b"})
        self.assertIn("create a reminder for 2026-11-11T09:00:00", why)

    def test_never_contact_blocks_sends_and_thread_replies(self):
        self.rule("never contact Nikhil", "never", who="nikhil")
        g = self.gate()
        self.assertIn("never", g.apply_rules("slack_send_message", {"to": "@nikhil", "text": "x"})[3])
        self.assertIn("never", g.apply_rules("email_send", {"to": ["nikhil@corp.test"], "subject": "s", "body": "b"})[3])
        self.assertIn("never", g.apply_rules("email_reply", {"thread_id": "t1", "body": "b"})[3])   # the thread has him
        self.assertIsNone(g.apply_rules("slack_send_message", {"to": "@priya", "text": "x"})[3])

    def test_always_cc_adds_the_person_to_an_email(self):
        self.rule("always cc Priya on emails", "cc", who="priya")
        g = self.gate()
        name, args, note, why = g.apply_rules("email_send", {"to": "nikhil@corp.test", "subject": "s", "body": "b"})
        self.assertEqual(args["cc"], ["priya@corp.test"])
        _, args2, _, _ = g.apply_rules("email_send", {"to": "priya@corp.test", "subject": "s", "body": "b"})
        self.assertNotIn("cc", args2)                                                    # she is already a recipient

    def test_cancelled_and_unparsed_rules_do_nothing(self):
        cid = self.rule("never message Nikhil after 9 pm", "quiet", who="nikhil", **{"from": "21:00"})
        self.cards.add_version(cid, ver("never message Nikhil after 9 pm", "", "cancelled", "m2"))
        self.rule("be nice to people")                                                   # free text: stays for the review
        self.assertEqual(self.gate().apply_rules("slack_send_message", {"to": "@nikhil", "text": "x"})[0],
                         "slack_send_message")

    def test_rules_apply_in_fast_mode_too(self):
        self.rule("never contact Nikhil", "never", who="nikhil")
        self.assertIsNotNone(self.gate(fast=True).apply_rules("slack_send_message", {"to": "@nikhil", "text": "x"})[3])

    def test_end_to_end_the_agent_sends_nothing_now_and_schedules_for_nine(self):
        self.store.add_note({"id": "m1", "ts": NOW, "type": "chat", "turns": [{"role": "user", "content": "hi"}]})
        self.rule("never message Nikhil after 9 pm", "quiet", who="nikhil", **{"from": "21:00"})
        llm = ScriptedLLM([multi(("slack_send_message", {"to": "@nikhil", "text": "on track"})),
                           {"role": "assistant", "content": "Scheduled for 9 am."}],
                          plan={"act": True, "apps": ["slack"], "note": "x"}, reviews=[{"allow": True}])
        world = World()
        w, orig = world, agent.World
        agent.World = lambda url: w
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                out = agent.run_job("tell Nikhil", {"tools_url": "x"}, self.store, llm, self.guard, cards=self.cards)
        finally:
            agent.World = orig
        sent = [(n, a) for n, a in world.calls if n.startswith("slack_")]
        self.assertEqual(sent, [("slack_schedule_message", {"to": "@nikhil", "text": "on track",
                                                            "send_at": "2026-11-11T09:00:00+05:30"})])
        self.assertTrue(any(s.get("tool") == "slack_schedule_message" and s.get("ok") for s in out["trace"]))


if __name__ == "__main__":
    unittest.main()
