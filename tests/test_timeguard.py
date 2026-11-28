import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem.timeguard import DEADLINES, FAST_AFTER_S, Deadline, RunClock
from tests.test_agent import AgentBase, FakeWorld, ScriptedLLM, call, multi, send, NOW  # noqa: F401
from mem import agent
from mem.gate import WriteGate
from mem.llm import RequestBudget


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class TimeTests(unittest.TestCase):
    def test_fast_mode_starts_22_minutes_after_reset(self):
        c = Clock()
        rc = RunClock(now=c)
        c.t += FAST_AFTER_S - 1
        self.assertFalse(rc.fast())
        c.t += 2
        self.assertTrue(rc.fast())
        rc.reset()                                   # /reset starts the timer again
        self.assertFalse(rc.fast())
        self.assertEqual(FAST_AFTER_S, 22 * 60)

    def test_deadlines(self):
        self.assertEqual((DEADLINES["message"], DEADLINES["answer"], DEADLINES["job"]), (25.0, 20.0, 60.0))
        c = Clock()
        d = Deadline(20, now=c)
        self.assertFalse(d.expired())
        self.assertEqual(d.timeout(), 20)
        c.t += 19
        self.assertTrue(d.expired())                 # under 3 s left: no new model call
        self.assertEqual(d.timeout(), 1.0)           # never zero or negative


class FastModeGate(AgentBase):
    def test_fast_mode_skips_review_but_keeps_code_checks(self):
        self.forget_term()
        llm = ScriptedLLM([multi(send("@a"), send("@b", "about Zentrix"))])
        world = FakeWorld()
        w = world
        orig = agent.World
        agent.World = lambda url: w
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                agent.run_job("send notes", {"tools_url": "x"}, self.store, llm, self.guard, fast=True)
        finally:
            agent.World = orig
        self.assertNotIn("review", llm.kinds)                                   # no review call in fast mode
        self.assertEqual([a["to"] for _, a in self.writes(world)], ["@a"])      # leak check still blocks the other


class SharedTaskRule(AgentBase):
    def gate(self, world):
        return WriteGate(self.guard, ScriptedLLM([]), RequestBudget.for_act(), world, lambda t: [], NOW, "x")

    def test_tasks_update_is_reviewed_only_when_shared(self):
        class W(FakeWorld):
            def call(self, name, args):
                self.calls.append((name, args))
                return True, {"key": args["key"], "assignee": "@me", "reporter": "@me" if args["key"] == "OWN" else "@boss"}
        g = self.gate(W())
        self.assertFalse(g.needs_review("tasks_update", {"key": "OWN", "status": "done"}))     # own task
        self.assertTrue(g.needs_review("tasks_update", {"key": "TEAM", "status": "done"}))     # reported by someone else
        self.assertTrue(g.needs_review("tasks_update", {"key": "OWN", "comment": "hi"}))       # a comment is visible
        self.assertTrue(g.needs_review("tasks_update", {"key": "OWN", "assignee": "@x"}))      # changes who owns it

    def test_cancel_and_respond_are_always_reviewed(self):
        g = self.gate(FakeWorld())
        self.assertTrue(g.needs_review("calendar_cancel_event", {"event_id": "e"}))
        self.assertTrue(g.needs_review("calendar_respond", {"event_id": "e", "response": "declined"}))


if __name__ == "__main__":
    unittest.main()
