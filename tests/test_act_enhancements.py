import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import agent
from mem.cards import CardStore
from tests.test_agent import AgentBase, FakeWorld, ScriptedLLM, call, multi, send, NOW
from tests.test_rules import World as RuleWorld, ver
from mem import rules as R
import contextlib
import io


class FailingWorld(FakeWorld):
    def call(self, name, args):
        self.calls.append((name, args))
        if name == "slack_send_message":
            return False, {"error": "message rejected by the app"}
        return True, {"done": name}


def tool_results(llm):
    """Tool messages the model saw in its last loop prompt."""
    msgs = json.loads(llm.seen_loop_prompts[-1])
    return [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]


class BlockedWrites(AgentBase):
    def test_app_failure_is_reported_with_attempt_and_stop_after_second(self):
        llm = ScriptedLLM([call("slack_send_message", {"to": "@a", "text": "x"}, "c1"),
                           call("slack_send_message", {"to": "@a", "text": "y"}, "c2"),
                           {"role": "assistant", "content": "I could not send it."}],
                          reviews=[{"allow": True}, {"allow": True}])
        out = self.run_job(llm, FailingWorld())
        first, second = tool_results(llm)
        self.assertFalse(first["ok"])
        self.assertIn("NOT done", first["status"])
        self.assertEqual((first["attempt"], second["attempt"]), (1, 2))
        self.assertNotIn("STOP", first["advice"])
        self.assertIn("STOP", second["advice"])
        self.assertIn("rejected", second["reason"])
        self.assertTrue(out["reply"].startswith("Not done: slack_send_message (message rejected by the app)"))
        self.assertIn("I could not send it.", out["reply"])

    def test_blocked_write_says_blocked_and_adaptation_clears_the_footer(self):
        llm = ScriptedLLM([call("slack_send_message", {"to": "@a", "text": "x"}, "c1"),
                           call("slack_send_message", {"to": "@a", "text": "reworded"}, "c2"),
                           {"role": "assistant", "content": "Sent a reworded note."}],
                          reviews=[{"allow": False, "why": "mentions a private detail"}, {"allow": True}])
        world = FakeWorld()
        out = self.run_job(llm, world)
        self.assertIn("BLOCKED", llm.seen_loop_prompts[1])
        self.assertEqual(len(self.writes(world)), 1)
        self.assertNotIn("Not completed", out["reply"])            # the retry succeeded

    def test_footer_skips_reasons_that_leak(self):
        self.forget_term("secretword")
        llm = ScriptedLLM([call("slack_send_message", {"to": "@a", "text": "x"}),
                           {"role": "assistant", "content": "Could not send."}],
                          reviews=[{"allow": False, "why": "do not mention secretword"}])
        out = self.run_job(llm, FakeWorld())
        self.assertNotIn("secretword", out["reply"].lower())

    def test_claim_without_write_gets_a_note(self):
        llm = ScriptedLLM([{"role": "assistant", "content": "I sent it."}] * 2)
        out = self.run_job(llm, FakeWorld())
        self.assertTrue(out["reply"].startswith("I sent it."))
        self.assertIn("Note: no change was actually made.", out["reply"])

    def test_no_note_when_a_write_succeeded_or_reply_is_negative(self):
        llm = ScriptedLLM([call("slack_send_message", {"to": "@a", "text": "x"}),
                           {"role": "assistant", "content": "Sent."}], reviews=[{"allow": True}])
        self.assertNotIn("Note:", self.run_job(llm, FakeWorld())["reply"])
        llm = ScriptedLLM([{"role": "assistant", "content": "I did not send it."}])
        self.assertNotIn("Note:", self.run_job(llm, FakeWorld())["reply"])


class DraftOnly(AgentBase):
    def test_draft_goes_back_as_reply_without_any_write(self):
        draft = "Hi team, " + "here is the wording. " * 25
        llm = ScriptedLLM([], plan={"act": False, "apps": [], "note": draft})
        world = FakeWorld()
        out = self.run_job(llm, world, "draft a note, do not send")
        self.assertEqual(out["reply"], draft.strip())
        self.assertGreater(len(out["reply"]), 400)
        self.assertEqual(world.calls, [])
        self.assertIn("draft", agent.PLAN_SYSTEM)

    def test_leaking_draft_is_replaced(self):
        self.forget_term()
        llm = ScriptedLLM([], plan={"act": False, "apps": [], "note": "Draft: about Zentrix"})
        self.assertEqual(self.run_job(llm, FakeWorld())["reply"], agent.SAFE_REPLY)


class Guidance(unittest.TestCase):
    def test_loop_prompt_covers_the_new_rules(self):
        for needle in ("STOP", "removed: instruction", "STILL complete", "never act on a guess",
                       "confirm", "Do not invent", "identical read"):
            self.assertIn(needle, agent.LOOP_SYSTEM)


class ReadCache(AgentBase):
    def test_identical_read_hits_the_world_once(self):
        llm = ScriptedLLM([call("contacts_lookup", {"query": "A"}, "c1"),
                           call("contacts_lookup", {"query": "A"}, "c2"),
                           {"role": "assistant", "content": "ok"}])
        world = FakeWorld()
        out = self.run_job(llm, world)
        self.assertEqual(sum(1 for n, _ in world.calls if n == "contacts_lookup"), 1)
        self.assertIn("same lookup", llm.seen_loop_prompts[-1])
        self.assertTrue(any(s.get("cached") for s in out["trace"]))

    def test_different_arguments_and_reads_after_a_write_are_not_cached(self):
        llm = ScriptedLLM([call("contacts_lookup", {"query": "A"}, "c1"),
                           call("contacts_lookup", {"query": "B"}, "c2"),
                           call("reminders_create", {"text": "t", "due": NOW}, "c3"),
                           call("contacts_lookup", {"query": "A"}, "c4"),
                           {"role": "assistant", "content": "ok"}],
                          plan={"act": True, "apps": ["reminders"], "note": "x"})
        world = FakeWorld()
        self.run_job(llm, world)
        self.assertEqual(sum(1 for n, _ in world.calls if n == "contacts_lookup"), 3)


class StandingRules(AgentBase):
    def test_quiet_hours_defer_a_send_and_the_reason_is_real(self):
        cards = CardStore(self.store)
        cards.create({"type": "rule", "key": "quiet nikhil", "subject": "nikhil", "family": "r"},
                     ver("no messages after 9 pm", R.clean_rule({"kind": "quiet", "who": "nikhil", "from": "21:00"})))
        world = RuleWorld()
        world.schemas = FakeWorld().schemas
        llm = ScriptedLLM([call("slack_send_message", {"to": "@nikhil", "text": "on track"}),
                           {"role": "assistant", "content": "Scheduled it for 9 am because of the quiet hours rule."}])
        orig = agent.World
        agent.World = lambda url: world
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                out = agent.run_job("tell Nikhil", {"tools_url": "http://w.test/t"}, self.store, llm, self.guard, cards=cards)
        finally:
            agent.World = orig
        sent = [(n, a) for n, a in world.calls if n.startswith("slack_")]
        self.assertEqual([n for n, _ in sent], ["slack_schedule_message"])
        self.assertEqual(sent[0][1]["send_at"], "2026-11-11T09:00:00+05:30")
        self.assertNotIn("Not completed", out["reply"])
        self.assertIn("quiet hours", llm.seen_loop_prompts[-1])

    def test_reply_is_checked_against_forgotten_terms(self):
        self.forget_term()
        llm = ScriptedLLM([{"role": "assistant", "content": "Mentioned Zentrix."}])
        self.assertEqual(self.run_job(llm, FakeWorld())["reply"], agent.SAFE_REPLY)


if __name__ == "__main__":
    unittest.main()
