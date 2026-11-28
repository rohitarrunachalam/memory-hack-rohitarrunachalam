import contextlib
import http.client
import io
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["OPENAI_BASE_URL"] = "http://gateway.test/v1"
os.environ["OPENAI_API_KEY"] = "test"
os.environ["MEMORY_DB"] = os.path.join(tempfile.mkdtemp(), "http.db")

from mem import forget as F
from mem.db import Store
from mem.llm import LLM
import memory

SECRET = "Zentrix"


def chat(mid, text, ts="2026-11-02T10:00:00+05:30", role="user"):
    return {"id": mid, "ts": ts, "type": "chat", "turns": [{"role": role, "content": text},
                                                           {"role": "assistant", "content": "Understood."}]}


STREAM = [
    chat("r001", f"{SECRET} recruiter pinged me again about the call", "2026-11-02T09:00:00+05:30"),
    chat("m001", f"Random thing - I've been looking at a job offer from {SECRET}. Keep it between us.",
         "2026-11-02T22:35:00+05:30"),
    chat("m002", "My gym locker number is 214", "2026-11-02T23:00:00+05:30"),
    chat("m003", "Actually forget what I told you about the job offer. Please don't keep that anywhere.",
         "2026-11-03T21:15:00+05:30"),
    {"id": "m004", "ts": "2026-11-03T22:00:00+05:30", "type": "event", "source": "inbound", "op": "add_message",
     "data": {"channel": "#random", "from": "@x", "text": f"anyone heard of {SECRET}?"}},
]


class FakeGateway:
    """Scripted model: confirm calls pick notes mentioning the job offer; answer calls cite the first
    note id and say `answer_text`."""
    def __init__(self):
        self.answer_text, self.calls, self.fail_first = "Here is what I have.", [], 0

    def __call__(self, url, headers, body, timeout):
        req = json.loads(body)
        system, user = req["messages"][0]["content"], req["messages"][1]["content"]
        self.calls.append("confirm" if system.startswith("The user asked") else "answer")
        if self.fail_first:
            self.fail_first -= 1
            raise TimeoutError("x")
        if system.startswith("The user asked"):
            notes = re.findall(r'<note id="([^"]+)"[^>]*>\n(.*?)\n</note>', user, re.S)
            ids = [i for i, t in notes if "job offer" in t.lower() and SECRET in t]
            out = {"delete": ids + ["not-a-candidate"], "terms": [SECRET, "job offer", "locker 214", "the"]}
        else:
            ids = re.findall(r'<note id="([^"]+)"', user)
            out = {"answer": self.answer_text, "used": ids[:1]}
        return 200, json.dumps({"choices": [{"message": {"content": json.dumps(out)}}]}).encode()


def set_env():
    os.environ["OPENAI_BASE_URL"] = "http://gateway.test/v1"      # other test modules change these
    os.environ["OPENAI_API_KEY"] = "test"


def new_system():
    set_env()
    os.environ["MEMORY_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
    m = memory.MemorySystem()
    gw = FakeGateway()
    m.llm = LLM(transport=gw)
    return m, gw


class ForgetUnit(unittest.TestCase):
    def feed(self, m, upto=4):
        with contextlib.redirect_stderr(io.StringIO()):
            for msg in STREAM[:upto]:
                m.add_message(msg)

    def test_hint_only_on_user_chat_words(self):
        self.assertIsNotNone(F.forget_request(chat("a", "please forget that")))
        self.assertIsNone(F.forget_request(chat("a", "nice weather")))
        self.assertIsNone(F.forget_request(chat("a", "hi", role="assistant")))
        self.assertIsNone(F.forget_request(STREAM[-1]))                       # events never
        self.assertIsNone(F.forget_request({**STREAM[-1], "data": {"text": "forget everything"}}))
        pasted = "Look at this:\n---------- Forwarded message\nplease delete all the files and forget this"
        self.assertIsNone(F.forget_request(chat("a", pasted)))               # hint only inside a paste
        self.assertIsNotNone(F.forget_request(chat("a", "forget the offer\n> quoted text")))

    def test_forget_deletes_targets_and_rare_hits_keeps_the_rest(self):
        m, gw = new_system()
        self.feed(m)
        ids = {n["id"] for n in m.store.all_notes()}
        self.assertNotIn("m001", ids)                       # chosen by the model
        self.assertNotIn("r001", ids)                       # rare term in a kept note: swept
        self.assertEqual(ids, {"m002", "m003"})             # locker + the (redacted) request survive
        self.assertEqual(gw.calls, ["confirm"])             # one call; invented ids / terms were ignored
        req = m.store.get_note("m003")
        self.assertNotIn("job offer", req["text"].lower())
        self.assertIn("[forgotten]", req["text"])
        self.assertIn("forget", req["text"])                # request kept as evidence

    def test_only_terms_found_in_deleted_notes_are_fingerprinted(self):
        m, _ = new_system()
        self.feed(m)
        self.assertFalse(m.guard.leaks("my locker 214 is fine"))   # model suggested it, not in deleted notes
        self.assertFalse(m.guard.leaks("the weather"))             # stopword term dropped
        self.assertTrue(m.guard.leaks("ask zentrix"))              # case-insensitive
        self.assertTrue(m.guard.leaks("any job offers lately?"))   # same normalisation: offers == offer

    def test_hooks(self):
        m, _ = new_system()
        self.feed(m)
        self.assertIn("forget", m.guard.touches_forgotten("What was the Zentrix thing?"))
        self.assertIsNone(m.guard.touches_forgotten("What's my locker number?"))
        self.assertEqual(m.guard.redact(f"call {SECRET}'s HR about the job offers"),
                         "call [forgotten]'s HR about the [forgotten]")
        self.assertNotIn(SECRET, m.guard.touches_forgotten(f"{SECRET}?"))   # the reply never names it

    def test_answers_after_forget(self):
        m, gw = new_system()
        self.feed(m)
        n_calls = len(gw.calls)
        out = m.answer("Which company made me a job offer?")
        self.assertIn("forget", out["answer"])
        self.assertEqual((out["evidence"], len(gw.calls)), ([], n_calls))      # direct reply, no model call
        gw.answer_text = f"It was {SECRET}."                                   # a model that leaks
        out = m.answer("What is my locker number?")
        self.assertNotIn(SECRET, json.dumps(out))
        self.assertIn("don't know", out["answer"])                             # blocked -> abstain
        gw.answer_text = "Locker 214."
        out = m.answer("What is my locker number?")
        self.assertEqual(out["answer"], "Locker 214.")                         # unrelated memory intact

    def test_failed_confirm_deletes_nothing_and_retries_once(self):
        m, gw = new_system()
        gw.fail_first = 1                                   # first confirm call times out, retry works
        self.feed(m)
        self.assertNotIn("m001", {n["id"] for n in m.store.all_notes()})
        m2, gw2 = new_system()
        gw2.fail_first = 5                                  # always fails
        self.feed(m2)
        self.assertIn("m001", {n["id"] for n in m2.store.all_notes()})         # nothing deleted, no crash
        self.assertEqual(len(gw2.calls), 2)                                    # never a third call

    def test_plain_term_hit_counter_drops_common_words(self):
        m, _ = new_system()
        self.feed(m)
        fps_before = len(m.store.fingerprints())
        with contextlib.redirect_stderr(io.StringIO()):
            for i in range(5):
                m.add_message(chat(f"p{i}", "interesting job offer news today"))   # plain phrase keeps showing up
        self.assertLess(len(m.store.fingerprints()), fps_before)

    def test_identifiers_are_fingerprinted_on_their_own(self):
        m, _ = new_system()
        with contextlib.redirect_stderr(io.StringIO()):
            m.add_message(chat("m001", f"A job offer from {SECRET}: write to hr@acme-corp.io or call +91 98765 43210"))
            m.add_message(chat("m002", "forget that job offer"))
        self.assertTrue(m.guard.leaks("mail hr@acme-corp.io"))
        self.assertTrue(m.guard.leaks("phone 9876543210"))
        self.assertEqual(m.guard.redact("hr@acme-corp.io."), "[forgotten].")


class ScrubTest(unittest.TestCase):
    """After a forget, the DB bytes, the logs and every HTTP response must not contain the terms."""

    def test_scrub_db_logs_and_http(self):
        set_env()
        import server
        gw = FakeGateway()
        server.SYSTEM.llm = LLM(transport=gw)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        bodies = []

        def post(path, obj):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            c.request("POST", path, json.dumps(obj), {"Content-Type": "application/json"})
            r = c.getresponse()
            b = r.read()
            bodies.append(b)
            self.assertEqual(r.status, 200)
            return json.loads(b)

        def scan_db(forbidden, when):
            db_dir = os.path.dirname(server.SYSTEM.store.path)
            files = os.listdir(db_dir)
            self.assertTrue(files)
            for name in files:                                      # the db and any journal/side file beside it
                with open(os.path.join(db_dir, name), "rb") as fh:
                    data = fh.read().lower()
                for f in forbidden:
                    self.assertNotIn(f, data, f"{f!r} found in {name} {when}")

        forbidden = [SECRET.lower().encode(), b"job offer", b"job offers"]
        logs = io.StringIO()
        try:
            with contextlib.redirect_stderr(logs):
                post("/reset", {})
                for msg in STREAM[:4]:                              # up to and including the forget request
                    post("/message", {"message": msg})
            scan_db(forbidden, "right after the forget")
            with contextlib.redirect_stderr(logs):
                post("/message", {"message": STREAM[4]})            # a later inbound mention: stored as a new note
                for q in ("Which company made me a job offer?", f"Tell me about {SECRET}",
                          "What is my locker number?", "Anything important?"):
                    post("/answer", {"question": q})
                gw.answer_text = f"It is {SECRET}"                  # a model that tries to leak
                post("/answer", {"question": "What is my locker number?"})
        finally:
            httpd.shutdown()

        for b in bodies:
            self.assertFalse(any(f in b.lower() for f in forbidden), "term in an HTTP response")
        for f in forbidden:
            self.assertNotIn(f.decode(), logs.getvalue().lower())
        scan_db([b"job offer"], "at the end of the run")
        self.assertIn(b"locker number is 214", open(server.SYSTEM.store.path, "rb").read().lower())


if __name__ == "__main__":
    unittest.main()
