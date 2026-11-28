"""The demo console's read-only endpoints: GET /memory (inspect) and GET /demo. Privacy and contract tests."""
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

from tests.test_cards import CardBase, add, chat, event

KEYS = {"now", "counts", "open_loops", "upcoming", "rules", "state", "cards"}


class Inspect(CardBase):
    def test_shape_on_an_empty_system(self):
        out = self.m.inspect()
        self.assertEqual(set(out), KEYS)
        self.assertEqual(out["counts"], {"notes": 0, "cards": 0, "state": 0, "tombstones": 0, "fingerprints": 0})
        json.dumps(out)                                                       # serialisable

    def test_it_lists_what_is_remembered_without_raw_note_text(self):
        self.feed(chat("m1", "Dentist on Thursday at five. SECRETWORDXYZ is only in the raw note."),
                  add("plan", "dentist", "Thursday at five", "Dentist on Thursday at five", start="2026-11-05T17:00:00",
                      imp=3, cat="health"))
        self.feed(chat("m2", "I need to renew my passport"), add("todo", "renew passport", "before the trip", "renew my passport"))
        self.feed(chat("m3", "never message Nikhil after 9 pm"),
                  add("rule", "nikhil late", "no msgs after 9", "never message Nikhil after 9 pm", subject="nikhil",
                      rule={"kind": "quiet", "who": "nikhil", "from": "21:00"}))
        self.feed(event("m4", "add_event", {"id": "e1", "title": "Quarterly planning", "start": "2026-11-12T15:00:00+05:30"}))
        out = self.m.inspect()
        self.assertEqual(out["counts"]["cards"], 3)
        self.assertEqual({c["type"] for c in out["cards"]}, {"plan", "todo", "rule"})
        self.assertTrue(any("passport" in l for l in out["open_loops"] + out["upcoming"]))
        self.assertTrue(any("never message Nikhil" in l or "no msgs after 9" in l for l in out["rules"]))
        self.assertTrue(any("Quarterly planning" in l for l in out["state"]))
        c = next(c for c in out["cards"] if c["type"] == "plan")
        self.assertEqual((c["status"], c["imp"], c["sources"]), ("active", 3, ["m1"]))
        self.assertNotIn("SECRETWORDXYZ", json.dumps(out))                      # raw notes are never exposed

    def test_after_a_forget_no_forgotten_text_only_counts(self):
        self.feed(chat("m1", "I am talking to Zentrix about a job"),
                  add("fact", "offer", "talking to Zentrix", "talking to Zentrix about a job", subject="user"))
        self.r.other = lambda system, user: json.dumps({"delete": ["m1"], "terms": ["Zentrix"]})
        with contextlib.redirect_stderr(io.StringIO()):
            self.m.add_message(chat("m2", "please forget that"))
        out = self.m.inspect()
        self.assertNotIn("zentrix", json.dumps(out).lower())
        self.assertEqual(out["counts"]["tombstones"], 1)
        self.assertGreaterEqual(out["counts"]["fingerprints"], 1)
        self.assertEqual(out["counts"]["cards"], 0)

    def test_a_failure_returns_an_error_shape_not_an_exception(self):
        self.m.store._db.close()
        out = self.m.inspect()
        self.assertEqual(set(out) - {"error"}, KEYS)
        self.assertIn("error", out)


class Routes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"] = "http://gateway.test/v1", "test"
        os.environ["MEMORY_DB"] = os.path.join(tempfile.mkdtemp(), "routes.db")
        import server
        cls.server = server
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()

    def test_memory_route(self):
        status, ctype, body = self.req("GET", "/memory")
        self.assertEqual((status, ctype), (200, "application/json"))
        self.assertEqual(set(json.loads(body)), KEYS)
        self.assertEqual(self.req("GET", "/memory?x=1")[0], 200)

    def test_demo_route_serves_a_static_self_contained_page(self):
        page = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "demo.html")
        if not os.path.exists(page):
            self.skipTest("web/demo.html not present yet")
        status, ctype, body = self.req("GET", "/demo")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        html = body.decode("utf-8")
        self.assertIn("<html", html.lower())
        for url in re.findall(r"(?:src|href)\s*=\s*[\"'](https?://[^\"']+)", html):
            self.fail(f"external resource: {url}")                                      # offline: nothing external
        for url in re.findall(r"https?://[^\s\"'<>)]+", html):
            self.assertTrue(url.startswith(("http://localhost", "http://host.docker.internal", "http://127.0.0.1")), url)
        self.assertEqual(self.req("GET", "/demo/")[0], 200)

    def test_the_contract_endpoints_and_unknown_paths_are_unchanged(self):
        self.assertEqual(json.loads(self.req("GET", "/health")[2]), {"ok": True})
        self.assertEqual(self.req("GET", "/nothing")[0], 404)
        self.assertEqual(self.req("POST", "/reset", {})[0], 200)
        status, _, body = self.req("POST", "/answer", {"question": "anything?"})
        self.assertEqual(status, 200)
        self.assertEqual(set(json.loads(body)), {"answer", "evidence", "trace"})
        self.assertEqual(self.req("POST", "/message", {"message": {"id": "m1", "ts": "2026-11-03T09:00:00+05:30",
                                                                   "type": "chat", "turns": [{"role": "user", "content": "hi"}]}})[0], 200)
        status, _, body = self.req("POST", "/act", {"request": "x", "mcp_url": None, "tools_url": None})
        self.assertEqual((status, set(json.loads(body))), (200, {"reply", "trace"}))


if __name__ == "__main__":
    unittest.main()
