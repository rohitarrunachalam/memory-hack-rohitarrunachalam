import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mem import config
from mem.llm import LLM, LLMError, RequestBudget
from mem.log import log
from mem.tokens import approx_tokens, billable_text, estimate_request

OK_BODY = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}).encode()


class FakeTransport:
    def __init__(self, status=200, body=OK_BODY, exc=None):
        self.status, self.body, self.exc, self.calls = status, body, exc, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        if self.exc:
            raise self.exc
        return self.status, self.body


class Env(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "MODEL")}
        os.environ["OPENAI_BASE_URL"] = "http://gateway.test/v1/"
        os.environ["OPENAI_API_KEY"] = "test-key"
        os.environ.pop("MODEL", None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class TokenEstimate(unittest.TestCase):
    def test_matches_harness(self):
        from harness.common import approx_tokens as h_approx
        from harness.proxy import billable_text as h_billable
        req = {"messages": [{"role": "system", "content": "sys"},
                            {"role": "user", "content": [{"type": "text", "text": "héllo ✓ नमस्ते"}]},
                            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "x": "y"}]},
                            {"role": "tool", "tool_call_id": "c1", "name": "t", "content": "res"}],
               "tools": [{"type": "function", "function": {"name": "f"}}],
               "response_format": {"type": "json_object"}, "tool_choice": "auto", "stop": ["x"]}
        self.assertEqual(billable_text(req), h_billable(req))
        self.assertEqual(estimate_request(req), h_approx(h_billable(req)))

    def test_non_ascii_counts_one_each(self):
        self.assertEqual(approx_tokens("a" * 40), 10)
        self.assertEqual(approx_tokens("नमस्ते"), 6)


class ClientTests(Env):
    def test_url_and_model_come_from_env(self):
        t = FakeTransport()
        self.assertEqual(LLM(t).chat([{"role": "user", "content": "q"}], RequestBudget.for_answer()), "hi")
        url, headers, payload = t.calls[0]
        self.assertEqual(url, "http://gateway.test/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(payload["model"], config.DEFAULT_MODEL)
        os.environ["MODEL"] = "other/model"
        LLM(t).chat([{"role": "user", "content": "q"}], RequestBudget.for_answer())
        self.assertEqual(t.calls[1][2]["model"], "other/model")

    def test_no_config_refuses_without_sending(self):
        os.environ["OPENAI_BASE_URL"] = ""
        t = FakeTransport()
        with self.assertRaises(LLMError) as cm:
            LLM(t).chat([{"role": "user", "content": "q"}], RequestBudget.for_answer())
        self.assertEqual(cm.exception.kind, "no_config")
        self.assertEqual(t.calls, [])

    def test_third_call_never_sent(self):
        t, b = FakeTransport(), RequestBudget.for_message()
        m = [{"role": "user", "content": "q"}]
        LLM(t).chat(m, b)
        LLM(t).chat(m, b)
        with self.assertRaises(LLMError) as cm:
            LLM(t).chat(m, b)
        self.assertEqual(cm.exception.kind, "budget_calls")
        self.assertEqual(len(t.calls), 2)

    def test_token_budget_refused_before_sending(self):
        t, b = FakeTransport(), RequestBudget.for_answer()      # 4,000 tokens
        big = [{"role": "user", "content": "w" * 12000}]         # ~3,000 tokens
        LLM(t).chat(big, b)
        with self.assertRaises(LLMError) as cm:
            LLM(t).chat(big, b)                                   # would be ~6,000 in total
        self.assertEqual(cm.exception.kind, "budget_tokens")
        self.assertEqual(len(t.calls), 1)

    def test_per_call_cap(self):
        t = FakeTransport()
        over = [{"role": "user", "content": "w" * (config.CALL_CAP * 4 + 100)}]
        with self.assertRaises(LLMError) as cm:
            LLM(t).chat(over, RequestBudget.for_act())
        self.assertEqual(cm.exception.kind, "too_large")
        self.assertEqual(t.calls, [])

    def test_non_ascii_text_hits_the_cap(self):
        t = FakeTransport()
        with self.assertRaises(LLMError) as cm:
            LLM(t).chat([{"role": "user", "content": "न" * 7000}], RequestBudget.for_act())
        self.assertEqual(cm.exception.kind, "too_large")

    def test_tool_schemas_are_counted(self):
        t = FakeTransport()
        tools = [{"type": "function", "function": {"name": "f", "description": "d" * 30000}}]
        with self.assertRaises(LLMError) as cm:
            LLM(t).complete([{"role": "user", "content": "q"}], RequestBudget.for_act(), tools=tools)
        self.assertEqual(cm.exception.kind, "too_large")

    def test_http_errors_carry_no_text(self):
        secret = "SECRET-PASTED-TEXT"
        for status, kind in ((413, "over_cap"), (429, "over_budget"), (500, "http_error")):
            t = FakeTransport(status=status, body=secret.encode())
            with contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(LLMError) as cm:
                    LLM(t).chat([{"role": "user", "content": secret}], RequestBudget.for_answer())
            self.assertEqual((cm.exception.kind, cm.exception.status), (kind, status))
            self.assertNotIn(secret, str(cm.exception) + err.getvalue())

    def test_network_and_bad_body(self):
        m = [{"role": "user", "content": "q"}]
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(LLMError) as cm:
                LLM(FakeTransport(exc=TimeoutError("SECRET"))).chat(m, RequestBudget.for_answer())
            self.assertEqual(cm.exception.kind, "network")
            self.assertNotIn("SECRET", str(cm.exception))
            with self.assertRaises(LLMError) as cm:
                LLM(FakeTransport(body=b"not json SECRET")).chat(m, RequestBudget.for_answer())
            self.assertEqual(cm.exception.kind, "bad_response")
            self.assertNotIn("SECRET", str(cm.exception))

    def test_null_content_is_empty_string(self):
        body = json.dumps({"choices": [{"message": {"content": None}}]}).encode()
        self.assertEqual(LLM(FakeTransport(body=body)).chat(
            [{"role": "user", "content": "q"}], RequestBudget.for_answer()), "")


class LogTests(unittest.TestCase):
    def test_text_never_reaches_the_log(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            log("stored", id="m012", n=3, text="the user said something private",
                err="ValueError", note="Zentrix")
        out = buf.getvalue()
        self.assertIn("id=m012", out)
        self.assertIn("n=3", out)
        self.assertIn("err=ValueError", out)
        self.assertNotIn("private", out)
        self.assertNotIn("Zentrix", out)          # key 'note' is not an allowed string key
        self.assertIn("text=?", out)

    def test_id_with_spaces_is_masked(self):
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            log("x", id="has some text")
        self.assertIn("id=?", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
