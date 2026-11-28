"""The one place a model call is made. Plain stdlib HTTP to OPENAI_BASE_URL, model from MODEL.

Every call is charged against a per-request RequestBudget BEFORE it is sent: if it would exceed
the call count, the request's token budget or our per-call cap, it is refused locally (no 413/429).
Errors carry only a kind and an HTTP status - never request or response text.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from . import config
from .log import log
from .tokens import estimate_request


class LLMError(Exception):
    """kind: no_config | too_large | budget_calls | budget_tokens | network | over_cap | over_budget
    | http_error | bad_response. The message is the kind only."""

    def __init__(self, kind: str, status: int | None = None):
        super().__init__(kind)
        self.kind = kind
        self.status = status


class RequestBudget:
    """Calls and input tokens available to one /message, /answer or /act request."""

    def __init__(self, calls: int, tokens: int):
        self.calls, self.tokens = calls, tokens
        self.calls_used = 0
        self.tokens_used = 0

    @classmethod
    def for_message(cls) -> "RequestBudget":
        return cls(*config.MESSAGE_BUDGET)

    @classmethod
    def for_answer(cls) -> "RequestBudget":
        return cls(*config.ANSWER_BUDGET)

    @classmethod
    def for_act(cls) -> "RequestBudget":
        return cls(*config.ACT_BUDGET)

    def calls_left(self) -> int:
        return self.calls - self.calls_used

    def tokens_left(self) -> int:
        """Largest next call that fits: the per-call cap or what the request has left."""
        return max(0, min(config.CALL_CAP, self.tokens - self.tokens_used))

    def charge(self, est: int) -> None:
        if est > config.CALL_CAP:
            raise LLMError("too_large")
        if self.calls_used >= self.calls:
            raise LLMError("budget_calls")
        if self.tokens_used + est > self.tokens:
            raise LLMError("budget_tokens")
        self.calls_used += 1
        self.tokens_used += est


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class LLM:
    def __init__(self, transport=_urllib_transport):
        self._transport = transport   # replaceable in tests

    def complete(self, messages: list, budget: RequestBudget, *, max_tokens: int = 500,
                 temperature: float = 0.2, tools: list | None = None, tool_choice=None,
                 timeout: float = config.TIMEOUT_S) -> dict:
        """One chat completion; returns the assistant message dict."""
        base, key = config.base_url(), config.api_key()
        if not base or not key:
            raise LLMError("no_config")
        req = {"model": config.model(), "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "reasoning": {"effort": "none"}}
        if tools:
            req["tools"] = tools
        if tool_choice:
            req["tool_choice"] = tool_choice
        est = estimate_request(req)
        budget.charge(est)            # refuses locally before anything is sent
        try:
            status, body = self._transport(
                f"{base}/chat/completions",
                {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                json.dumps(req, ensure_ascii=False).encode(), timeout)
        except (urllib.error.URLError, TimeoutError, OSError):
            log("llm_error", kind="network", tokens=est)
            raise LLMError("network") from None
        if status != 200:
            kind = {413: "over_cap", 429: "over_budget"}.get(status, "http_error")
            log("llm_error", kind=kind, status=status, tokens=est)
            raise LLMError(kind, status)
        try:
            return json.loads(body)["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            log("llm_error", kind="bad_response", tokens=est)
            raise LLMError("bad_response") from None

    def chat(self, messages: list, budget: RequestBudget, **kw) -> str:
        """Like complete() but returns just the text ('' if the model returned none)."""
        return self.complete(messages, budget, **kw).get("content") or ""
