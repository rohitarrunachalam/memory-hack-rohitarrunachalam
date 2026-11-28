"""Token estimate that matches the gateway's rule (harness/proxy.py billable_text + common.approx_tokens).

Copied, not imported, so the shipped code never depends on harness/. A test compares the two.
"""
from __future__ import annotations

import json


def approx_tokens(text: str) -> int:
    """~4 ASCII characters per token; every non-ASCII character counts as one token."""
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return max(1, ascii_n // 4 + (len(text) - ascii_n))


def _msg_text(m: dict) -> str:
    c = m.get("content", "")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c or "")


def billable_text(req: dict) -> str:
    """Everything the model will read, as one string (messages, tool calls, schemas, ...)."""
    parts = []
    for m in req.get("messages", []):
        parts.append(_msg_text(m))
        for k in ("name", "tool_call_id"):
            if m.get(k):
                parts.append(str(m[k]))
        if m.get("tool_calls"):
            parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    for k in ("tools", "response_format", "stop", "tool_choice"):
        if req.get(k):
            parts.append(json.dumps(req[k], ensure_ascii=False))
    return " ".join(parts)


def estimate_request(req: dict) -> int:
    return approx_tokens(billable_text(req))
