"""Constants and environment access. Endpoint and key come from the environment only."""
from __future__ import annotations

import os

GATEWAY_CAP = 8000          # the gateway's hard limit per call (RULES.md section 5)
CALL_CAP = 6500             # our own, lower, cap per call: leaves room for estimate error
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"   # the only model allowed at runtime
TIMEOUT_S = 25              # per model call; /message and /answer have 30 s in total

# (model calls, input tokens) per request kind. Message/answer match RULES.md section 5;
# act is our own tighter cap (8 steps, at most 11 calls) under the gateway's 12 / 60,000.
MESSAGE_BUDGET = (2, 10_000)
ANSWER_BUDGET = (2, 4_000)
ACT_BUDGET = (11, 60_000)


def base_url() -> str:
    """OPENAI_BASE_URL, read at call time so the evaluation gateway always wins."""
    return os.environ.get("OPENAI_BASE_URL", "").rstrip("/")


def api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "")


def model() -> str:
    return os.environ.get("MODEL") or DEFAULT_MODEL
