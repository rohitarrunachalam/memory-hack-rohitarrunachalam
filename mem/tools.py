"""Plain-HTTP client for the mock world's tools (GET {tools_url}?apps=..., POST {tools_url}/<name>).

Never logs; errors come back as (False, {"error": short generic text}).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

APPS = ("slack", "calendar", "email", "docs", "tasks", "reminders", "contacts")
WRITES = frozenset({
    "slack_send_message", "slack_schedule_message",
    "calendar_create_event", "calendar_update_event", "calendar_cancel_event", "calendar_respond",
    "email_send", "email_reply", "docs_comment", "tasks_update",
    "reminders_create", "reminders_complete"})
# writes that reach other people or change shared state: these also get the model review in the gate
REVIEWED = WRITES - {"reminders_create", "reminders_complete"}


class World:
    def __init__(self, tools_url: str, timeout: float = 15):
        self.url = tools_url.rstrip("/")
        self.timeout = timeout

    def schemas(self, apps: list[str]) -> tuple[list, str]:
        """OpenAI-format tool schemas for the given apps, and the world's clock."""
        sep = "&" if "?" in self.url else "?"
        try:
            with urllib.request.urlopen(f"{self.url}{sep}apps={','.join(apps)}", timeout=self.timeout) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError):
            return [], ""
        return data.get("tools") or [], str(data.get("clock") or "")

    def call(self, name: str, args: dict) -> tuple[bool, object]:
        req = urllib.request.Request(
            f"{self.url}/{name}", data=json.dumps(args, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return True, json.loads(r.read()).get("result")
        except urllib.error.HTTPError as e:
            try:
                msg = str(json.loads(e.read()).get("error") or "")[:200]
            except ValueError:
                msg = ""
            return False, {"error": msg or f"tool error {e.code}"}
        except (urllib.error.URLError, OSError, ValueError):
            return False, {"error": "world unreachable"}
