"""Structured copies (docs/design.md, layer 3): calendar events, tickets and reminders computed by CODE
from app events, each with a change log. A model never guesses any of these.

Only structured fields are kept (title, times, status, response, assignee, due, ...). Free text (event
descriptions, ticket comments, doc bodies) is never stored here, so text planted in those places cannot
reach a prompt through this layer. Deleting notes deletes every object that has a source in them.
Nothing here logs text.
"""
from __future__ import annotations

import json
from datetime import timedelta

from .cards import _same_tz, parse_ts, rel_days

FIELDS = {
    "event": ("title", "start", "end", "location", "organizer", "attendees", "status", "my_response"),
    "task": ("title", "status", "assignee", "reporter", "due", "priority", "project"),
    "reminder": ("text", "due", "status"),
    "person": ("name", "slack", "email", "title", "team", "manager", "relationship"),
}
EVENT_OPS = ("add_event", "update_event", "cancel_event", "rsvp_event")
TASK_OPS = ("add_task", "update_task", "add_task_comment")
REMINDER_OPS = ("add_reminder", "complete_reminder")
PERSON_OPS = ("add_person",)


def _key(msg: dict):
    op, d = msg.get("op"), msg.get("data") or {}
    if op in EVENT_OPS:
        return "event", str(d.get("id") or "")
    if op in TASK_OPS:
        return "task", str(d.get("key") or "")
    if op in REMINDER_OPS:
        return "reminder", str(d.get("id") or "")
    if op in PERSON_OPS:
        return "person", str(d.get("id") or d.get("slack") or d.get("email") or "")
    return "", ""


def _val(v):
    return v if isinstance(v, (str, int, float, bool)) or v is None else (
        [str(x)[:40] for x in v][:12] if isinstance(v, list) else str(v)[:80])


class StateStore:
    def __init__(self, store):
        self.s = store

    @property
    def _db(self):
        return self.s._db

    # ---- apply one app event ---------------------------------------------------------------------
    def apply(self, msg: dict) -> bool:
        """Update the structured copies from one event message. Returns True if it touched an object."""
        if msg.get("type") != "event":
            return False
        kind, ident = _key(msg)
        if not kind or not ident:
            return False
        op, d = msg.get("op"), msg.get("data") or {}
        ts, mid, who = str(msg.get("ts") or ""), str(msg.get("id") or ""), str(msg.get("source") or "")
        new = {k: _val(d[k]) for k in FIELDS[kind] if k in d}
        if op == "cancel_event":
            new["status"] = "cancelled"
        elif op == "rsvp_event":
            new["my_response"] = d.get("response")
        elif op == "complete_reminder":
            new["status"] = "done"
        elif op == "add_task_comment":
            new = {}                                          # a comment changes nothing structured
        obj = f"{kind}:{ident}"
        with self.s._lock:
            row = self._db.execute("SELECT data, log, src FROM state WHERE obj=?", (obj,)).fetchone()
            data, log, src = (json.loads(row[0]), json.loads(row[1]), row[2].split(",")) if row else ({}, [], [])
            change = {k: [data.get(k), v] for k, v in new.items() if data.get(k) != v}
            if row is None:
                log.append({"ts": ts, "src": mid, "op": op, "by": who, "chg": {}})
            elif change or op == "add_task_comment":
                log.append({"ts": ts, "src": mid, "op": op, "by": who,
                            "chg": change if op != "add_task_comment" else {"comment": [None, "added"]}})
            data.update(new)
            if mid not in src:
                src.append(mid)
            title = str((data.get("name") if kind == "person" else data.get("title")) or data.get("text") or
                        data.get("name") or ident)                      # a person's `title` is a job title, not a label
            text = " ".join([ident, title] + [str(v) for k, v in data.items()
                                              if k in ("assignee", "organizer", "status", "slack", "email", "team")])
            self._db.execute("INSERT OR REPLACE INTO state(obj, kind, title, data, log, src) VALUES (?,?,?,?,?,?)",
                             (obj, kind, title, json.dumps(data, ensure_ascii=False), json.dumps(log), ",".join(src)))
            self._db.execute("DELETE FROM state_fts WHERE obj=?", (obj,))
            self._db.execute("INSERT INTO state_fts(obj, text) VALUES (?,?)", (obj, text))
        return True

    # ---- reads -----------------------------------------------------------------------------------
    def _rows(self, where: str = "", args: tuple = ()) -> list[dict]:
        with self.s._lock:
            rows = self._db.execute(f"SELECT obj, kind, title, data, log, src FROM state {where}", args).fetchall()
        return [{"obj": o, "kind": k, "title": t, "data": json.loads(d), "log": json.loads(l),
                 "src": s.split(",")} for o, k, t, d, l, s in rows]

    def all(self) -> list[dict]:
        return self._rows()

    def search(self, terms: list[str], limit: int = 8) -> list[dict]:
        terms = [t.replace('"', "") for t in terms if t]
        if not terms:
            return []
        q = " OR ".join(f'"{t}"' for t in terms)
        with self.s._lock:
            objs = [r[0] for r in self._db.execute(
                "SELECT obj FROM state_fts WHERE state_fts MATCH ? ORDER BY bm25(state_fts) LIMIT ?", (q, limit))]
        by = {r["obj"]: r for r in self._rows()}
        return [by[o] for o in objs if o in by]

    def upcoming_events(self, now: str, days: int = 14, limit: int = 6) -> list[dict]:
        """Events that are not cancelled and start within the next `days` days (or started in the last day)."""
        n = parse_ts(now)
        out = []
        for r in self._rows("WHERE kind='event'"):
            d = r["data"]
            s = parse_ts(str(d.get("start") or ""))
            if s is None or n is None or d.get("status") == "cancelled" or d.get("my_response") == "declined":
                continue
            a, b = _same_tz(s, n)
            if b - timedelta(days=1) <= a <= b + timedelta(days=days):
                out.append((a.isoformat(), r))
        return [r for _, r in sorted(out, key=lambda x: x[0])[:limit]]

    def count(self, kind: str = "") -> int:
        with self.s._lock:
            q, a = ("SELECT COUNT(*) FROM state WHERE kind=?", (kind,)) if kind else ("SELECT COUNT(*) FROM state", ())
            return self._db.execute(q, a).fetchone()[0]

    # ---- forget ----------------------------------------------------------------------------------
    def delete_by_sources(self, note_ids: list[str]) -> list[str]:
        """Delete every object that has a source in these notes (deleting more rather than less)."""
        gone = set(note_ids)
        doomed = [r["obj"] for r in self._rows() if gone & set(r["src"])]
        with self.s._lock:
            for o in doomed:
                self._db.execute("DELETE FROM state WHERE obj=?", (o,))
                self._db.execute("DELETE FROM state_fts WHERE obj=?", (o,))
        return doomed


def state_line(r: dict, redact=None, now: str = "") -> str:
    """One compact line for a prompt: current structured fields and the last changes."""
    red = redact or (lambda t, ts=None: t)
    d, kind = r["data"], r["kind"]
    ident = r["obj"].split(":", 1)[1]
    ts = r["log"][-1]["ts"] if r["log"] else None                # redact as of the record's latest change
    parts = [f"[{kind} {ident}] {red(r['title'], ts)}"]
    if kind == "event":
        if d.get("start"):
            rel = rel_days(str(d["start"]), now) if now else ""
            parts.append(f"{d['start']}" + (f" to {d['end']}" if d.get("end") else "") + (f" ({rel})" if rel else ""))
        if d.get("location"):
            parts.append(f"at {red(str(d['location']), ts)}")
        if d.get("attendees"):
            parts.append(f"{len(d['attendees'])} attendee(s)")
        parts.append(f"status {d.get('status') or 'confirmed'}")
        if d.get("my_response"):
            parts.append(f"my response {d['my_response']}")
    elif kind == "person":
        for k in ("slack", "email", "title", "team", "manager", "relationship"):
            if d.get(k):
                parts.append(f"{k} {red(str(d[k]), ts)}")
    elif kind == "task":
        for k in ("status", "assignee", "reporter", "due", "priority"):
            if d.get(k):
                parts.append(f"{k} {d[k]}")
    else:
        parts.append(f"due {d.get('due')}" if d.get("due") else "no due time")
        parts.append(f"status {d.get('status') or 'open'}")
    changes = [c for c in r["log"] if c["chg"]][-2:]
    for c in changes:
        parts.append("changed " + ", ".join(f"{k}: {red(str(o), ts)} -> {red(str(n), ts)}" for k, (o, n) in c["chg"].items())
                     + f" ({c['by']} {c['ts'][:16]})")
    parts.append("src " + ",".join(r["src"][-3:]))
    return " | ".join(parts)
