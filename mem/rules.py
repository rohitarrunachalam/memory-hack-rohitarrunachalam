"""Standing rules parsed into code checks (docs/design.md): quiet hours, never contact X, always cc Y.

A rule card may carry a parsed form in its version `meta` (JSON). Rules that cannot be parsed stay text
for the review model. The gate applies the parsed ones in code, in every mode (also in fast mode):
  quiet  who, from, to     no messages to `who` (everyone if empty) between from and to. With no end the
                           quiet hours run 21:00-06:00; a deferred message goes at 09:00 (or the end of
                           the quiet hours if that is later).
  never  who               never contact `who`.
  cc     who               always cc `who` on emails.
Nothing here logs text.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, time, timedelta

from .cards import active_rules, current, norm_subject, parse_ts

KINDS = ("quiet", "never", "cc")
DEFAULT_FROM, DEFAULT_TO, DEFER_AT = time(21, 0), time(6, 0), time(9, 0)
_HHMM = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def _t(s) -> time | None:
    m = _HHMM.match(str(s or ""))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return time(h, mi) if h < 24 and mi < 60 else None


def clean_rule(raw) -> str:
    """Validate the model's `rule` field; returns the JSON to store in meta, or '' (stays text)."""
    if not isinstance(raw, dict) or raw.get("kind") not in KINDS:
        return ""
    who = norm_subject(raw.get("who")) if raw.get("who") else ""
    if who == "user":
        who = ""
    if raw["kind"] in ("never", "cc") and not who:
        return ""                                          # these need a person
    out = {"kind": raw["kind"], "who": who}
    if raw["kind"] == "quiet":
        f, t = _t(raw.get("from")), _t(raw.get("to"))
        if f is None and t is None:
            return ""
        out["from"], out["to"] = (f or DEFAULT_FROM).strftime("%H:%M"), (t or DEFAULT_TO).strftime("%H:%M")
    return json.dumps(out)


def parsed(cards: list[dict], now: str) -> list[dict]:
    """Active rule cards that carry a parsed form (a cancelled rule is off)."""
    out = []
    for c in active_rules(cards, now):
        try:
            d = json.loads(current(c["versions"], now)["meta"] or "")
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("kind") in KINDS:
            out.append(dict(d, cid=c["cid"]))
    return out


def in_quiet(rule: dict, at: datetime) -> bool:
    f, t = _t(rule.get("from")) or DEFAULT_FROM, _t(rule.get("to")) or DEFAULT_TO
    cur = at.time().replace(second=0, microsecond=0)
    return (f <= cur < t) if f < t else (cur >= f or cur < t)


def defer_time(rule: dict, at: datetime) -> datetime:
    """When a message held back by quiet hours may go: 09:00, or the end of the quiet hours if later."""
    t = _t(rule.get("to")) or DEFAULT_TO
    go = max(DEFER_AT, t)
    cand = at.replace(hour=go.hour, minute=go.minute, second=0, microsecond=0)
    while cand <= at or in_quiet(rule, cand):
        cand += timedelta(days=1) if cand <= at else timedelta(minutes=30)
    return cand


# ---- who is a recipient ----------------------------------------------------------------------------
def identities(world, who: str) -> set[str]:
    """Names, handles, emails and ids that are `who` (from the contacts tool), lower case, no '@'."""
    ids = {who.lower()}
    ok, data = world.call("contacts_lookup", {"query": who})
    if ok and isinstance(data, list):
        for p in data:
            if isinstance(p, dict):
                for k in ("id", "name", "slack", "email"):
                    v = p.get(k)
                    if isinstance(v, str) and v:
                        ids.add(v.lower().lstrip("@"))
    return ids


def recipients(name: str, args: dict, world=None) -> list[str]:
    """Who a message-type write goes to (lower case, no '@')."""
    def flat(v):
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [x for y in v for x in flat(y)]
        return []
    out = []
    if name in ("slack_send_message", "slack_schedule_message", "email_send"):
        out = flat(args.get("to")) + (flat(args.get("cc")) if name == "email_send" else [])
    elif name == "email_reply" and world is not None:
        ok, data = world.call("email_read_thread", {"thread_id": args.get("thread_id", "")})
        out = _addresses(data) if ok else []
    return [x.lower().lstrip("@") for x in out]


def _addresses(o) -> list[str]:
    found = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("from", "to", "cc") and isinstance(v, (str, list)):
                found += [v] if isinstance(v, str) else [x for x in v if isinstance(x, str)]
            else:
                found += _addresses(v)
    elif isinstance(o, list):
        for x in o:
            found += _addresses(x)
    return found


def now_dt(now_iso: str) -> datetime | None:
    return parse_ts(now_iso)


def _dt(s, ref: datetime) -> datetime:
    """A time from a tool argument; no offset means the same offset as `ref`; unreadable means `ref`."""
    d = parse_ts(s)
    if d is None:
        return ref
    return d.replace(tzinfo=ref.tzinfo) if d.tzinfo is None else d
