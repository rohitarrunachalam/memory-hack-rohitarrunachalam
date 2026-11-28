"""Memory cards: typed facts with append-only versions (docs/design.md, layer 2).

A card is a stable identity (type, key, subject, family, parent, obj_id). Every change is a new
version row (value, quote, source note, who said it, effective_from, optional start/end/rec, status);
nothing is overwritten. The card's CURRENT version is the newest one whose effective_from has passed,
so a future-dated change keeps the old version current until then.

Single-valued types (fact, preference, rule, progress, relationship): the same subject + key replaces
the old value. Multi-valued types (plan, todo): change only through upd / cancel / done.
Nothing here logs text.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta

SINGLE = ("fact", "preference", "rule", "progress", "relationship")
MULTI = ("plan", "todo")
TYPES = SINGLE + MULTI
AUTHORITY = frozenset({"rule", "preference", "relationship"})   # only the user's own words may create these
CATS = ("work", "health", "fitness", "family", "social", "travel", "finance", "food", "other")
STATUSES = ("active", "cancelled", "superseded", "done")
SELF = frozenset({"user", "me", "i", "myself", "self", "my"})


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s).lower())            # letters and digits of ANY script; accents kept
    s = "".join(c if (c.isalnum() or unicodedata.category(c).startswith("M")) else " " for c in s)
    return re.sub(r"\s+", " ", s).strip()[:60]


def norm_subject(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s or "").lower().replace("@", "").strip())[:40]
    return "user" if s in SELF or not s else s


def parse_ts(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(s))
    except (ValueError, TypeError):
        return None


def _not_after(effective_from: str, now: str) -> bool:
    """Has effective_from passed? (empty = always effective)."""
    if not effective_from:
        return True
    a, b = parse_ts(effective_from), parse_ts(now)
    if a is None or b is None:
        return True
    if a.tzinfo is None and b.tzinfo is not None:
        a = a.replace(tzinfo=b.tzinfo)
    if a.tzinfo is not None and b.tzinfo is None:
        b = b.replace(tzinfo=a.tzinfo)
    return a <= b


def current(versions: list[dict], now: str) -> dict:
    """The version in force at `now`: newest whose effective_from has passed (else the oldest)."""
    for v in sorted(versions, key=lambda v: -v["v"]):
        if _not_after(v["effective_from"], now):
            return v
    return min(versions, key=lambda v: v["v"])


_VCOLS = ("cid", "v", "value", "quote", "source", "said_at", "said_by", "attribution", "effective_from",
          "start", "end", "rec", "status", "cat", "imp", "meta")
_CCOLS = ("cid", "type", "key", "subject", "family", "parent", "obj_id")


class CardStore:
    def __init__(self, store):
        self.s = store

    @property
    def _db(self):
        return self.s._db

    # ---- writes ------------------------------------------------------------------------------
    def create(self, card: dict, ver: dict) -> str:
        with self.s._lock:
            cur = self._db.execute(
                "INSERT INTO cards(cid, type, key, subject, family, parent, obj_id) VALUES ('',?,?,?,?,?,?)",
                (card["type"], card["key"], card["subject"], card.get("family", ""), card.get("parent", ""),
                 card.get("obj_id", "")))
            cid = f"c{cur.lastrowid}"
            self._db.execute("UPDATE cards SET cid=? WHERE n=?", (cid, cur.lastrowid))
            self._insert_version(cid, 1, ver)
            self._reindex(cid)
            return cid

    def add_version(self, cid: str, ver: dict) -> int:
        with self.s._lock:
            row = self._db.execute("SELECT COALESCE(MAX(v),0) FROM card_versions WHERE cid=?", (cid,)).fetchone()
            v = row[0] + 1
            self._insert_version(cid, v, ver)
            self._reindex(cid)
            return v

    def _insert_version(self, cid: str, v: int, ver: dict) -> None:
        self._db.execute(
            "INSERT INTO card_versions(cid, v, value, quote, source, said_at, said_by, attribution, "
            "effective_from, start, end, rec, status, cat, imp, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (cid, v, ver["value"], ver["quote"], ver["source"], ver["said_at"], ver["said_by"],
             ver["attribution"], ver.get("effective_from", ""), ver.get("start", ""), ver.get("end", ""),
             ver.get("rec", ""), ver["status"], ver["cat"], ver["imp"], ver.get("meta", "")))

    def _reindex(self, cid: str) -> None:
        card = self._card_row(cid)
        if not card:
            return
        vs = self._versions(cid)
        text = " ".join([card["key"], card["subject"], card["family"]] +
                        [f"{v['value']} {v['quote']}" for v in vs])
        self._db.execute("DELETE FROM cards_fts WHERE cid=?", (cid,))
        self._db.execute("INSERT INTO cards_fts(cid, text) VALUES (?,?)", (cid, text))

    # ---- reads -------------------------------------------------------------------------------
    def _card_row(self, cid: str) -> dict | None:
        row = self._db.execute("SELECT cid, type, key, subject, family, parent, obj_id FROM cards WHERE cid=?",
                               (cid,)).fetchone()
        return dict(zip(_CCOLS, row)) if row else None

    def _versions(self, cid: str) -> list[dict]:
        rows = self._db.execute(f"SELECT {', '.join(_VCOLS)} FROM card_versions WHERE cid=? ORDER BY v",
                                (cid,)).fetchall()
        return [dict(zip(_VCOLS, r)) for r in rows]

    def get(self, cid: str) -> dict | None:
        with self.s._lock:
            card = self._card_row(cid)
            if not card:
                return None
            card["versions"] = self._versions(cid)
            return card

    def all(self) -> list[dict]:
        with self.s._lock:
            cids = [r[0] for r in self._db.execute("SELECT cid FROM cards ORDER BY n").fetchall()]
            out = []
            for c in cids:
                card = self._card_row(c)
                if card:
                    card["versions"] = self._versions(c)
                    out.append(card)
            return out

    def find(self, type_: str, key: str, subject: str) -> list[dict]:
        """Cards with the same identity (type + key + subject), newest first."""
        with self.s._lock:
            cids = [r[0] for r in self._db.execute(
                "SELECT cid FROM cards WHERE type=? AND key=? AND subject=? ORDER BY n DESC",
                (type_, key, subject)).fetchall()]
        return [c for c in (self.get(x) for x in cids) if c]

    def by_obj(self, obj_id: str) -> dict | None:
        if not obj_id:
            return None
        with self.s._lock:
            row = self._db.execute("SELECT cid FROM cards WHERE obj_id=? ORDER BY n LIMIT 1", (obj_id,)).fetchone()
        return self.get(row[0]) if row else None

    def descendants(self, cid: str) -> list[str]:
        """Cards below `cid` through parent links (the family that a cancel or delete cascades through)."""
        out, todo = [], [cid]
        with self.s._lock:
            while todo:
                kids = [r[0] for r in self._db.execute("SELECT cid FROM cards WHERE parent=?", (todo.pop(),))]
                for k in kids:
                    if k not in out and k != cid:
                        out.append(k)
                        todo.append(k)
        return out

    def search(self, terms: list[str], limit: int = 25) -> list[dict]:
        terms = [t.replace('"', "") for t in terms if t]
        if not terms:
            return []
        q = " OR ".join(f'"{t}"' for t in terms)
        with self.s._lock:
            cids = [r[0] for r in self._db.execute(
                "SELECT cid FROM cards_fts WHERE cards_fts MATCH ? ORDER BY bm25(cards_fts) LIMIT ?",
                (q, limit)).fetchall()]
        return [c for c in (self.get(x) for x in cids) if c]

    def count(self) -> int:
        with self.s._lock:
            return self._db.execute("SELECT COUNT(*) FROM cards").fetchone()[0]

    # ---- forget ------------------------------------------------------------------------------
    def family_notes(self, note_ids: list[str]) -> list[str]:
        """Notes to delete along with `note_ids` on a FORGET: every note behind any version of a card that
        has a version from these notes, and behind the cards below it (repeated until nothing new).
        A plain cancel never calls this: it never deletes notes."""
        have, todo = set(note_ids), list(note_ids)
        with self.s._lock:
            while todo:
                nid = todo.pop()
                cids = {r[0] for r in self._db.execute("SELECT DISTINCT cid FROM card_versions WHERE source=?", (nid,))}
                for c in list(cids):
                    cids.update(self.descendants(c))
                for c in cids:
                    for (src,) in self._db.execute("SELECT DISTINCT source FROM card_versions WHERE cid=?", (c,)):
                        if src not in have:
                            have.add(src)
                            todo.append(src)
        return sorted(have - set(note_ids))


    def delete_by_sources(self, note_ids: list[str]) -> list[str]:
        """Delete every card that has a version from one of these notes (whole card, deleting more rather
        than less) plus the cards below it. The caller compacts the file afterwards."""
        if not note_ids:
            return []
        with self.s._lock:
            doomed: set[str] = set()
            for nid in note_ids:
                doomed.update(r[0] for r in self._db.execute(
                    "SELECT DISTINCT cid FROM card_versions WHERE source=?", (nid,)))
            for c in list(doomed):
                doomed.update(self.descendants(c))
            for c in doomed:
                self._db.execute("DELETE FROM card_versions WHERE cid=?", (c,))
                self._db.execute("DELETE FROM cards WHERE cid=?", (c,))
                self._db.execute("DELETE FROM cards_fts WHERE cid=?", (c,))
            return sorted(doomed)


# ---- showing cards ---------------------------------------------------------------------------------
def _same_tz(a: datetime, b: datetime) -> tuple[datetime, datetime]:
    if a.tzinfo is None and b.tzinfo is not None:
        a = a.replace(tzinfo=b.tzinfo)
    elif a.tzinfo is not None and b.tzinfo is None:
        b = b.replace(tzinfo=a.tzinfo)
    return a, b


def rel_days(when: str, now: str) -> str:
    """'today', 'in 3 days', '2 days ago': calendar-day difference computed by CODE, so the model never has to
    do date arithmetic."""
    a, b = parse_ts(when), parse_ts(now)
    if a is None or b is None:
        return ""
    if a.tzinfo is not None and b.tzinfo is not None:
        a = a.astimezone(b.tzinfo)
    d = (a.date() - b.date()).days
    return "today" if d == 0 else (f"in {d} day{'s' if d != 1 else ''}" if d > 0 else f"{-d} day{'s' if d != -1 else ''} ago")


def card_line(card: dict, now: str, quote: bool = True, history: bool = True, sources: bool = False,
              redact=None) -> str:
    """One compact line for a prompt. `redact(text, ts)` hides forgotten terms (forget hook)."""
    red = redact or (lambda t, ts=None: t)
    vs = card["versions"]
    cur = current(vs, now)
    newest = max(vs, key=lambda v: v["v"])
    ts = cur["said_at"]
    s = f'[{card["cid"]}] {card["type"]} | {card["subject"]}: {card["key"]} = {red(cur["value"], ts)}'
    if cur["start"]:
        s += f' | when {cur["start"]}' + (f' to {cur["end"]}' if cur["end"] else "")
        rel = rel_days(cur["start"], now)
        s += f" ({rel})" if rel else ""
    elif cur["end"] and card["type"] == "todo":
        rel = rel_days(cur["end"], now)
        s += f' | due {cur["end"]}' + (f" ({rel})" if rel else "")
    if cur["rec"]:
        s += f' | repeats {cur["rec"]}'
    s += f' | {cur["status"]}'
    if newest["v"] != cur["v"]:
        s += f' | pending change from {newest["effective_from"]}: {red(newest["value"], newest["said_at"])}'
    who = cur["said_by"] if cur["attribution"] in ("user", "assistant") else f'{cur["said_by"]} ({cur["attribution"]})'
    s += f' | said by {who}'
    older = [v for v in vs if v["v"] < cur["v"]]
    if history and older:
        s += f' | was: {red(older[-1]["value"], older[-1]["said_at"])}'
    if quote:
        s += f' | "{red(cur["quote"][:80], ts)}"'
    s += f' | imp {cur["imp"]}'
    if sources:
        s += " | src " + ",".join(sorted({v["source"] for v in vs}))
    return s


def upcoming(cards: list[dict], now: str, days: int = 14, limit: int = 8) -> list[dict]:
    """Active plans and to-dos coming up (dated within `days`, or undated to-dos), soonest first, then the
    active cards of importance 3. Importance (1-3) ranks them."""
    n = parse_ts(now)
    picked: list[tuple[tuple, dict]] = []
    for c in cards:
        cur = current(c["versions"], now)
        if cur["status"] != "active":
            continue
        d = parse_ts(cur["start"]) if cur["start"] else None
        due = parse_ts(cur["end"]) if (d is None and c["type"] == "todo" and cur["end"]) else None   # a to-do's due date
        d = d or due
        if c["type"] in MULTI:
            if d is None:
                if c["type"] == "todo":
                    picked.append(((1, "", -cur["imp"]), c))
            elif n is not None:
                a, b = _same_tz(d, n)
                back = timedelta(days=7) if due is not None else timedelta(days=1)       # overdue to-dos stay visible
                if b - back <= a <= b + timedelta(days=days):
                    picked.append(((0, a.isoformat(), -cur["imp"]), c))
        elif cur["imp"] >= 3 and c["type"] != "rule":
            picked.append(((2, "", -cur["imp"]), c))
    picked.sort(key=lambda x: x[0])
    return [c for _, c in picked[:limit]]


DEFAULT_SPAN = timedelta(hours=1)      # a plan with a start but no end is assumed to last this long
TRAVEL_LEAD = timedelta(hours=2)       # a travel plan with no end blocks from this long before the start...


_DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
_REC = re.compile(r"^\s*(daily|weekly|weekdays|weekends)?\s*([a-z,\s]*?)\s*(\d{1,2}):(\d{2})(?:\s*-\s*(\d{1,2}):(\d{2}))?\s*$", re.I)


def expand_rec(rec: str, now: str, days: int = 14) -> list[tuple[datetime, datetime]]:
    """Occurrences (start, end) of a routine like 'weekly tue,thu 07:15' or 'daily 06:30-07:30' in [now-1d, now+days].
    Unparseable text gives []. Default length 1 hour."""
    m, n = _REC.match(str(rec or "")), parse_ts(now)
    if not m or n is None:
        return []
    kind = (m.group(1) or "").lower()
    names = [d for d in re.split(r"[,\s]+", m.group(2).lower()) if d]
    wd = {_DAYS[d[:3]] for d in names if d[:3] in _DAYS}
    if kind == "weekdays":
        wd = {0, 1, 2, 3, 4}
    elif kind == "weekends":
        wd = {5, 6}
    elif kind == "daily":
        wd = set(range(7))
    if not wd:
        return []
    h, mi = int(m.group(3)), int(m.group(4))
    if h > 23 or mi > 59:
        return []
    dur = timedelta(hours=1)
    if m.group(5):
        eh, em = int(m.group(5)), int(m.group(6))
        dur = (datetime(2000, 1, 1, eh, em) - datetime(2000, 1, 1, h, mi)) % timedelta(days=1) or dur
    out = []
    for i in range(-1, days + 1):
        d = (n + timedelta(days=i)).replace(hour=h, minute=mi, second=0, microsecond=0)
        if d.weekday() in wd:
            out.append((d, d + dur))
    return out


def busy_windows(cards: list[dict], now: str, days: int = 14) -> list[tuple[datetime, datetime, dict]]:
    """Known commitments: every active plan with a start time, as (start, end, card). The calendar does not
    know about a flight or a dinner the user only mentioned in chat; this is how the gate learns it."""
    out = []
    for c in cards:
        if c["type"] != "plan":
            continue
        cur = current(c["versions"], now)
        if cur["status"] == "active" and cur["rec"]:                  # a routine: one window per occurrence
            out += [(a, b, c) for a, b in expand_rec(cur["rec"], now, days)]
            if not cur["start"]:
                continue
        if cur["status"] != "active" or not cur["start"]:
            continue
        s = parse_ts(cur["start"])
        if s is None or (len(cur["start"]) <= 10 and cur["end"] == ""):
            continue                                    # a date with no time of day is not a time window
        e = parse_ts(cur["end"]) if cur["end"] else None
        if (e is None or e <= s) and cur["cat"] == "travel":
            e = s.replace(hour=23, minute=59, second=59)                  # ...until the end of that day
            s = s - TRAVEL_LEAD
        elif e is None or e <= s:
            e = s + DEFAULT_SPAN
        elif cur["cat"] != "travel" and (e - s > timedelta(hours=14)
                                         or (s.hour, s.minute) == (0, 0)):
            continue                                    # a date range or midnight-to-midnight block is not a time-of-day clash
        out.append((s, e, c))
    return out


def active_rules(cards: list[dict], now: str) -> list[dict]:
    """Rule cards that are in force (a cancelled rule is off)."""
    return [c for c in cards if c["type"] == "rule" and current(c["versions"], now)["status"] == "active"]


def cancelled_for(cards_store, terms: list[str], now: str, limit: int = 6) -> list[dict]:
    """Plans and to-dos that were cancelled or are done and match `terms`: shown to the agent so it never acts on them."""
    out = []
    for c in cards_store.search(terms, 25):
        if c["type"] in MULTI and current(c["versions"], now)["status"] in ("cancelled", "done"):
            out.append(c)
    return out[:limit]


def open_line(card: dict, now: str) -> str:
    """A compact one-line view of an open commitment (about 25 tokens)."""
    cur = current(card["versions"], now)
    srcs = sorted({v["source"] for v in card["versions"]})
    s = f'[{card["cid"]}] {card["type"]} | {card["subject"]}: {card["key"]}'
    if cur["value"] and cur["value"].lower() != card["key"]:
        s += f' = {cur["value"][:60]}'
    when = cur["start"] or cur["end"]
    if when:
        rel = rel_days(when, now)
        s += f' | {"when" if cur["start"] else "due"} {when[:16]}' + (f" ({rel})" if rel else "")
    s += f' | imp {cur["imp"]}'
    if len(srcs) > 1:
        s += f" | mentioned in {len(srcs)} messages"
    return s + " | src " + ",".join(srcs[-2:])


def open_loops(cards: list[dict], now: str, exclude: set[str] = frozenset(), limit: int = 25) -> list[dict]:
    """EVERY still-open to-do and plan (any date, any source, including what the user owes themselves): dated
    ones soonest first (overdue first), then undated by importance. Closed only by explicit evidence (done/cancelled)."""
    picked = []
    for c in cards:
        if c["type"] not in MULTI or c["cid"] in exclude:
            continue
        cur = current(c["versions"], now)
        if cur["status"] != "active":
            continue
        d = parse_ts(cur["start"] or cur["end"] or "")
        picked.append(((0, d.isoformat()) if d else (1, ""), -cur["imp"], c))
    picked.sort(key=lambda x: (x[0], x[1]))
    return [c for _, _, c in picked[:limit]]
