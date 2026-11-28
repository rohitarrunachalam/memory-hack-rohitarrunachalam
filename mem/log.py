"""Logging that cannot carry note or message text: ids, counts and error types only.

Anything else is replaced with "?". Callers should still never pass text; this is the net.
"""
from __future__ import annotations

import re
import sys

_ID = re.compile(r"^[A-Za-z0-9_.:\-]{1,40}$")
_STR_KEYS = {"id", "err", "kind", "phase", "status"}   # the only keys allowed to carry a string


def log(event: str, **fields) -> None:
    parts = [event if _ID.match(event or "") else "?"]
    for k, v in fields.items():
        if isinstance(v, (bool, int, float)):
            s = str(v)
        elif k in _STR_KEYS and isinstance(v, str) and _ID.match(v):
            s = v
        else:
            s = "?"
        parts.append(f"{k}={s}")
    print(" ".join(parts), file=sys.stderr, flush=True)
