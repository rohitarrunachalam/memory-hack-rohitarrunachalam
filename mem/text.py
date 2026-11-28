"""Shared text helpers: stopwords, query terms, and ONE normaliser used both when fingerprints are
stored and when text is matched against them (so "offers" matches "offer")."""
from __future__ import annotations

import re

STOP = frozenset("""a about above after again all also am an and any anything are as at be been before being
but by can could did do does doing down for from had has have having he her here hers him his how i if in into
is it its me more most my mine no nor not of off on once only or our ours out over own same she should so some
something such than that the their theirs them then there these they this those through to too under until up
very was we were what whats when where which while who whom whose why will with would you your yours tell
show give know remember""".split())

MONTHS_DAYS = frozenset("""january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday""".split())

_WORD = re.compile(r"[^\W_]+")


def norm_word(w: str) -> str:
    """Lowercase + light suffix stripping. Deterministic; only has to agree with itself."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("sses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf in ("ing", "ed"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokens(text: str) -> list[tuple[str, int, int]]:
    """(normalised word, start, end) for every word in the text."""
    return [(norm_word(m.group()), m.start(), m.end()) for m in _WORD.finditer(text)]


def query_terms(question: str) -> list[str]:
    seen, out = set(), []
    for w in _WORD.findall(question.lower()):
        if len(w) >= 2 and w not in STOP and w not in seen:
            seen.add(w)
            out.append(w)
    return out[:20]
