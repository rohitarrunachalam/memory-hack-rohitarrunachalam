"""Forget hooks (docs/design.md, hard rule 1). ALL NO-OPS FOR NOW.

The answer path (and later /act and /message) already call these at the right places, so forget
can be built here without touching their code:

  touches_forgotten(text) -> reply | None   at the START of /answer and /act: tombstone check.
                                            Returns a direct reply (no model call) if the text
                                            touches a forgotten topic.
  redact(text) -> text                      fingerprints, on the way IN: every note, tool result
                                            or prompt piece goes through it before the model sees it.
  leaks(text) -> bool                       fingerprints, on the way OUT: answer, evidence snippets,
                                            trace, replies, tool arguments. True = block it.
"""
from __future__ import annotations


class ForgetGuard:
    def __init__(self, store=None):
        self.store = store

    def touches_forgotten(self, text: str) -> str | None:
        return None

    def redact(self, text: str) -> str:
        return text

    def leaks(self, text: str) -> bool:
        return False
