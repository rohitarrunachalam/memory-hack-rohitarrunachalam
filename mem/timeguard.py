"""Run-wide timer (fast mode) and per-endpoint deadlines.

Fast mode starts about 22 minutes after /reset (the whole run has 30): jobs then skip the model review
and rely on the code checks alone (writes are NOT blocked), and messages skip the reconcile step.
Endpoint deadlines: message 25 s, answer 20 s, job 60 s (the limits are 30 s, 30 s and 90 s).
"""
from __future__ import annotations

import time

from . import config

FAST_AFTER_S = 22 * 60
DEADLINES = {"message": 25.0, "answer": 20.0, "job": 60.0}


class RunClock:
    def __init__(self, now=time.monotonic):
        self._now = now
        self.t0 = now()

    def reset(self) -> None:
        self.t0 = self._now()

    def elapsed(self) -> float:
        return self._now() - self.t0

    def fast(self) -> bool:
        return self.elapsed() >= FAST_AFTER_S


class Deadline:
    def __init__(self, seconds: float, now=time.monotonic):
        self._now = now
        self.end = now() + seconds

    def remaining(self) -> float:
        return self.end - self._now()

    def expired(self, margin: float = 3.0) -> bool:
        """True when too little time is left to start another model call."""
        return self.remaining() < margin

    def timeout(self) -> float:
        """Timeout for the next model call: the usual cap, or what is left."""
        return max(1.0, min(config.TIMEOUT_S, self.remaining()))
