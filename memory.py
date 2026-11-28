"""The memory system served by server.py.

Thin version: /message stores every message word for word (raw notes + FTS5);
/answer = BM25 over the raw notes + one model call (mem/answer.py); forget on notes (mem/forget.py);
/act = plan + tool loop behind a write gate (mem/agent.py, mem/gate.py). Every endpoint always returns a valid shape and
nothing here ever logs message text - only ids, counts and error types (see mem/log.py).
Model calls go through mem/llm.py (OPENAI_BASE_URL / OPENAI_API_KEY / MODEL).
"""
from __future__ import annotations

from mem.agent import SAFE_REPLY, run_job
from mem.answer import ABSTAIN, answer_question
from mem.cards import CardStore, active_rules, card_line, current, open_line, open_loops, upcoming
from mem.db import Store
from mem.extract import Extractor
from mem.forget import ForgetGuard, forget_request, user_text
from mem.llm import RequestBudget
from mem.llm import LLM
from mem.log import log
from mem.notes import render_text
from mem.retrieval import Retriever
from mem.vectors import VectorIndex
from mem.structured import StateStore, state_line
from mem.timeguard import DEADLINES, Deadline, RunClock



class MemorySystem:
    def __init__(self) -> None:
        self.llm = LLM()
        self.clock = RunClock()                  # fast mode starts ~22 min after /reset
        try:
            self.store = Store()
        except Exception as e:                      # never let startup text escape
            log("init_error", err=type(e).__name__)
            raise RuntimeError("init failed") from None
        self.vindex = VectorIndex(self.store)          # one shared index: embeddings of notes and cards
        self.guard = ForgetGuard(self.store, self.vindex)
        self.cards = CardStore(self.store)
        self.state = StateStore(self.store)
        self.retriever = Retriever(self.store, self.cards, self.vindex)
        self.extractor = Extractor(self.store, self.cards, lambda: self.llm)

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        try:
            self.store.reset()
            self.clock.reset()
            log("reset")
        except Exception as e:
            log("reset_error", err=type(e).__name__)

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Store it first; always return normally."""
        mid = "?"
        try:
            mid = str(message.get("id") or "?")
            request = forget_request(message)                # only a user chat turn can ask to forget
            # after a forget: a retold fact is kept as new information, anyone else's mention is
            # redacted before it is stored (a forget request itself is stored as is, then redacted)
            to_store = message if request else self.guard.prepare(message)
            new = self.store.add_note(to_store)
            log("stored", id=mid, new=new)
            if new:
                try:
                    self.retriever.index_note(str(to_store.get("id")), render_text(to_store))
                except Exception as e:
                    log("index_error", id=mid, err=type(e).__name__)
                try:
                    self.state.apply(to_store)               # calendar / tickets / reminders: code only, no model
                except Exception as e:
                    log("state_error", id=mid, err=type(e).__name__)
                dl, budget = Deadline(DEADLINES["message"]), RequestBudget.for_message()   # <= 2 calls, 10K tokens
                if request:                                  # looks like a forget request: try the forget first
                    if not self.guard.forget(message, request, self.llm, dl, budget):
                        self.extractor.run(to_store, budget, dl, self.clock.fast())    # nothing to forget: an ordinary message
                elif self.extractor.run(to_store, budget, dl, self.clock.fast()):    # the extraction call itself flagged a forget
                    words = user_text(message)
                    if words.strip():
                        self.guard.forget(message, words, self.llm, dl, budget)
        except Exception as e:
            log("message_error", id=mid, err=type(e).__name__)

    def inspect(self) -> dict:
        """Read-only view of what is remembered, for the demo console (GET /memory). Everything passes through the
        forget redaction; raw notes, forgotten terms and fingerprints are never shown (only their counts)."""
        try:
            now, red = self.store.now(), self.guard.redact
            allc = self.cards.all()
            ups = upcoming(allc, now)
            cards = []
            for c in allc[-300:]:
                cur = current(c["versions"], now)
                cards.append({"cid": c["cid"], "type": c["type"], "subject": red(c["subject"], cur["said_at"]),
                              "key": red(c["key"], cur["said_at"]), "value": red(cur["value"], cur["said_at"]),
                              "status": cur["status"], "said_by": cur["said_by"], "attribution": cur["attribution"],
                              "imp": cur["imp"], "start": cur["start"], "versions": len(c["versions"]),
                              "sources": sorted({v["source"] for v in c["versions"]})[-3:]})
            return {
                "now": now,
                "counts": {t: self.store.table_count(t) for t in ("notes", "cards", "state", "tombstones", "fingerprints")},
                "open_loops": [red(open_line(c, now), None) for c in open_loops(allc, now, exclude={c["cid"] for c in ups})],
                "upcoming": [card_line(c, now, quote=False, history=True, redact=red) for c in ups],
                "rules": [card_line(c, now, quote=False, history=False, redact=red) for c in active_rules(allc, now)],
                "state": [state_line(r, red, now) for r in self.state.all()][:60],
                "cards": cards,
            }
        except Exception as e:
            log("inspect_error", err=type(e).__name__)
            return {"error": type(e).__name__, "now": "", "counts": {}, "open_loops": [], "upcoming": [],
                    "rules": [], "state": [], "cards": []}

    def answer(self, question: str) -> dict:
        try:
            return answer_question(str(question), self.store, self.llm, self.guard,
                                   Deadline(DEADLINES["answer"]), self.cards, self.state, self.retriever)
        except Exception as e:
            log("answer_error", err=type(e).__name__)
            return {"answer": ABSTAIN, "evidence": [], "trace": []}

    def act(self, request: str, world: dict) -> dict:
        try:
            return run_job(str(request), world or {}, self.store, self.llm, self.guard,
                           fast=self.clock.fast(), deadline=Deadline(DEADLINES["job"]), cards=self.cards)
        except Exception as e:
            log("act_error", err=type(e).__name__)
            return {"reply": SAFE_REPLY, "trace": []}
