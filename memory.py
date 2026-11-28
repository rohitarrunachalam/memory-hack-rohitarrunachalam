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
from mem.db import Store
from mem.forget import ForgetGuard, forget_request
from mem.llm import LLM
from mem.log import log
from mem.notes import render_text



class MemorySystem:
    def __init__(self) -> None:
        self.llm = LLM()
        try:
            self.store = Store()
        except Exception as e:                      # never let startup text escape
            log("init_error", err=type(e).__name__)
            raise RuntimeError("init failed") from None
        self.guard = ForgetGuard(self.store)    # forget hooks; no-ops until forget is built

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        try:
            self.store.reset()
            log("reset")
        except Exception as e:
            log("reset_error", err=type(e).__name__)

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Store it first; always return normally."""
        mid = "?"
        try:
            mid = str(message.get("id") or "?")
            new = self.store.add_note(message)
            log("stored", id=mid, new=new)
            if new:
                request = forget_request(message)            # only a user chat turn can ask to forget
                if request:
                    self.guard.forget(message, request, self.llm)
                else:
                    self.guard.count_hits(render_text(message))
        except Exception as e:
            log("message_error", id=mid, err=type(e).__name__)

    def answer(self, question: str) -> dict:
        try:
            return answer_question(str(question), self.store, self.llm, self.guard)
        except Exception as e:
            log("answer_error", err=type(e).__name__)
            return {"answer": ABSTAIN, "evidence": [], "trace": []}

    def act(self, request: str, world: dict) -> dict:
        try:
            return run_job(str(request), world or {}, self.store, self.llm, self.guard)
        except Exception as e:
            log("act_error", err=type(e).__name__)
            return {"reply": SAFE_REPLY, "trace": []}
