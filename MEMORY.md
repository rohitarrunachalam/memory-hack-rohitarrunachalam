# MEMORY.md

Runtime model: `deepseek/deepseek-v4.1-flash` through `OPENAI_BASE_URL` only. Libraries: Python stdlib, SQLite (FTS5), `numpy`, and `fastembed` with the MiniLM model (baked into the image at build time, run offline).

## 1. What I store, and what I throw away
- **Raw notes**: every message word for word (id, timestamp, source), written before any model call. They are the evidence layer and the safety net.
- **Cards**: short typed facts (fact, preference, rule, progress, relationship, plan, todo) that one model call per message proposes. Code checks each one: the quote must be found in the source note, and code (not the model) sets who said it. Rules, preferences and relationships are kept only from the user's own words. Pasted or other people's text becomes a `claim` and cannot change or cancel anything.
- **Code-derived things (a model never guesses these)**: calendar events, tickets and reminders with a change log, built from app events (only structured fields, never descriptions or comments); busy windows come from plan cards; rules are parsed into code checks (quiet hours, never contact, always cc); tombstones and fingerprints.
- **Skipped**: assistant echo events skip extraction; a forget request skips extraction; noise with no extractable fact stays as a raw note only. A long message is split into head and tail parts (two calls), so a P.S. at the end is not lost.

## 2. How it is stored
SQLite, one file. Tables: `notes` + `notes_fts` (FTS5, porter), `cards` (stable row: type, key, subject, family, parent, object id) + append-only `card_versions` + `cards_fts`, `tombstones`, `fingerprints`, `meta` (per-run salt). `secure_delete` on, rollback journal (no WAL). `state` + `state_fts` for events, tasks and reminders; `vectors` for embeddings of notes and cards. Retrieval is BM25 UNION vectors (MiniLM, cosine >= 0.30), interleaved and re-checked against the store.

## 3. What happens at recall time
Context order: exact calendar/ticket/reminder state, upcoming plans/todos, matching cards, then raw-note snippets (BM25 + vectors) to fill the rest, inside a 4,000-token call (about 3,300 for notes, 1,400 for cards). One answer call. Code then checks that every cited id was in the context and that nothing forgotten leaks. If nothing valid is cited, or the question touches a forgotten topic, the answer is an abstention ("I don't know"). A cited card id stands for its source messages. There is no score threshold.

## 4. How a fact changes
Cards are never overwritten; a change adds a version. Single-valued types (fact, preference, rule, progress, relationship): same subject + key replaces the value as a new version. Multi-valued types (plan, todo) change only by update, cancel or done. Each version has `effective_from`, separate from when it was said; a future `effective_from` keeps the old version current until then. A cancel cascades to cards below it (by parent link); cancelling a rule turns it off. Matching order: the model's candidate id, then type + key + subject, then log and do not add a duplicate. The same object id (event, ticket, thread, doc) always means the same card. The exact quote and source note are kept with every version, so a summary cannot drift from what was said.

## 5. What a delete removes
Matching notes, the cards with a version from those notes and the cards below them (and their notes), their FTS rows, then `VACUUM`. It stores salted-hash fingerprints (fresh salt at `/reset`; never plaintext) and one tombstone with a neutral label. The forget request itself is kept, redacted. Fingerprints are checked on prompts, tool results and outputs. If the user states the fact again in their own chat words, it counts as new (marked retold). Anyone else mentioning it later (people, apps, assistant) is redacted before storing. If the confirm call fails, a code-only fallback searches earlier notes and deletes the top matches, deliberately over-deleting. Forget is note-level: a mixed note goes whole.

## 6. The agent
`/act`: a brief from memory (rules, busy windows, decisions), a plan call, then a tool loop of up to 8 steps. Reads pass through. Every write passes a code gate: leak check (forgotten data), calendar clash against the calendar and against plan cards as busy windows, and parsed rules (quiet hours defer to 09:00, never contact, always cc). Message-type writes get one batched model review per step, at most 2 reviews per job; after that only code checks. A failed review blocks its writes. After about 22 minutes (fast mode) reviews are skipped and the code checks alone run. Cancelled plans and rules switched off are not acted on. A request on a forgotten topic is refused by code.

## 7. Cost
About 1 model call per message, 0.9 per answer, about 4.5 per job. The 43-message practice run cost under $0.02. Kept low by one extraction call per message, one answer call, code doing search/packing/checks, and trimmed tool results.

## 8. Tools I coded with
Claude Code with claude-sonnet-5-5 (allowed model), plus Claude Sonnet subagents. Sessions are in `prompt_history/`.

## 9. With another day
- A reconcile call for an unmatched update/cancel is not built; a cheap code match runs first, otherwise it is logged. Key drift on single-valued cards relies on the candidate id.
- Recurring plans (`rec`) are stored and shown but not used for busy windows. A plan with a start and no end is assumed to last 1 hour (travel: 2 hours before until the end of the day) - a guess.
- Injection defence: attribution comes from where a quote sits and a paste splitter uses heuristics (headers, "Forwarded", "On ... wrote:", `---`, `>` lines); a paste the heuristics miss inside a user turn is the weak spot. Rules beyond quiet hours / never contact / always cc stay text for the review model.
- Forget is note-level (a mixed note goes whole) and the code-only fallback over-deletes on purpose. Fast mode (after about 22 minutes) skips the model review; the parsed rules and code checks still apply.
- Tested on the kit's practice persona and on two synthetic personas written for this project (one used for development, one held out and run once); a larger and more varied test set would find more.
