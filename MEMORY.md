# MEMORY.md

Runtime model: `deepseek/deepseek-v4.1-flash` through `OPENAI_BASE_URL` only (no other provider). Libraries: Python stdlib, SQLite (FTS5), `numpy`, and `fastembed` with MiniLM (baked into the image at build time, runs offline).

## 1. What I store, and what I throw away
- **Raw notes**: every message word for word (id, timestamp, source), written before any model call. They are the evidence layer and the safety net.
- **Cards**: short typed facts (fact, preference, rule, progress, relationship, plan, todo) that one extraction call per message proposes. Code checks each one: the quote must be found in the source message, and code (not the model) sets who said it. Rules, preferences and relationships are kept only from the user's own words; pasted or other people's text becomes a `claim` and cannot change or cancel anything. A routine is a plan with a `rec` schedule; a dated outcome of a routine is a `progress` card so it can be counted.
- **Code-derived (a model never guesses these)**: calendar events, tickets, reminders and people records with a change log, built from app events (only structured fields, never descriptions or comments); busy windows from plans, travel and routines; rules parsed into code checks (quiet hours, never contact, always cc); tombstones and fingerprints; day offsets such as "in 3 days".
- **Skipped**: assistant echo events skip extraction; noise with no extractable fact stays a raw note only. A long message is split into head and tail parts, and a message of 500+ tokens gets a second, tail-only look for late changes (a P.S., a moved deadline).

## 2. How it is stored
SQLite, one file, `secure_delete` on, rollback journal. Tables: `notes` + `notes_fts` (FTS5, porter); `cards` (stable identity: type, key, subject, family, parent, object id) + append-only `card_versions` + `cards_fts`; `state` + `state_fts` (events, tasks, reminders, people); `vectors` (MiniLM embeddings of notes and cards); `tombstones`, `fingerprints`, `meta` (per-run salt). Retrieval is BM25 UNION vectors (cosine >= 0.30), interleaved, and every hit is re-checked against the store.

## 3. What happens at recall time
Context order: exact state records, upcoming plans/to-dos, matching cards, then raw-note snippets, inside a 4,000-token call. Long notes are clipped keeping head, tail and the sentences that match the question. A PEOPLE line separates people who share a first name. One answer call. Code then checks that every cited id was in the context (a cited card id stands for its source messages) and that nothing forgotten leaks; if nothing valid is cited, or the question touches a forgotten topic, the answer is an abstention. There is no score threshold.

## 4. How a fact changes
Cards are never overwritten; a change adds a version with the exact quote and source. Single-valued types (fact, preference, rule, progress, relationship): same subject + key replaces the value. Multi-valued types (plan, todo): update, cancel or done only. `effective_from` is separate from when it was said, so a future change keeps the old version current until then. A cancel cascades to the cards below it; cancelling a rule turns it off. Matching order: the same object id (events, tickets, reminders only), the model's candidate id, type + key + subject, a cheap code match (exactly one active card of that subject sharing most key words), then ONE reconcile call; a miss is logged, never turned into a duplicate.

## 5. What a delete removes
The matching notes, the cards with a version from them and the cards below them (and their notes), state objects and vectors from those notes, all FTS rows in all three indexes, then `VACUUM`. It keeps salted-hash fingerprints (fresh salt at `/reset`, never plaintext), one tombstone with a neutral label, and the forget request itself, redacted. Fingerprints are checked on prompts, tool results and outputs. If the user states the fact again in their own words it is new information (marked retold, and the topic words of that forget unlock); anyone else mentioning it later is redacted before storing. Withdrawing a rule or plan is not an erase. A name found in many kept notes is not fingerprinted. If the confirm call fails, a code-only fallback searches earlier notes and deliberately over-deletes. Forget is note-level: a mixed note goes whole.

## 6. The agent
`/act`: refuse if the request touches a forgotten topic; a brief (standing rules, cancelled or done plans, known commitments including routines and trips, relevant notes); a plan call; a tool loop of up to 8 steps. Every write passes a code gate: leak check; a block on messages about a cancelled plan; calendar clash against the calendar and against plan, travel and routine windows; "decline, don't cancel" for someone else's meeting; parsed rules (quiet hours defer a Slack message to 09:00, never contact, always cc). Message-type writes then get one batched model review per step, at most 2 per job; after that, and in fast mode (after about 22 minutes), only the code checks run. The final reply never claims nothing changed after a successful write.

## 7. Cost
About 1 model call per message (about 1.2 with the tail pass), 0.9 per answer, about 4.9 per job. The practice run costs under $0.02; a 175-message synthetic run costs about $0.12 per full pass. Kept low by one extraction call per message, one answer call, and code doing search, packing, clipping and checks.

## 8. Tools I coded with
Claude Code with claude-sonnet-5-5 (allowed model), plus Claude Sonnet subagents for synthetic test data, read-only failure diagnosis, a vectors module and documentation. The design and every decision are mine (`docs/design.md`); sessions are in `prompt_history/`.

## 9. With another day, and what is weak
- **Measured (LLM judge)**: practice persona 99.6 earlier, 93.4 on the final code (3 votes; one answer attributed another person's allergy to the user). Synthetic dev persona (175 messages, 46 questions, 23 jobs): 71.2 on the first run, 84.9 after the first round of fixes, 81.8 on the final code (1 vote; the differences between runs are partly model variance). **Held-out synthetic persona, run once on the final code: 81.6** (questions 88.2, actions 71.7; 1 hallucinated answer, 1 harmful action).
- **Biggest known weakness (forgetting)**: the fingerprints catch exact terms only. When someone ELSE later repeats a forgotten fact in different words (a relative's message, an email in the inbox), it can get through; both the held-out hallucination and the held-out harmful action, and one dev-set hallucination, were this. A semantic match against what was forgotten is the next thing to build.
- Weak: key drift on single-valued cards (the candidate id and the reconcile call mitigate it); counting still depends on the model over what was retrieved; a paste inside a user turn that the paste heuristics miss is the injection weak spot; rules beyond quiet hours / never contact / always cc stay text for the review model; a plan with a start and no end is assumed to last 1 hour (a guess); fast mode skips the model review.
- Not built: a model-free noise filter; recomputing derived facts that are not linked by a parent.
