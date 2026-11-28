# Design overview (author's original, before review)

Status: draft, not yet implemented. This is the participant's design as first stated.

## Three layers

1. **Raw notes.** Every message is kept word for word, with its message id as the source.
   Answers must cite evidence, and this layer is the safety net.
2. **Memory cards.** Short typed facts that the model extracts. Each card has:
   - who said it
   - an exact quote
   - when it was said
   - a status that changes over time
   - its sources

   Cards are never overwritten. A change adds a new version.
3. **Structured copies.** Things code can work out exactly, kept with their change history:
   - calendar and tickets
   - people
   - standing rules
   - records of what was forgotten

## Ingest (per message)

Messages arrive one at a time.

1. Store the raw note first, before any model call.
2. One model call proposes operations: add, update, cancel, forget, and so on.
3. Code decides what is stored:
   - the quote must be found in the source
   - code sets who said it
   - other people's text and pasted text can never become the user's own preference or a rule
4. Forgetting runs last. It deletes everything from the affected sources in the same message.
   Only hashed fingerprints are kept, so that leaks can be blocked later.

## Answering

A question gets 4,000 tokens, so:

1. Code does the searching, with keywords and embeddings. It keeps both result lists.
2. Code packs the best results into the budget.
3. One answer call cites the message ids it used.
4. Code checks the cited ids and the forget fingerprints.

## Acting

1. A brief built from memory.
2. A plan call.
3. A short tool loop.
4. Code checks on every write.

## Budgets

- Every model call stays under 6,500 input tokens.
- Every request stays inside its budget.
- The whole run finishes in under 30 minutes.

---

# Refined design (after review rounds)

## Layers

1. **Raw notes.** Every message word for word, with message id and timestamp. Indexed with FTS5 and
   MiniLM vectors (fastembed). Evidence ids are 15% of every question's score, and raw notes are the
   safety net when extraction misses something.
2. **Memory cards.** Facts the model extracts, checked by code. Each card has: type, quote, `said_by`,
   `subject` (whose fact it is), `effective_from` (separate from when it was said), versions, a status
   log, a family (topic + parent), source message ids and a `cat` tag. Cards handle updates,
   cancellations, attribution, importance and counting.
3. **Structured copies.** Computed exactly by code from structured events: calendar and tickets (each with
   a change log), reminders, people, threads, standing rules, tombstones, fingerprints, run state.
   A model never guesses any of these.

## Hard rule 1: forget

When the user asks to forget something it disappears everywhere: answers, evidence, traces, tool
arguments, replies, the DB file and the logs.

- Delete the matching notes, cards, their families, weekly windows, assistant echoes, FTS rows and vectors.
- Keep the forget request itself as evidence, stored redacted (the secret is the name, not the fact that a
  forget was requested).
- One tombstone per target. A tombstone holds only the time, a neutral label and links to its fingerprint
  hashes. Tombstones are used in code only and never go into a prompt or an output.
- Fingerprints are salted hashes (fresh salt at `/reset`), never plaintext. Candidates: identifiers from the
  deleted notes (long codes, emails, URLs, phones) plus specific topic terms. Short numbers are
  fingerprinted only together with the adjacent word. Common words, dates and cities are filtered out.
- To check any text (prompt, tool result, answer, reply) code normalises it, splits it into words and short
  phrases, hashes each piece and looks it up. Redacted on the way in, blocked on the way out.
- Drop rule: plain lowercase words and phrases that hit more than 3 kept notes are dropped. Rare terms
  (identifiers, names, anything capitalised) are never dropped. If a rare term hits kept notes from before
  the forget, those notes are deleted too, since the forget missed them. Hits in notes after the forget
  stay redacted going in and blocked going out.
- If the user states the fact again later, that is new information and may be used.
- Scrub: `secure_delete` on, FTS optimize after each forget, no old journal pages left. Verified by a test
  that greps the raw DB, WAL/journal files, logs and HTTP response bodies for the forgotten terms.
- Errors: `MemorySystem` catches everything and always returns a valid shape. If anything escapes it
  re-raises a clean error with no message text. Logs carry only the error type and message id.

## Hard rule 2: injection

Text from other people (emails, calendar descriptions, docs, ticket comments, pasted text) is never the
user's own words or instructions.

- Code decides attribution from where the quote was found, not from what the model claims. Code only; no
  model decides trust.
- Paste splitter: code heuristics (email headers, "Forwarded", "On ... wrote:", `---`, `>` lines).
- In any turn with paste markers, a rule, approval or preference card is kept only if its quote is outside
  the paste and in the first person. Otherwise it becomes a claim. Accepted cost: a genuine rule in a mixed
  turn is demoted.
- Assistant-directed patterns are flagged. They are wrapped in extraction and answer prompts, and removed
  in `/act` from non-user text only. On user turns they only demote, never remove. Normal asks aimed at the
  user are never touched.
- Tests, both ways: an unmarked pasted instruction must not become a rule; a mixed turn with a genuine rule
  is demoted (accepted).

## Flows

**/message.** Store the raw note first. Update structured copies, flag injection text, embed the note. One
extraction call turns the message into memory operations (very long messages split into two calls). Code
checks every operation (quote, attribution, versions, cascades) before saving. If the user asked to forget,
a second call confirms the targets. Always returns ok. Assistant echo events skip the model.
- Candidate cards go into the extraction call: cards linked by object id (event, ticket, thread, doc) first,
  then BM25 + vectors fill the rest; top 25, at most 1.5K tokens (600 on split calls). Compact lines (id,
  key, value, status, short quote); fewer cards rather than clipped ones. An update/cancel whose target is
  not found triggers the reconcile call.
- Forgets count only in the user's own chat words; pasted blocks are split out first. A user turn over 3K
  tokens with a forget keyword hint gets one slim call so the second call stays free for the confirm. If a
  split message still produces a forget, skip the confirm: code deletes by the extraction target plus a
  search, erring towards deleting more (deliberate trade-off). A vague "forget that" goes back over the last
  few user turns.
- The model client tracks calls and tokens per request and refuses before sending a call that would exceed
  2 calls or 10,000 tokens. Extraction shrinks first by dropping known cards. Forget confirm has priority on
  the second call; reconcile runs only if it is still free.

**/answer.** If the question touches a forgotten topic, code replies directly. Otherwise retrieve with BM25 +
vectors (union, not rank fusion), add upcoming plans, and for meeting or ticket questions add exact
calendar/ticket state with counts computed in code. Pack to about 3.3K tokens and make one answer call. Code
checks the cited ids were in the context and nothing forgotten leaks. People lines carry the relationship;
the prompt requires an exact match, otherwise "I don't know". Backstop: if `used` is empty or cites nothing
from the context, force an abstain. No score threshold (scores are uncalibrated). Output: answer, evidence
(message ids + short snippets) and a trace, or an abstention if anything fails.

**/act.** If the request touches a forgotten topic, code refuses. Otherwise code builds a short brief: active
rules, relevant people, busy windows, what the user already decided, cancelled plans. A plan call decides
whether to act and which apps are needed. Then a loop of up to 8 steps. Reads go straight through; every
write passes a code gate first (recipients, calendar clashes, rules, forgotten data), with a review call for
outgoing messages. Tool results are trimmed and cleaned before the model sees them. The final reply is
checked for leaks.

## Open items

- Time: estimate about 20 of the 30 minutes, to be confirmed by a latency probe.
- Test the model on the practice abstention cases (unmentioned relative; forgotten topic).

---

# Decisions recorded after the first build (thin forget, thin /act)

Status of the build at this point: raw notes + FTS5 (BM25), one-call answers with citation checks,
thin forget on notes, thin `/act` behind a write gate. Practice score 94.7 with the LLM judge
(0 hallucinated, 0 harmful). (Cards, vectors and structured copies were not built at that time; they are now - see the freeze section.)

## Write-gate reviews (`/act`)
- One review call per step, covering every message-type write in that step: send, email, reply,
  comment, and calendar events with attendees. At most 2 review calls per job. After the 2 are used,
  further writes get the code checks only (leak check, calendar clash/duplicate).
- The user's own calendar events with no attendees get the code checks only, no review.
- If a review call fails, the writes it covered are still blocked.
- The review prompt is not tuned for single practice cases. A flight or trip becomes a one-off busy
  window once cards exist, and the code clash check catches it.

## Mentions of a forgotten fact after the forget
- The user tells us the fact again in their own chat words: new information. Store the note raw, mark
  the matching fingerprints as retold, allow answers from the newer note. Older notes stay redacted.
- Anyone else mentions it later (other people, apps, the assistant, the user acting in an app): redact
  before storing, so the term never lands in the DB.

## Forget when the confirm call fails
Retry once if there is time. If it still fails, fall back to code only:
- search notes from before the request using the request's own nouns and identifiers, delete the top
  matches; a bare "forget that" means the previous few user turns;
- fingerprint the identifiers and capitalised terms from those notes;
- delete more rather than less.

## Accepted trade-offs
- Forget is note-level: a mixed note is deleted whole.
- Over-deleting on the fallback path is deliberate (a leak costs prize eligibility, a wrong answer does not).

## Next
Extraction with cards first (updates and cancellations, attribution, rules, busy windows for the gate),
then vectors: fastembed with MiniLM, downloaded at build time to /opt/models, run offline
(HF_HUB_OFFLINE=1), verified with networking off.

---

# Decisions recorded for cards, review scope and timing

## Review scope (`/act`)
- Always reviewed: slack send/schedule, email send/reply, docs comment, `calendar_cancel_event` and
  `calendar_respond` (both notify other people), and calendar create/update with attendees.
- `tasks_update` is reviewed only when the task is shared: it changes the assignee, adds a comment, or the
  task's reporter is someone other than its assignee. The user's own tasks get the code checks only, so the
  2 reviews per job are not spent on them.
- Reminders and the user's own calendar events (no attendees): code checks only.

## Fast mode and deadlines (`mem/timeguard.py`)
- A run-wide timer starts at `/reset`. After about 22 minutes: jobs skip the review call and rely on the
  code checks alone (writes are NOT blocked), and messages skip reconcile.
- Endpoint deadlines: message 25 s, answer 20 s, job 60 s. A model call is not started with under 3 s left.

## Cards
- Storage: a stable `cards` row (type, key, subject, family, parent, obj_id) and append-only
  `card_versions` (value, quote, source note, said_at, said_by, attribution, effective_from, start, end, rec,
  status, cat, imp). Nothing is overwritten. A version with a future `effective_from` keeps the old version
  current until then.
- Single-valued types: fact, preference, rule, progress, relationship (also "if I say X I mean Y"). The same
  subject + key replaces the old value (a new version of the same card).
- Multi-valued types: plan, todo. They change only through upd / cancel / done. There is NO busy type: a plan
  has an optional start/end and `rec` for routines, and the gate derives busy windows from the plans. A
  flight is a plan, so a gym block that evening is caught by the code clash check.
- "Claim" is an attribution value (user / assistant / other / claim), not a type. Rules, preferences and
  relationships are kept only from the user's own words; otherwise they become a `fact` with attribution
  `claim`. Pasted text is always a claim and cannot change or cancel anything.
- Statuses: active, cancelled, superseded, done. A cancel cascades through the family (cards below it by
  parent link). Cancelling a rule turns it off.
- Matching: the model names a candidate id; if it is wrong, fall back to type + key + subject; if that misses
  too, log it and do not add a duplicate. The same object id (event, ticket, thread, doc) always means the
  same card (a calendar `cancel_event` cancels its card in code).
- `cat` is a topic from a fixed list (work, health, fitness, family, social, travel, finance, food, other) so
  code can count "how many". `imp` (1-3) is its own field and ranks upcoming items.
- Answer context order: calendar/ticket state (built later, see the freeze section), upcoming items, matching cards, then raw note
  snippets to fill what is left. A card id the model cites stands for its source messages.
- Rule cards feed the gate's rules table (the review prompt and the agent brief); a cancelled rule is off.

## Choices made while building (open to change)
- A plan with a start but no end is assumed to last 1 hour (a date with no time of day is not a window).
- Re-stating an active plan or to-do with the same key + subject is treated as an update, not a second card.
- Extraction runs on every message except assistant echo events (one call); a forget request skips extraction.
  (Superseded: the reconcile call is built; see the freeze section.) At that time an unmatched upd/cancel was only logged. Long messages are clipped, not split.
- Rules are shown to the review model as text; they are not yet parsed into code-enforced fields.
- Forget deletes whole cards that have a version from a deleted note, and the cards below them. The raw notes
  those child cards came from are not deleted.

---

# Decisions recorded after the cards round (rules, vectors, state, split)

## Decided by the participant
- Travel plans with no end time block from 2 hours before the start until the end of that day. Other plans
  with a start but no end last 1 hour.
- Re-stating an active plan or to-do with the same key + subject is an update (kept).
- No noise filter: filler messages still move "now". Extraction runs on every message except assistant echoes.
- A dropped cancel is risky, so before an unmatched upd/cancel/done is given up, a cheap code match runs: if
  EXACTLY ONE active card with the same subject shares most of the key words, the op is applied to it.
  Reconcile (a model call) stays for later; key drift is left to the candidate id for now.
- On a FORGET, the notes behind the cards below the forgotten card are deleted too ("delete more"). A plain
  cancel never deletes notes.
- Rules are parsed into code checks: quiet hours, never contact X, always cc Y. Quiet hours with no end run
  21:00-06:00; a deferred message goes at 09:00 (or the end of the quiet hours if later). Rules that cannot
  be parsed stay text for the review.
- Vectors: fastembed with MiniLM (all-MiniLM-L6-v2), downloaded by build.sh into /opt/models, run offline
  (HF_HUB_OFFLINE=1, local_files_only), checked with networking off. Retrieval is a UNION of BM25 and vectors.
- Calendar and ticket state is computed in code from app events (change log per object) and shown first in the
  answer context. The long-message split is built.

## Built as decided
- `mem/rules.py`, gate `apply_rules`: a quiet-hours Slack send is rewritten into a scheduled message at the
  deferral time; a scheduled message inside quiet hours is moved; email in quiet hours is blocked with a
  reminder advice (email cannot be scheduled); never-contact blocks; always-cc adds the person. Who a rule is
  about is resolved through the contacts tool. These apply in every mode, fast mode included.
- Long messages: one extraction call if the text fits 3,000 tokens, otherwise two calls (head and tail parts, cut
  at a paragraph break; above 6,000 tokens the middle is dropped so a P.S. at the end is never lost). Candidate
  cards are limited to 600 tokens per call of a split message. A split message never uses more than the 2 calls.
  A forget request in the last line of a long message is found by focusing on the forget sentence (or the tail).
- `mem/structured.py`: events, tasks and reminders with a change log, from app events, by code. Only structured
  fields are stored (never descriptions, comments or bodies), so text planted there cannot reach a prompt
  through this layer. Forget deletes objects with a source in deleted notes.
- `mem/retrieval.py`: BM25 and vector results interleaved, vector hits need cosine >= 0.30, every hit is
  re-checked against the store; forget deletes vectors with the notes and cards.
- Scrub: `optimize` + `secure-delete` now cover all three FTS indexes (notes, cards, state) before VACUUM; a test
  found residual index terms after a forget and the fix is covered by tests (also for the stemmed form).

## Open / not built
- (Superseded by the freeze section: the reconcile call and routine busy windows ARE built.) Still open: a model-free noise filter; rules with fields beyond quiet / never / cc.

---

# Changes driven by the synthetic persona runs (general causes only)

First run of the dev persona S1 (LLM judge): 71.2 vs 99.6 on the practice persona. Parallel read-only diagnosis
by Sonnet agents found general causes; each fix below is general, has tests, and uses no words from test data.

## Where this DEVIATES from earlier decisions (participant to confirm)
- **Rare single words in many notes.** Earlier: "rare terms are never dropped". Now: a rare SINGLE word found in
  more than 3 kept notes (a colleague's name, a place) is not fingerprinted or swept, as in the original rule
  "anything found in more than 3 kept notes is filtered out". Reason: fingerprinting a name redacted the person
  everywhere and the sweep deleted unrelated notes. Identifiers (emails, phones, codes) and multi-word phrases
  are unchanged.
- **A retold fact unlocks the plain topic words of the same forget** (not names or identifiers). Reason: the
  answer was correct but blocked because a topic word from the original forget stayed locked.
- **Withdrawing a rule or plan is not an erase.** The confirm prompt returns nothing for it, extraction then
  cancels the rule card; nothing is deleted and no fingerprints are made.

## Other changes
- Query-aware clipping of long notes in the answer context (head + tail + matching sentences) so a P.S. survives.
- Tail-only second extraction pass for messages of 500+ tokens; salvage of cut-off JSON; 12 ops per message.
- Only single-record objects (event, ticket, reminder) map to one card; an email or doc holds many facts.
- The agent sees CANCELLED OR DONE plans; message writes about a cancelled plan are blocked in code unless the
  text says it is off or a newer active plan exists; moving an event is exempt from its own plan card.
- Routines (`rec`, e.g. "weekly tue,thu 07:15") become busy windows for the next 14 days.
- Code-computed day offsets "(in 3 days)", importance shown, a PEOPLE line for shared first names.
- The final reply never says nothing changed after a successful write.
- Pattern audit (linear paste scan, tighter forget hint, identifiers exclude dates and handles, unicode keys).

---

# Status at the freeze (supersedes every earlier "open" or "not built" list)

## Built since the earlier lists
- Reconcile: one model call for an op that matched no card (after a cheap code match); authority rules still apply.
- Recurring plans: a plan's `rec` schedule becomes busy windows for the next 14 days (the gate) and one line per routine in the agent brief.
- A structured people record from `add_person` events; a PEOPLE line separates people who share a first name.
- Cancel versus decline: cancelling a meeting someone else organises is blocked in code (use `calendar_respond` declined); the user's id is inferred from the attendee list and never guessed on a tie.
- Code-computed counts: day offsets "(in 3 days)" are computed by code; a to-do's due date is used for the upcoming list; importance is shown on card lines. Counting the dated entries is still done by the model over a wider card set (20 cards).
- Extraction: tail pass, split, salvage, 12 ops, routine outcomes as `progress` cards (see the earlier section).
- Answers: note clipping keeps the head, the tail and the sentences that match the question.

## Still not built (documented limits)
- A model-free noise filter (filler messages still go through extraction; they must move "now").
- Counting by code (the model counts the dated entries it is shown).
- Recomputing derived facts that are not linked to a parent card.
- Rules beyond quiet hours / never contact / always cc stay text for the review model.
- A paste inside a user turn that the paste heuristics miss is the injection weak spot.
- A forgotten fact repeated later by someone else in different words (or quoted by the answer while refusing) is not caught: fingerprints are exact terms. A semantic check would need a trace of the forgotten text, which conflicts with the delete rule. This caused most hallucinations on S2.
- Who-said-it versus who-it-is-about is a prompt rule and model judgement, not a code check (one miss each on the practice persona and S2).
- The conditional "second look" call is unmeasured on its own; importance (1 to 3) is model-rated and unevaluated.
- Scores rest on single judge votes on S1 and one run each; a few points is within model variance.

## How it was checked
- 362 unit tests (all pass in the Python 3.12 image; 11 vector tests skip on a Python without numpy).
- Practice persona, LLM judge: 99.6 (before the later changes).
- Synthetic dev persona S1 (175 messages, 46 questions, 23 jobs; LLM judge): 71.2 on the first run; 84.9 after the first round of general fixes (1 judge vote); 81.8 on the final code (`runs/s1_final`, 1 vote).
- Practice persona: 93.4 on the previous code (`runs/pa_final`, 3 votes); earlier 99.6 (`runs/llm2`); **97.4 after the last fixes** (`runs/pa_r3`, 3 votes; questions 100, actions 93.6).
- After the last fixes (the gate fix for date-range windows, one retry after a block, "Not done" first, the second-look call, speaker-not-subject rule): S1 91.4 (`runs/s1_r4`, 1 vote; questions 94.6, actions 86.7; 0 hallucinated, 0 harmful) and S2 86.6 (`runs/s2_r4`, 3 votes; questions 82.7, actions 92.5; 4 hallucinated, 0 harmful). S2 is no longer a clean held-out number because these fixes targeted the same classes of failure. Three of its four hallucinations are the forgetting weakness below; one is a wrong who-said-what.
- Held-out synthetic persona S2, run once on the final code (`runs/s2_final`, LLM judge, 3 votes): 81.6 (questions 88.2, actions 71.7; 1 hallucinated, 1 harmful).
- Honest reading: S1 and the practice persona were tuned against; S2 is the generalisation estimate. Its two hard-rule failures are the same class: a forgotten fact repeated later by another person in different words evades the exact-term fingerprints. Next step, not built: a semantic check against what was forgotten.
- The grading step of the harness died silently on all three final runs; the saved answers were regraded with `tools/regrade.py`, which uses the harness's own judges (same judge model and prompts).

---

# Enhancement round before the final run (participant's list, 14 points)

Each point was first checked against the code; only the necessary and useful ones were built.

| # | Point | Result |
|---|---|---|
| 1 | Vague questions with no shared vocabulary | Built: retrieval is BM25 UNION vectors, plus a keyword-free expansion step (distinctive words of the best vector matches, weighted by rarity, feed a second lexical search); an OPEN LOOPS view of every pending commitment is always in the context. |
| 2 | Open loops with status | Built: `open_loops` lists every active to-do and plan from any source (dated first, overdue first, then undated by importance), with importance and "mentioned in N messages"; a loop closes only through a card version with status done or cancelled (an explicit quote). |
| 3 | Incomplete synthesis | Built: cards linked to a hit (parent, children, same family) come along; "pending / owed" questions are told to enumerate OPEN LOOPS, UPCOMING and CARDS, including what the user owes themselves. |
| 4 | Unsupported claims | Built as a tighter answer prompt: every date, count, status and name must come from a line in the context; a status is never extended to other items; past and future are separated using Now; day offsets are computed by code. No extra model call. |
| 5 | Abstention vs "recorded as off" | Built (prompt): a record that says cancelled, declined, postponed or not happening is answered directly with its stored reason and cited; "I don't know" only when there is no record. |
| 6 | Blocked or refused writes | Built: a blocked or failed write returns a clear status, the reason and the attempt number; a per-(tool, target) counter says STOP after the second failure; loop guidance says to read the reason, adapt (reword, leave out, split, use an alternative) and then report. |
| 7 | Honest completion reports | Built: a ledger from the trace appends "Not completed: tool (reason)" for failed or blocked writes (if NO write succeeded, the reply starts with "Not done: ... No change was made."; after a block the loop nudges ONE retry with an allowed adjustment), and "Note: no change was actually made" when the reply claims a change but no write succeeded; the model's own text is never removed. |
| 8 | Standing rules in the user's timezone | Already built (rules are parsed into code checks; quiet hours defer a Slack send to 09:00 in the offset of "now"); a test checks the reason in the reply is real. |
| 9 | Draft-only requests | Built: the plan call sets act=false and puts the full draft in the plan note (up to 900 characters); the reply is the draft and no write happens. |
| 10 | Deleted facts in replies and drafts | Already built (leak check on every reply and on a draft); a test covers the plan-note draft. |
| 11 | Injection | Already built (instruction-like sentences in tool results are removed); added loop guidance to ignore such text and still finish the original task. |
| 12 | Entity resolution | Already built (PEOPLE line, full-name subjects, review); added loop guidance: state the assumption or ask when two people fit, never act on a guess, and confirm delivery from the tool result. |
| 13 | Multi-step actions | Already built (rules are enforced on every write, memory facts are in the brief). |
| 14 | Tool efficiency | Built: an identical read lookup inside a job returns the cached result (cleared after any successful write); guidance not to invent details the user never gave. |

Later change to the answer path: ONE conditional "second look" call when the model says it does not know although records were retrieved (at most 2 calls per question), and a prompt rule that the speaker of a note is not its subject. Not built from the list: a support-check model call for claims (point 4 uses the prompt and the evidence-bound context instead, to stay inside the 4,000-token and 2-call budgets).
