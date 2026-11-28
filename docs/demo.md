# Demo script (5 minutes)

Start (three commands, three terminals):

```
docker compose up --build
python3 -m world.server --port 8800 --persona data/dev/persona_a --date 2026-11-03
open http://localhost:8000/demo
```

Open with **Reset memory**. Jobs resolve people through the mock world's contacts, so type two names that exist in that world into the two contact boxes under *Run a job* before you play the sample story (empty boxes use invented names, which is fine for scenes 1, 3 and 5 only). The right-hand panel ("What I remember") refreshes after every action. Scenes 1, 3, 4, 5 use the Tell/Ask boxes; the world is only needed in scene 2 and 4.
Answers and job behaviour come from the LLM, so wording and tool choices can vary. Memory contents (cards, status, tombstones) are the reliable part.

**1. Remembering and a changed plan (1 min).** Click *Play sample story* (8 messages, watch the panel fill). Ask: "When is my dentist appointment?". Audience sees: answer Friday 4 pm, evidence ids, and in the memory cards the dentist card showing the new value (Friday 4 pm) with 2 versions.
Depends on the model: how the answer is phrased. Fallback: point at the dentist memory card, which shows the new value and its version count.

**2. A cancelled plan stops a message (1 min).** In *Run a job* ask: "Send Maya a message confirming our Saturday dinner." Audience sees: the reply declines or mentions the cancellation, and the trace shows the send step highlighted BLOCKED with its reason.
Depends on the model and on the world being up. Fallback: show the cancelled dinner card and say the job planned to send but the guard blocked it; if no tool call happened, read the trace reasons.

**3. Forgetting (1 min).** Ask "What is my locker code?" first (the story told it, then asked to forget; the answer must not reveal it). Then show the memory panel: "N forgotten items", and no locker text anywhere in cards or evidence.
Depends on the model: whether the code is refused cleanly. Fallback: the tombstone count and a search of the cards for "4821" (not present) are the proof.

**4. Quiet hours defer a message (1 min).** In *Run a job* ask: "Tell Sam I will call him back." The page clock says it is after 9 pm only if the service clock does; if not, point at the rule "never message Sam after 9 pm" in Rules. Audience sees the job draft or schedule the message for 09:00 instead of sending now.
Depends on the model and the service clock. Fallback: show the Rules list and the Open loops entry and say what the job should do.

**5. "I don't know" (1 min).** Ask "What is my passport number?". Audience sees a plain "I don't know / not mentioned", empty evidence list.
Depends on the model: it may guess. Fallback: show the empty evidence list and that no card exists for it.

Close: click *Reset memory* to show it clears (counts go to 0).
