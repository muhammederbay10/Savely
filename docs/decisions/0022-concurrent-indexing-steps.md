# 0022: Independent indexing work runs at the same time

- Status: proposed with SAV-65; it takes effect when SAV-65's pull request is merged. The design is Muhammed's, approved on 2 Dec 2026 as step 1 of 3 of SAV-40's speed work (SAV-65's description).
- Date: 2026-12-02
- Ticket: SAV-65 (part of SAV-40)
- Changes: the step order of record 0012 (classify and speech-to-text no longer run one after the other) and how §3.4's normalization reaches the vocabulary. What a save contains does not change.

## Context

A reel shared on 27 Nov 2026 took 54 s from the share to the "Saved as" note. Every step waited for the one before it, even steps that don't need its result: classify (11.1 s) and speech-to-text (7.9 s) both need only the fetched media, and normalization made 14 small decision and embedding calls one after another (5.4 s). The SAV-40 timing records, kept in this change, measure each step so each gain can be checked.

## Decision

1. **Classify and speech-to-text run at the same time**, after fetch and before extraction (`ItemIndexer._classify_and_transcribe`). Classify doesn't read the transcript, and speech-to-text doesn't read the type.
   - **Each step records its own result** in `enrichment_run` when it ends, as before. A finished step is never asked again on the next run.
   - **A failure that may pass later** (a model outage, a media tool, a busy database) lets the other step finish and record its result before the run stops and asks for a retry, so the retry pays only for the step that failed.
   - **Any other failure stops the other step at once,** between its database writes, never inside one (a write cancelled halfway leaves its connection unusable): out of credits (the item fails on this run, SAV-47), the user or item deleted ("delete my data"), a bug, and any failure on the last try, since the item is failed or gone anyway. The run's deadline and a shutdown cancel both, as they cancelled the one running step before.
   - **A failure that ended the run is kept** as soon as it is seen. If the deadline then stops the wait for the other step (it may be waiting for the owner's row lock to write its result), the run still ends with that failure on its own step: out of credits marks the item `failed` on that run, never a retry (review round 1).
   - **The failure is recorded on the step that failed.** If both failed, one that ends the run wins, then classify. When the deadline stops both, it is recorded on classify, the first in order; the other has no record and runs again.
   - **A failed transcription still doesn't fail the save** (SAV-47): it is a result, not an error, so classify is never stopped by it.
   - **The two steps take turns at the database** (one `asyncio.Lock` per run). Their writes wait for the owner's row lock anyway, and a job keeps using at most one pooled connection, as before (`INDEXING_CONCURRENCY` jobs per worker against the pool's 15).
2. **The open values of one item are normalized at the same time** (`Normalizer.normalize`), with the same results as one at a time:
   - exact hits of every value first, with no model call;
   - the privacy gates of the rest at the same time;
   - **one embedding call** for all wording that passed the gate (it was one call per value); private wording is still never embedded;
   - match-or-new in **rounds**: the first value of each field, then the second, and so on, with the decision calls of a round at the same time.
   - At most **`VOCAB_NORMALIZE_CONCURRENCY`** model calls run at once (4 in `.env.example`). The database is used by one session at a time, never one session by two tasks, as the search's filter normalization already does.
   - A model call that fails stops the others before the error is raised, so no call goes on for a result nobody reads. A value's call is only made once it has a slot, so a value stopped while it waits leaves no unstarted call behind (review round 1).
3. **The decisions are not batched into one call.** The decision model answers questions about one piece of content per call; putting several values in one call would change the prompt, which is out of scope here.
4. **Two jobs that add the same new value at once both get it.** `add_value` already inserts with `ON CONFLICT (field, value) DO NOTHING` and reads the row back in the same transaction; a regression test now holds one insert open while the other waits on it.
5. **Timing review findings of SAV-40 are fixed here:** a tool name that is no tool's is logged as `unknown_tool` (also in `agent_tool_called`); a tool that returned an error to the model is timed as `error`, without its text; only a delivered save note and a fully sent chat answer log the user's wait (`since_received_ms`), and the others keep their outcome (`failed`, `outside_reply_window`, `skipped`, `incomplete`).

## Alternatives

- **Normalize every value fully at the same time, fields and all.** Faster for items whose values are mostly in one field (tags), but a value one wording adds would no longer be offered to the next wording of its field ("coffee", then "coffee shop"), so a save could get a different value than before. Kept as an option for Muhammed, with numbers from the timing records.
- **Each concurrent step with its own connection.** Simpler code, but a job would hold two pooled connections, and ten jobs per worker could wait on the pool of 15 during a bulk import, for writes that wait on the same row lock anyway.
- **Stop the other step on any failure.** Simpler, but a passing outage in classify would throw away a finished transcription and pay for it again on the retry.
- **`asyncio.gather` / `TaskGroup`.** `gather` leaves the other calls running after an error; `TaskGroup` raises an `ExceptionGroup`, which the indexer's error handling (retry, out of credits, gone) would have to unwrap. A small helper keeps the first error as it is.

## Consequences

- The wall time of classify plus speech-to-text becomes about the longer of the two; normalization makes one embedding call instead of one per value, and its decisions overlap. The real gain is measured on real saves by Muhammed and Claude (`docs/development.md`, "Timing"); "54 s → about 40 s" is the target, not a measured result.
- Call counts per save drop by the number of shareable values minus one (embeddings). What is saved (type, category, values, summary, aliases) and what each step records are unchanged.
- `VOCAB_NORMALIZE_CONCURRENCY` is a new required setting: add it to `.env` before starting a worker at this commit.
- Classify's and speech-to-text's timing records come in the order the steps end.
