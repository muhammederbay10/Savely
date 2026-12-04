# 0020: The model writes the chat's wording; reasoning has a budget

- Status: proposed with SAV-55; it takes effect when SAV-55's pull request is merged. The direction is Muhammed's decision of 1 Dec 2026 (SAV-55 comment `01a231b3-49d9-7b51-8ffd-11bb9562e3e0`); the points under [For Muhammed](#for-muhammed) are open.
- Date: 2026-12-01
- Ticket: SAV-55
- Supersedes in part: record 0011 point 6 for chat answers, record 0015 points 5 and 10 (the fixed deletion wording and its translation) and its cost line, record 0016 point 5 (the error message's language). Save-flow wording (record 0011 for the pipeline, record 0018) is unchanged.

## Context

In the live session of 30 Nov 2026 three Arabic questions got "Sorry, something went wrong". A replay on a copy of the local database found two causes:

1. **The wording translation.** Only English and Turkish had built-in fixed lines (`_BUILT_IN_WORDINGS`). For any other language the agent asked the text model, on every turn, to translate them. That call had the agent's 600-token output limit, and DeepSeek spent all of it on hidden reasoning: `finish_reason: length`, null content, no tool call. The client raised a plain `ModelResponseError`, so the valid Arabic answer was thrown away. 5 of 5 Arabic runs failed; 3 of 3 English runs answered.
2. **Reasoning in any step.** Two English questions failed too. "Gave a <saved thing>" (a typo) failed 3 of 3 on a normal tool step, the same way: the reasoning used the whole `AGENT_MAX_OUTPUT_TOKENS`. One budget had to cover the hidden reasoning and the reply in every step.

Muhammed decided on 1 Dec 2026 that the bot's lines in a chat answer are written by the model in the user's language, not by a deterministic layer, because the product is for the whole world; the error message is the exception; the "delete my data" safety stays in code; and the token budget fix is the core of the ticket.

## Decision

1. **Every word of a chat answer is the model's, in the user's language.** The reply and the notice already were. The deletion question, its button and its "done" message are now too (point 3). There is no table of fixed chat wording, no translation call and no translation cache. The checks on what the model may claim stay in code: items only from the tools or the last results, a notice when search fell back, an `outcome` that matches the items, one DM's length, and the deletion question's checks.
2. **Result lines have no words.** Each result is "number/total · name · area · link", every value from the tools; an item with no name (no linked entity) shows only its number and link, never its open category, which is stored in English (review round 1), joined by the bot's layout separator " · " (it was "name, area" with a per-language list separator). Open/closed wording and the "which one?" question are not part of a chat answer today: `open_now` is refused until opening hours are stored, and the "which one?" question belongs to the save flow (record 0011, SAV-15). When a chat answer needs such words, the model writes them in its answer and the code checks them against the tool's values; no fixed table comes back.
3. **"Delete my data": the model writes it, the code checks it and alone decides.** When a tool asks for the question (`request_data_deletion`, or a typed "yes" while the question is open), the answer must carry a `deletion` object with five parts in the user's language: `deletes` (what is deleted), `warning` (it can't be undone), `confirm` (how to confirm, with `{button}` and `{minutes}`), `button` (the label) and `done` (sent after the erasure). Checked in this order, and a question that fails any check is written again within the step limit and never sent otherwise, so nothing becomes confirmable:
   - **Structure, in code, reading no words** (`app/agent/replies/deletion.py`): no part is empty; `confirm` has `{minutes}` and `{button}` exactly once each, as bare names, and no other part has any placeholder or brace; **no part has a digit of any script** (Unicode category `Nd`), so the only number in the question is the one the code puts in; the button fits Meta's 20 characters; the question and the "done" message each fit one DM. The question is built by the code as `deletes`, then "⚠️ " + `warning`, then `confirm` with the real `ceil(DATA_DELETION_CONFIRM_SECONDS / 60)` and the button's label filled in. So the time limit shown is always the one enforced, and the warning always has its own marked paragraph.
   - **Meaning, by the decision model** (Gemini Decision 1, the role that makes fixed decisions): two yes/no questions about the built question, "does it clearly say the deletion cannot be undone?" and "does it clearly say they have N minutes to confirm, in minutes?", each with at least `DELETION_WORDING_MIN_PROBABILITY`, which must be above 0. A question the model left unanswered, or missing from its result, refuses the question before any probability is compared, whatever the threshold (review round 1: at 0, two unanswered checks passed as 0 ≥ 0). A failing decision call fails the turn, with no question sent.
   - **What never changed:** only the button's fixed payload (`DELETION_CONFIRM_PAYLOAD`) confirms, never any text; the request becomes confirmable only once the whole question was delivered; only the user's next message may confirm, before the deadline counted from when sending began; the deadline is checked before erasing and again under the user's row lock; the "done" message is written with the question and kept with the request, so no model is called after the erasure.
4. **The error message is fixed, in English** (`EMERGENCY_ERROR_TEXT`, in `app/agent/chat.py` at first, moved to `app/agent/replies/templates.py` by SAV-46 so the failed-save notice can fall back to it too), for every user: it is sent when the model itself failed, so the model can't write it. The optional "remember the last error line the model wrote for this language" was not built: it would store model text per user, which "delete my data" would then have to erase, for a line that is rare once the causes above are fixed.
5. **Reasoning gets a budget, and a reply cut off before any text is asked again, in any step.**
   - Every agent step sends `AGENT_REASONING_MAX_TOKENS` as OpenRouter's `reasoning.max_tokens`; it must be below `AGENT_MAX_OUTPUT_TOKENS`, so some of the limit is left for the reply or tool call. 0 sends no budget.
   - The client raises `OutputTruncatedError` (a `ModelResponseError`) for a reply with `finish_reason: length`, null or blank content and no tool call, with its token counts and cost. The agent asks again in the same step, with a note to think briefly (`reply_cut_off`). Like the cut-off answer of SAV-38, the turn's first retry gets one call beyond `AGENT_MAX_STEPS`; later ones use the normal steps, so a turn makes at most `AGENT_MAX_STEPS` + 1 text-model calls.
   - An answer whose JSON was cut off (`SchemaOutputError`) keeps the reply's finish reason, token counts and charge, never its text, so `agent_answer_cut_off` logs them and the turn's totals count that call once (review round 1).
   - A malformed reply (`ModelResponseError` with any other shape, for example null content with `finish_reason: stop`) is not asked again and ends the turn as before.
6. **An answer that only needs rewording stays in the answer step** (the step-limit case, below). One that lists unknown items or whose `outcome` doesn't match its items goes back to a tool step, as before; a malformed one, one without a required notice, one too long for a DM and one with an unusable deletion question are asked again with the answer format and no tools.
7. **Logs say why, with no text.** `agent_reply_cut_off` (step, answer step or not, finish reason, completion and reasoning tokens, both limits), `agent_answer_rejected` (step, reason code), `agent_deletion_wording_refused` (problem code), `agent_deletion_wording_checked` (the two probabilities), and `agent_answered` / `agent_step_limit_reached` with the turn's model calls, cut-offs, tokens, cost and rejection codes. The chat worker's `chat_answer_failed` and `chat_answer_retry` add the error's class, a model error's operation, status, provider label and message (which never carries request or response content, `app/models/errors.py`), and the step limit's counts and rejection codes. Never the user's text, the model's text or a credential.

### The budget options compared

| Option | Bounds the reasoning? | Cost and latency | Provider support | Verdict |
|---|---|---|---|---|
| Larger `AGENT_MAX_OUTPUT_TOKENS` | No: it moves the limit; an unclear message can think longer | Only the tokens used are billed, but a runaway step takes longer | Any | Not chosen; record 0015 ruled it out for answers too |
| `reasoning.effort` (`low`) | Indirectly: OpenRouter maps effort to a share of the limit for budget models; effort-only models decide themselves | Lower than today | Model-dependent | Fallback if the budget is ignored |
| **`reasoning.max_tokens`** (chosen, `AGENT_REASONING_MAX_TOKENS=300` of 600) | Yes, where the provider honours it; OpenRouter maps it to effort for effort-only models | At most today's tokens per step; the cap shortens the worst step | Unverified offline for DeepSeek V4.1 Flash on the pinned provider | Chosen, measured in the live check |
| **Retry a cut-off with no text** (chosen) | No, but recovers when it happens | One more call, only when it happens | Any | Chosen: the safety net that holds on any provider |

Cost and latency were not measured: agents make no live calls (SAV-22). The live check takes `AGENT_REASONING_MAX_TOKENS` and `DELETION_WORDING_MIN_PROBABILITY` from the environment when they are set there, so the no-budget comparison and the provider fallback (`AGENT_REASONING_MAX_TOKENS=0`) run as documented, and it logs the effective settings and every call, failed ones included. The live check records them (see the handoff on SAV-55). The usage logs above show whether the provider honours the budget: `reasoning_tokens` above `AGENT_REASONING_MAX_TOKENS` means it does not.

### The step-limit case

The live "Give me a <saved thing> that i saved" hit `AgentStepLimitError` once; the replay answered 3 of 3, and the log held only the class name, so the cause can't be proven from the record. The code shows two ways the steps ran out, both fixed here:

- A reasoning-exhausted tool step whose content was an empty string (not null) passed as a reply with no answer, and used a step as a dropped draft. It is now `OutputTruncatedError` and asked again.
- An answer refused only because it lacked a notice went back to a **tool** step. Search had fallen back (that is why a notice was due), so the model searched again ("the model kept searching"), each search used a step and could bring more notices, and a refusal at the last step ended the turn. It now stays in the answer step.

If the live check still shows `agent_step_limit_reached`, its `rejections` and `cut_offs` say which path it took; anything beyond these two is a follow-up ticket.

## Alternatives

- **Cache the translated wording per language** (the ticket's first plan): one translation call per language, still a deterministic layer. Replaced by the owner's decision.
- **Fall back to English fixed lines when the translation fails** (the first plan's point 2): answers the user in two languages; record 0005 forbids that. Not needed once there is no translation.
- **Check the deletion warning with keyword lists per language:** a closed list tied to languages (AGENTS.md); refused by the owner.
- **Only the structural checks for the deletion question:** proves the time limit's number and a separate warning paragraph, but not that the warning says what it must, or that `{minutes}` is called minutes. The decision-model check adds that for one cheap call per deletion question.
- **A fixed English deletion question for every user:** the safety-critical text would be in a language the user may not read.

## Consequences

- Answers in any language no longer make a second text-model call; deletion questions make one decision-model call (its cost is the decision model's input only).
- Turkish users now get the English error line instead of the Turkish one, like every other user.
- The result line format changed ("Kronotrop · Beşiktaş" instead of "Kronotrop, Beşiktaş").
- `ResponseAgent` takes the decision model (`classifier`). New settings: `AGENT_REASONING_MAX_TOKENS`, `DELETION_WORDING_MIN_PROBABILITY`. The answer format has a nullable `deletion` object; prompts version `2026-12-01.1`.
- `ReplyWording` keeps only the save flow's fields; `app/agent/replies/templates.py` no longer has the error, open/closed or deletion lines.
- If the pinned provider refuses `reasoning` (with `require_parameters` it could answer "no route"), the agent's calls fail until `AGENT_REASONING_MAX_TOKENS=0`; the live check shows this at once.
- No new dependency, model, service or stored user data.

## For Muhammed

1. `DELETION_WORDING_MIN_PROBABILITY=0.8` and `AGENT_REASONING_MAX_TOKENS=300` (of 600) are starting values, to confirm or change from the live check.
2. The decision-model check is one extra call per deletion question. Without it, the warning's meaning is only checked by its separate paragraph and the prompt.
3. The "which one?" question and its "None of these" button are save-flow wording today (not wired into chat). Should SAV-45 make them model-written too?
4. Turkish users get the English error line from now on, like everyone else. Is that acceptable?
