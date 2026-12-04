# 0023: The video model whenever the text isn't enough

- Status: proposed with SAV-64; it takes effect when SAV-64's pull request is merged. The design is Muhammed's decision of 1 Dec 2026, with his two answers of 2 Dec 2026 on SAV-64 (no-text posts go straight to the video model; the type check only keeps a type or drops it to none).
- Date: 2026-12-02
- Ticket: SAV-64
- Number: 0021 (SAV-45) and the two 0022 records (SAV-65, SAV-61) were taken when this one was written, so it is 0023.
- Supersedes in part: record 0012 point 18 (when the escalation runs and when its answer is used), and record 0017's update of 1 Dec 2026, point 4 (when the escalation runs) and its third alternative, which this record implements. Record 0006's line "the escalation applies when the type has a resolver and `entities` is empty" now covers only one of three reasons.

## Context

Live checks on 2 Dec 2026 (bot on main `839023e`) saved three reels with no caption and no speech as "unknown" and "empty post": two nature reels and a football goal reel.

- The video model was asked only for types with a resolver (place, movie) whose text named no entity. The football reel had no built-in type, so it never reached the video model (`escalation: not_needed`), and the text model, reading nothing, wrote "empty post".
- The nature reels were typed `place` and did reach it, but its answer named no venue and listed no informative mention, so it was dropped (`kept_escalation: false`) and the category stayed "unknown". They also stayed `place`, so a search for places could return a landscape.

Muhammed decided on 1 Dec 2026 that the video model becomes a pipeline tool used whenever the text isn't enough, for any kind of post. SAV-61 chooses the model; this record changes when it is called and what is kept. `ESCALATION_MODEL` is unchanged.

## Decision

1. **Text first, the video model only when the text isn't enough.** The video model is asked at most once per item, only when there is stored media, and only for one of three reasons. Each is recorded on the extract step (`escalation_reason`) and logged:
   - `no_text`: the post has no caption and no transcript (a blank caption, or a transcript that is empty, nearly empty or failed, counts as none). **The text model is skipped** and the video model is asked directly: the text model would only read the collection hint, which the video model reads too (owner answer (a), 2 Dec).
   - `text_not_descriptive`: the text model answered `describes_post=false`, e.g. a caption of only emojis or hashtags, or a song line with no context.
   - `no_named_entity`: unchanged; a type with a resolver whose text named no entity (an unnamed venue does not count as named, record 0017).
   - Text is **enough** when `describes_post` is true and either the type has no resolver or the text names an entity. Such a post, typed or not, never reaches the video model.
2. **`describes_post` is asked, never stored.** Both models answer it next to the type's schema in the same call: the schema sent is the type's schema plus one required boolean, built once per schema. It is removed before the extraction is stored, so stored documents, search fields and the database are unchanged. A reply without it breaks the schema, like any other missing field. Its wording is `PipelinePrompts.describes_post_field`.
3. **What is kept.** The video model's answer replaces the text model's when it is usable:
   - it names an entity (`escalation: found`); or
   - it lists a mention with a field that is not null (record 0017, unchanged); or
   - **new:** it says it describes the post (`describes_post=true`), even without naming anything, e.g. category "nature video" or "football match" with a summary of the scene.

   An answer that is none of these keeps the text model's (`not_found`, `kept_escalation: false`). With no text answer (`no_text`), the video model's answer is the only one and is stored, with `kept_escalation: false`; it is no worse than the "empty post" the text model wrote from nothing. The escalation prompt now asks the model to describe what the media shows in plain words when nothing is named, and never to guess a name, venue, team, player or title. There is no list of categories (record 0005): the category is the model's own words and goes through the normal vocabulary normalization, so "nature video" is found like any other category. No OCR.
4. **The type check after the video model** (owner answer (b), 2 Dec). When the kept answer is the video model's and names no entity, and the item has a built-in type, the normalize step first asks the decision model the classify step's type question once more (the registry's types plus "none of these"), **text only**, with the caption, the collection and the video model's summary, category and tags (`PipelinePrompts.type_check_input`).
   - The same type again: the type stays.
   - Any other answer, "none" or another built-in type: the type is dropped to none, and the item keeps only the shared fields (summary, category, tags). It never moves to another built-in type, which would need another extraction with that type's schema.
   - No answer: the type stays.
   - An item with no built-in type is never checked; it stays untyped.
   - The check is recorded in the normalize step's output (`type_check`: kept, choice, probability, model) and its charge is counted with the step. It logs `classification_type_checked` with the type, the outcome and the choice, never content.
5. **Persistence before the check.** The extraction, with the video model's answer, is recorded when the extract step finishes. The type check runs inside the next step, so if it fails (a model error, a deadline) the job runs again from normalize and never asks the video model again. A run that resumes after normalize reads the item's type from the database.
6. **Bounds.** Per item, at most two extraction calls (text then video, or video alone) and one type decision, besides transport retries and the calls the other steps make. Text that is enough adds no call; the flag adds a few output tokens to every extraction.
7. **Unchanged:** the models and their timeouts, a schema-breaking reply failing the step, out of credits stopping the item at once (SAV-47), the run deadline and tries, "delete my data" during a run (every write locks the owner's row first), and DM reels without media, which are never escalated (`no_media`, now with the reason logged).

## Measured offline (synthetic)

These numbers come from fake models with fixed delays (text 1.0 s, video 6.0 s, decision 1.5 s, run at a tenth of that), on the extract step and the type check only. They show which calls happen and in what order. They are **not** the configured models' cost or latency, which only the live check measures.

| Case | Before (`1bcf115`) | After |
|---|---|---|
| No text, untyped (football) | 1 text call, ~1.0 s, category "unknown" | 1 video call, ~6.0 s, category "football match" |
| No text, typed place (nature) | 1 text + 1 video, ~7.1 s, "unknown", stays `place` | 1 video + 1 type decision, ~7.6 s, "nature video", type none |
| Descriptive caption, untyped | 1 text, ~1.0 s | 1 text, ~1.0 s (no change) |
| Hashtag-only caption, untyped | 1 text, ~1.0 s, "unknown" | 1 text + 1 video, ~7.1 s, the video's description |

## Alternatives considered

- **A character threshold for "very little text".** It would need a new setting, and a short caption such as "Best ramen in Kadıköy" describes a post while "#fyp #viral" doesn't. The text model's own `describes_post` answer covers both, in any language.
- **Text model first even with no text.** It reads only the collection hint, costs a call and about a second, and its answer ("empty post") would always be replaced. Muhammed chose to skip it (answer (a)).
- **Store `describes_post` with the extraction.** It says something about the text, not the post, and would add a field to every stored document and to search.
- **Let the video model, or the check, move a post to another built-in type.** It would need a second extraction with the new schema, so the calls would no longer be bounded. Muhammed chose keep-or-none (answer (b)).
- **Run the type check inside the extract step.** A failed check would then repeat the video call on the next run.
- **Ask the decision model with the video again.** It already saw the video in classify and chose the type; the new information is the video model's description, which fits in text.

## Consequences

- The three reels of 2 Dec are expected to come back as something like "nature video" and "football match" rather than "unknown" or "empty post", with the nature reels no longer typed `place`. Only the live check on the real models can confirm it.
- The escalation rate goes up for posts with little or no text, and so does the cost per such item: the video model is the most expensive call (record 0008). Posts whose text describes them cost the same as before. The logs' `escalation_reason` shows why each call was made.
- A text model that answers `describes_post=false` too often would send descriptive posts to the video model; evals and the logs' reasons measure this.
- **Merged with SAV-45, SAV-61 and SAV-65** (main `0b2c27f`, 3 Dec 2026). One reply schema holds the type's fields, the save note (record 0021) and `describes_post`. Every path asks the note in the user's language, the direct video call included, and the note comes from the reply whose document is kept, as record 0021 already says for the escalation: with no text, the video model writes it; after an unusable video answer, the text model's note stays. Dropping the type keeps the note, which is not part of the document. `ask_escalation_model` (the SAV-61 spike's request) sends the same schema, so it asks for `describes_post` too. The type check stays at the start of normalize, after classify and speech-to-text run at the same time (record 0022, concurrent steps) and EXTRACT is recorded. `ESCALATION_MODEL` is the one SAV-61 chose (record 0025, video model); this record doesn't change it.
- The prompts version was `2026-12-03.2` when SAV-45's and this record's wording were merged, each unchanged; it is `2026-12-03.3` after the save-note update below.

## Update: the media goes before the post text (SAV-64 fix round 1, 3 Dec 2026)

The live check of `422b5ee` (profile language `tr`, `gemini-3.5-flash-lite`, prompts `2026-12-03.2`) sent 4 reels with no caption and no speech down the `no_text` path. All 4 summaries were Turkish, but 2 of the 4 save notes were English. Offline, the language reached the request (`Note language: tr`), and the save-note rules, schema and settings matched the text request. The difference was the order: the text request ends with the post text that carries the note language, while the video request put that text before the media, so the video was the last thing the model read.

Both video requests (`extract` and `ask_escalation_model`) now send the media first and the post text last, as Google's prompting guidance for Gemini recommends for a single media part. No wording changed. Only the next live check can tell whether this is enough; if it isn't, the remaining lever is prompt wording, which needs Muhammed's approval and a new prompt version.

## Update: the save-note wording (SAV-64 fix round 2, 3 Dec 2026)

The live re-check of `0caca35` showed the order alone was not enough: one of two video-only nature reels still got an English note. A replay of the real video-only extraction (Claude, with Muhammed's approval) found the cause: on a post with no words, the video model copied the save-note rule's English example notes. A language name instead of the code (`Turkish` for `tr`) made it worse. Muhammed approved new wording for the note (record 0021, update of 3 Dec 2026; prompts `2026-12-03.3`). The media-first order stays.
