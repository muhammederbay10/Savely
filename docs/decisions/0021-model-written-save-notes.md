# 0021: The save note says what was saved, written by the model with the extraction

- Status: proposed with SAV-45; it takes effect when SAV-45's pull request is merged. The direction is Muhammed's: the note describes what was saved (27 Nov 2026), it never names or suggests an Instagram collection (28 Nov 2026), and the model writes it in the user's language with no fixed wording table (1 Dec 2026, SAV-45 comment `01a231c3-5c1a-7c40-9c6b-78664f59fe04`). The points under [For Muhammed](#for-muhammed) are open.
- Date: 2026-12-01
- Ticket: SAV-45. Builds on SAV-55 (record 0020).
- Supersedes in part: record 0011 for the save confirmation (its "Saved as {category}" and "Saved: {item}" templates), and record 0018 point 4's wording of a collection in the save confirmation ("Saved as café · in Food"). The separate collection confirmation ("Saved to Food") and the save flow's other fixed wording are unchanged.

## Context

In the Instagram retest of 26–27 Nov 2026, saves were confirmed as "Saved as restaurant promotion" or "Saved as restaurant review". To Muhammed this read like an Instagram collection called "restaurant promotion". Users already have their own collections, and the label told them little about what the bot understood. Savely can't know the real collection anyway: Meta doesn't send its name (record 0003). The only collection Savely knows is a name the user types in the DM right after a share (record 0018).

The note must work for every type and every language, from the extracted values, with no fixed lists and nothing tied to one place or language (record 0005). It may not add a model call per save without Muhammed approving the cost.

## Decision

1. **The note describes what was saved:** the name if the post gives one, what it is in plain words ("a pizza place", "a horror movie", "a study tip"), and the area only if the post says one. What isn't known is left out; a location is never guessed (no Google Maps for now, owner decision of 26 Nov). Examples: "Saved: White Pizza, a pizza place in Maslak", "Saved: Inception, a sci-fi movie", "Saved: a tip on spaced repetition", "Saved: 5 cafés in Kadıköy".
2. **The text model writes it in the extraction call it already makes.** The extract step asks for the type's schema plus one nullable field, `save_note` (`app/pipeline/steps/extract.py`), so the note is drawn from the same reading of the post, and a save makes no extra model call. The type schemas in `app/types/` don't change. The note is split off before normalization, so it is never one of the item's searchable values. It is stored in the extract step's output with the language it was asked in, so a retried job sends it without asking the model again. The rules are in `PIPELINE_PROMPTS.extraction_system` and the field's description (`save_note_description`), version `2026-12-01.1`.
3. **Language:** the user's profile language, which the chat worker sets to the language the user last wrote in, read when the extraction runs and passed to the model as `Note language: <tag>`. Until the user has written anything, it is English (owner decision on SAV-14, 18 Nov); it is never guessed from the post. With the model writing the note, the old "this language has no wording yet → English" fallback is gone: a known language is always used.
4. **If the model can't write it,** a short English note, "Saved", is sent rather than nothing. That happens when the reply's `save_note` is null or missing (also for a job whose extract step finished before this change), blank, or too long for one DM. The `confirm` step's output records `note_problem` (`missing`, `empty` or `too_long`) and `language_choice: fallback_no_note`, and `save_note_fallback` is logged with the problem. Never the note's text. A failed extraction call is not this case: the job is retried as before, and an item that fails for good gets no note (record 0018 covers its collection).
5. **Collections.** The note never names or suggests an Instagram collection; the prompt tells the model never to mention a collection, Instagram or the user. When the user typed a collection name before the note went out (record 0018), the code adds it after the note, as the user wrote it, behind a 📁 mark and the layout separator: "Saved: White Pizza, a pizza place in Maslak · 📁 Food". A mark, not a word, so it needs no wording in any language. With no typed name, the note says nothing about collections. The collection is read when the note is sent, as before, so one set while the item was being indexed still makes it in.
6. **One short message.** The note is joined onto one line (the model may break it), and the prompt asks for under 15 words. A note too long for a DM, with its collection, gets the fallback (point 4).

## Alternatives

- **Code builds the note from the extracted fields** ("Saved: {name}, {category} in {area_hint}"): needs a connecting word per language ("a … in …"), which is the fixed wording table Muhammed ruled out on 1 Dec, and the category is the label that read like a collection.
- **A separate model call that writes the note:** one more call per save, which needs Muhammed's approval of the cost, and a second reading of the post that may disagree with the extraction.
- **Add `save_note` to every type's schema in `app/types/`:** it would become one of the item's `fields` and searchable, and every type would repeat it. The extract step adds it to whichever schema it uses instead.
- **The model writes "in {collection}" in the user's language:** the collection is often typed while the item is being indexed, after the extraction, so the code must be able to add it later; a model-written phrase with a placeholder would need placeholder checks and a fallback per language. The 📁 mark needs neither.
- **Show the collection as "in Food" in English for everyone:** a second language in the note of a user who doesn't write English (record 0005).

## Consequences

- The note is in any language the user writes in, with no wording table; Turkish users' notes are written by the model too.
- The extraction's output is a few tokens longer per save; no new call, model, setting, dependency or stored user data beyond the note in the extract step's output, which belongs to the item and is deleted with it.
- `ReplyWording` loses `saved_named`, `saved_as`, `in_collection` and `streaming_on`, and `save_confirmation` and `SavedItemSummary` are gone (no other user). `FALLBACK_LANGUAGE` moved to `app/agent/replies/templates.py`.
- The category stays as it is chosen today; only the note stops showing it. If "restaurant promotion" later makes questions like "pizza places" fail, that is a separate ticket.
- The real model's notes are checked by the opt-in live check `tests/live/test_save_note_live.py` and by real reels, before the push (SAV-22, 24 Nov 2026 update).

## For Muhammed

1. Is the 📁 mark right for a collection you typed ("… · 📁 Food")? The alternative that keeps the user's language is a model-written "in Food" when the collection is known at extraction time, with the mark only when it arrives later.
2. Is "Saved" the right English fallback note? It says nothing about the item; it is sent only when the model wrote no usable note.
3. The separate collection confirmation ("Saved to Food") still uses the fixed English/Turkish wording, English for other languages. Should it become model-written too, in a follow-up?

## Update: the rule has no example notes (SAV-64, 3 Dec 2026)

On posts with no caption and no speech, which go straight to the video model (record 0023), the video model wrote 3 of 6 notes in English for a Turkish user in the live checks of 3 Dec: it copied the English example notes of the rule ("Saved: White Pizza, …"). A test on Muhammed's stored reels and saves (about $0.43) compared five wordings; he approved the one without examples on 3 Dec 2026 (prompts `2026-12-03.3`, SAV-64 comment `01a23d99-dcf4-7435-8ba4-99fa7b9e1ba0`):

- The note is written in the language given as `Note language`, also when the post has no words or another language, and it starts with the word for "Saved" in that language and a colon. The form is described in words; there are no example notes, in the rule or in the schema description.
- A list post's note says how many of what it lists, without naming them. Opinions and prices are left out. It is one line, under 15 words, with no full stop at the end.
- Only the note follows the note language; the category, tags and every other open value stay in English.

Points 1, 3, 5 and 6 above still hold. In the test, video-only notes were in Turkish 32 of 32 times (18 of 32 before), and real saves' notes were in the requested language 51 of 51 times, with English categories. Style costs: a few English notes without the colon, one Turkish note starting "Kaydettiniz:", and one English note that dropped a name once.
