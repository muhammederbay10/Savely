# 0017: Filters from extracted values when no entity is linked

- Status: accepted. Muhammed approved the ARCHITECTURE change by creating SAV-35 (23 Nov 2026).
- Date: 2026-11-23
- Ticket: SAV-35 (builds on SAV-16's record 0014; record 0005 sets the global, any-language rules)

## Context

On 23 Nov 2026 Muhammed moved the Google Places and TMDB resolvers (SAV-15) and the "which one?" question to Phase 2. Many places share a name, so a match must be tested before Savely relies on it. Phase 1 promises something simpler: "show me the reels I saved in Kadıköy" returns those reels, without Maps data.

Search's place filters only read data a resolver creates. `area` read the linked entity's address levels, and `cuisine` the entity's data or that entity's own mention. Without SAV-15 no place has an entity, so both found nothing and search fell back to keywords (L1/L2) with an "I couldn't filter exactly" notice.

The extraction already stores what the reel said for each mention, in `saved_item.fields.entities[i]`: a place's `area_hint` ("Kadıköy", "Brooklyn, New York", "渋谷、東京") and its vocabulary-normalized `cuisine`.

## Decision

1. **Filters are checked per mention.** All of a search's type filters must hold on the same mention, as before. A mention **with** a linked entity (`item_entity.position = i`) is judged exactly as before, by the entity's verified data. A mention **without** one is judged by the mention itself (`unresolved_mention()` in `app/agent/search/conditions.py`, an `EXISTS` over `jsonb_array_elements(fields.entities) WITH ORDINALITY` that skips positions with an `item_entity` row):
   - a value, integer, boolean or text filter (`cuisine`) reads the mention's key named after the filter, the same key `_own_mention()` reads for a resolved mention;
   - an area filter reads the parts of the mention's hint (below);
   - filters that need an entity (`near`, `open_now`, `streaming`, `watched`) never hold for it.
2. **The content type says which mention key holds the area.** `SearchFilter` gets `mention_field`, allowed only on `AREA` filters, and `ContentType` checks that the type's mentions have that field. `place` declares `area`'s `mention_field="area_hint"`. Search names no type and no key.
3. **A hint's levels are its parts, split on commas and semicolons of every script.** The separators are the Unicode "other punctuation" marks whose name contains `COMMA` or `SEMICOLON` (36 marks, e.g. `,` `;` `،` `؛` `、` `，` `；` `､`), read from Python's Unicode database rather than listed by hand, and passed to Postgres as a regular expression (`area_hint_separator_pattern()`). White space around a separator is trimmed. "Kadıköy, İstanbul" → "Kadıköy", "İstanbul"; "渋谷、東京" → "渋谷", "東京"; "الزمالك، القاهرة" → "الزمالك", "القاهرة". An area matches when it equals a whole part, after normalization.
   - Hyphens, slashes, apostrophes and full stops are **not** separators, because they appear inside names ("Saint-Germain-des-Prés", "St. John's"). A hint written without separators ("東京都渋谷区", "Moda - Kadıköy") stays one part and only matches as a whole.
   - The whole hint is never a value of its own: "Kadıköy, İstanbul" is matched through its parts.
4. **Normalization offers the same parts.** The area values of the asking user (`_user_areas` in `saved_values.py`) are their linked entities' address levels plus the parts of the hints of their mentions with no entity, so "kadıköy" is an exact hit for a saved "Kadıköy", and "kadikoy" is offered "Kadıköy" as an option. A resolved mention's hint is not offered, because it no longer decides anything. Only the user's own items are read. SAV-16's rules are unchanged: exact hits skip the model, `FILTER_NORMALIZATION_MAX_OPTIONS`, `FILTER_NORMALIZATION_MIN_PROBABILITY` and the prompt stay as they are. Cuisine options already came from the list at the top of `fields`, which includes unresolved mentions.
5. **The entity wins once it exists.** When SAV-15 links an entity to mention `i`, that mention is judged by the entity's address and data, and its hint is no longer read or offered. SAV-15 has nothing to undo.
6. **L2 widens only what an entity knows.** A district or neighbourhood of a linked place is still widened to its city, for linked places. Mentions without an entity keep matching the area as written, also when it is widened for linked places, because a hint doesn't say reliably which level each part is: searching "Beşiktaş" at L2 finds linked places anywhere in İstanbul and hints of Beşiktaş, but not hints of "Beyoğlu" or "İstanbul".

## Alternatives considered

- **Store the parsed parts** (a column or a key in `fields`) at indexing time: faster to filter, but a schema or pipeline change, more stored data for "delete my data", and a re-index of existing items. Splitting at query time over one user's items is fast enough (the SAV-16 speed test still passes).
- **Ask the text model for structured levels** (`neighbourhood`, `city`, …) instead of one hint: changes the extraction prompt and needs the SAV-19/20 evals. The model also often can't tell a district from a city.
- **Match an area anywhere in the hint text** (`ILIKE '%Moda%'`): would match "Moda" inside "Modan Street" or "Mod" inside "Moda". Equality with whole parts keeps the filter exact, and normalization handles spelling.
- **Split on every punctuation mark** (`[[:punct:]]`): breaks names with hyphens, apostrophes and full stops.
- **A hand-written list of separators**: would miss scripts nobody thought of; the Unicode names cover every script's commas and semicolons.
- **Movie genre from the extraction:** `MovieMention` has no genre field, so "horror movies" still matches only through tags, category and text. Adding one changes the extraction prompt and is out of scope (SAV-35).

## Consequences

- "Show me the reels I saved in Kadıköy" is answered at L0 from the reel's own words, with no fallback notice, in any language and script.
- Hints are only as good as the extraction. A reel that names the wrong area is found under that area until a resolver links the place (Phase 2).
- Nothing new is stored, and no schema, dependency, model call or cost is added. "Delete my data" is unaffected: hints live in `saved_item.fields`, which it already deletes.

## Update: every spelling of an area, and venues without a name (SAV-49, 28 Nov 2026)

### Context

In the Instagram retest on 26–27 Nov 2026 two saves had the area hint Kadıköy: one written "Kadıköy", the other "kadıköy". "Places in Kadıköy" found only one. The second save also had the area as its venue's name: `{name: "Kadıköy", area_hint: "kadıköy", cuisine: "italian"}`.

A synthetic reproduction (`tests/agent/search/test_area_spellings.py`) showed the cause of the miss:

- Hints are stored as the post wrote them; only vocabulary fields are put in one form at indexing time. One user can have the same area in several spellings.
- Normalization took the **first** saved value that equals the wording trimmed and lower-cased, and the filter then compared that one spelling **exactly**. "Kadıköy" found only the "Kadıköy" save, "kadıköy" only the other, whichever came first.
- Python lower-cases "I" to "i" and "İ" to "i̇", so "KADIKÖY" was not even an exact hit for "Kadıköy", and "BEŞİKTAŞ" not for "Beşiktaş" (record 0014 accepted the second).
- When the decision model was asked, both spellings were offered as separate options, so its probability could be split between two answers that mean the same thing.

The name came from the schema: `PlaceMention.name` was required and could not be empty, and a mention was the only place to keep the area and the cuisine. For a venue the post doesn't name, the model could drop the mention (and with it the area) or fill in the name with something else. Whether the real reel names the restaurant is checked locally by the owner, outside the repository.

### Decision

1. **A spelling form for the user's own areas** (`spelling_form()` in `app/agent/search/normalization.py`): Unicode's compatibility caseless match, which uses full case folding (`NFKD(casefold(NFKD(casefold(NFD(x)))))`), then the dotted/dotless-i rule below, composed again (NFC) with white space collapsed. Spellings that differ only in case, white space or Unicode composition share a form, in any script: "Kadıköy", "kadıköy" and "KADIKÖY"; "İzmir", "Izmir" and "izmir"; "Straße", "STRASSE" and "STRAẞE"; "ΡΌΔΟΣ" and "Ρόδος"; full- and half-width forms. Full case folding keeps the Turkish and Azerbaijani i's apart ("İ" folds to "i" plus a combining dot above, "ı" stays "ı"), so the form then drops a combining dot above that follows "i" and folds "ı" to "i": dotted and dotless i are case variants of one letter. Marks that change a letter stay, so "Kadikoy" is still a spelling for the decision model to judge, and a Devanagari vowel sign is never dropped. No list of places or languages is involved; the i rule is the only character named in code.
2. **Normalization returns every spelling of an area.** For an area filter, an exact hit, or the decision model's pick, carries every area of the user's saves with that form (`NormalizedWording.spellings`), e.g. ("Kadıköy", "kadıköy"). The first one, in code-point order, is the value shown. **Only areas are grouped.** Every other slot (collections, categories, tags, other filters) keeps SAV-16's normalization unchanged: an exact hit is the first saved value equal in canonical form, its spellings are that one value, and every saved value is its own option. Two collections "İzmir" and "izmir" stay two collections, and asking for "İzmir" finds only "İzmir".
3. **An area matches any of its spellings**: the address levels of a linked entity, the parts of an unresolved mention's hint, and L2's widening to the city. Other filters compare values the vocabulary already stores in one form, so they are unchanged.
4. **One option per spelling form, for areas.** The decision model sees "Kadıköy" once, not "Kadıköy" and "kadıköy".
5. **A place's name may be null.** `PlaceMention.name` is `NonEmptyText | None`. The schema tells the model to leave it null when the post doesn't name the venue, never to use the area, street, dish or kind of place as a name, and to keep an unnamed venue as a mention so its area and cuisine are stored. An empty string is still rejected.
6. **An unnamed venue is not "an entity found".** `EntityMention.is_named()` (true by default; a place is named when it has a name) decides the escalation: a post whose mentions are all unnamed escalates to the video model when its media is stored, and the video model's answer is used only when it names one. A reel shared by DM has no stored media, so its unnamed mention is kept as it is.

### Alternatives considered

- **Compare in SQL with `lower()` or `ILIKE`**: Postgres case mapping depends on the database's collation and differs from Python's, so normalization and the filter would disagree on "İ". Matching the exact stored spellings keeps one rule, in Python.
- **Store hints in one form at indexing time**: a pipeline change and a re-index of every save, and it loses the post's own spelling. Not needed for search.
- **Upper case, then lower case** (the first version of this fix): not full case folding. "Straße" becomes "strasse" but "STRAẞE" becomes "straße", so two saves of one street were still missed (review of SAV-49).
- **`casefold()` alone**: maps "İ" to "i̇" and keeps "ı" apart from "i", so Turkish casing still fails; hence the i rule on top of it.
- **Grouping spellings for every slot**: only the area filter matches a group, so a collection request was answered with another spelling's collection ("İzmir" became "izmir"). Collections, categories and tags are the user's own names or vocabulary values, so they keep exact matching.
- **Strip every combining mark** (accent-insensitive): would merge different words in scripts whose vowels are marks, such as Devanagari or Thai.
- **Tell the extraction prompt to keep hints as written** instead of lower-casing them: would not fix saves already stored, nor a user who types another case. It is proposed separately for the owner's decision.

### Consequences

- "Places in Kadıköy" finds both saves of the retest at L0, in any case the user types. No re-index is needed: the stored hints are read as they are.
- Existing saves keep what they have. A save whose name holds the area keeps that name until it is indexed again; search does not read names, so it is still found by its area.
- The resolver (SAV-15, Phase 2) must skip unnamed mentions or search by the area and cuisine alone.
- No schema, migration, dependency, model call or prompt-version change. The extraction schema's wording for `name` and `entities` changed, so the text model's behaviour must be checked on real reels before the push (SAV-22, 24 Nov update).

## Update: the video model's unnamed answer is kept (SAV-49, 1 Dec 2026)

### Context

The live check of the update above found that a reel whose only speech was a song line was read by the text model as a song, with no venue. The type needs an entity, so the video model was asked, and it saw a restaurant in an area, without a name. Extraction kept the video model's answer only when it **named** an entity, so the text model's wrong category was stored, with no area, and area search could no longer find the save. Before decision 5 above, the area as a name had counted as "named", which hid this.

### Decision

Muhammed decided on 1 Dec 2026 to keep what the video model saw even when it finds no name. In `app/pipeline/steps/extract.py`:

1. **When the escalation runs, its answer replaces the text model's when it is usable.** It reads the caption and transcript as well as the media, so it knows at least as much as the text model. Usable means:
   - it names an entity (`escalation: found`, as before); or
   - it names none but lists a mention with at least one field that is not null, such as an unnamed venue with its area or cuisine (`escalation: not_found`, answer kept).
2. **An empty answer keeps the text model's** (`escalation: not_found`, as before). Empty means no mention at all, or only mentions whose every field is null.
3. **The log line `extraction_escalated`** now says, besides `found_entity`, whether the answer was kept (`kept_escalation`).
4. **Unchanged:**
   - when the escalation runs (a type with a resolver and no named mention, with stored media);
   - the models, one escalation call per extraction, and null names;
   - a reply that breaks the schema still fails the step, which runs again within the job's tries, as the text model's does.

### Alternatives considered

- **Keep only a named answer** (before this update): it discards a correct category and area whenever the post never says the venue's name.
- **Merge the two answers field by field**: there is no reliable rule for which model is right on each field. The video model already reads the same text, so its answer is taken as a whole.
- **Make the video model a tool the pipeline calls whenever the text isn't enough**: Muhammed's wider plan, out of scope here; its model choice is being compared separately. SAV-64 does this; see [record 0023](0023-video-model-when-text-is-not-enough.md).

### Consequences

- A reel the text model misreads, but the video model places in an area, is found by area search again, with no name.
- A kept answer still records `escalation: not_found`. The log's `kept_escalation` tells the two cases apart.
- Cost is unchanged: the escalation ran before too; only which answer is kept differs.
- The video model's category, tags and summary now win whenever it lists an informative mention, also when the text model's were right. The labeled extraction set (`evals/labeled_saves.jsonl`) doesn't exist yet, so this has not been scored on real saves.
