"""The wording the pipeline sends to models, in one place, with a version.

Every step takes its prompt text from one `PipelinePrompts` object, so the
wording lives here and not in the steps, and tests pass their own. The
`version` is stored in each step's `enrichment_run.output` and log line, so an
evaluation can name the wording it scored. Any change to the wording changes
the version.

Templates fill in the post's own text through named placeholders, such as
`{caption}`. A template must contain exactly its placeholders, written bare,
and no other braces; the post's text is only ever a value, never a template.
"""

import string
from dataclasses import dataclass, fields
from typing import Final

# The placeholders each template must contain, exactly. Fields not listed take none.
_PLACEHOLDERS: Final[dict[str, frozenset[str]]] = {
    "classify_input": frozenset({"caption", "collection"}),
    "extraction_input": frozenset({"caption", "collection", "note_language", "transcript"}),
    "type_check_input": frozenset({"caption", "collection", "summary", "category", "tags"}),
    "vocabulary_match_question": frozenset({"field"}),
    "vocabulary_input": frozenset({"field", "wording"}),
}


@dataclass(frozen=True)
class PipelinePrompts:
    """Everything the pipeline says to models.

    Attributes:
        version: Names this wording, e.g. `2026-11-18.1`.
        classify_type_question: Decision model: which built-in type, or none.
        classify_none_option: Decision model: the "none of these" option.
        classify_is_list_question: Decision model: does the post list several things?
        classify_input: The text next to the media; `{caption}` and `{collection}`.
        type_check_input: What the decision model reads when it checks a built-in
            type again after the video model described the post: `{caption}`,
            `{collection}`, and the video model's `{summary}`, `{category}` and `{tags}`.
        extraction_system: Text model: the rules of extraction.
        extraction_input: The post as the text model reads it; `{note_language}`
            (the language tag the save note is written in), `{collection}`,
            `{caption}` and `{transcript}`.
        save_note_description: Text model: the schema description of the save
            note, the line the user gets after a save (decision record 0021).
        escalation_system: Video model: what to add to the rules of extraction
            when it watches the media itself.
        describes_post_field: Both models: what the `describes_post` answer
            next to the extraction means.
        missing_value: What stands for a caption, collection or transcript the
            post does not have.
        privacy_gate_question: Decision model: is the wording generic, with
            nothing personal in it?
        vocabulary_match_question: Decision model: which existing value means
            the same as the wording, or new? `{field}` names the vocabulary field.
        vocabulary_new_option: Decision model: the "new" option.
        vocabulary_input: The wording as the decision model reads it;
            `{field}` and `{wording}`.
    """

    version: str
    classify_type_question: str
    classify_none_option: str
    classify_is_list_question: str
    classify_input: str
    type_check_input: str
    extraction_system: str
    extraction_input: str
    save_note_description: str
    escalation_system: str
    describes_post_field: str
    missing_value: str
    privacy_gate_question: str
    vocabulary_match_question: str
    vocabulary_new_option: str
    vocabulary_input: str

    def __post_init__(self) -> None:
        """Reject empty wording and templates without exactly their placeholders.

        Raises:
            ValueError: If a field is blank, has malformed braces, or does not
                contain exactly its placeholders as bare names.
        """
        for field in fields(self):
            text: str = getattr(self, field.name)
            if not text.strip():
                raise ValueError(f"prompt {field.name} must not be empty")
            expected = _PLACEHOLDERS.get(field.name, frozenset())
            if _placeholders(field.name, text) != expected:
                raise ValueError(
                    f"prompt {field.name} must contain exactly the placeholders {sorted(expected)}"
                )


def _placeholders(field_name: str, text: str) -> frozenset[str]:
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError as error:
        raise ValueError(f"prompt {field_name} has malformed braces") from error
    names: set[str] = set()
    for _, name, format_spec, conversion in parsed:
        if name is None:
            continue
        if not name or format_spec or conversion is not None or not name.isidentifier():
            raise ValueError(f"prompt {field_name} may only use bare named placeholders")
        names.add(name)
    return frozenset(names)


# Approved by Muhammed on SAV-14 on 18 Nov 2026 (P1 and P2). The save note
# (extraction's last rules, `{note_language}` and `save_note_description`) follows
# his decisions on SAV-45 of 27 Nov and 1 Dec 2026. SAV-64 (2 Dec 2026) added the
# type check, the describes-post answer and the video model's describing rule,
# from the owner-approved design (decision record 0023). `2026-12-03.3`: the save
# note's paragraph and `save_note_description` are the v5 wording Muhammed
# approved on 3 Dec 2026 (SAV-64 comment 01a23d99-dcf4-7435-8ba4-99fa7b9e1ba0,
# text in 01a23c83-b207-7d50-b590-636951da26f2): no English example notes, so a
# post with no words still gets its note in the note language. The privacy-gate
# question is the one in docs/ARCHITECTURE.md §3.4, word for word. Change the
# version with any change to the wording, and score the change on the eval set.
PIPELINE_PROMPTS: Final = PipelinePrompts(
    version="2026-12-03.3",
    classify_type_question=(
        "What kind of saved post is this? Look at the video or image and read the caption. "
        "Pick the kind that fits, or 'none of these' if no kind fits well. "
        "The user's collection name is only a hint."
    ),
    classify_none_option="None of these kinds fits this post well.",
    classify_is_list_question=(
        "Does this post present several separate things of its kind (for example a list of "
        "places, movies or tips) rather than one?"
    ),
    classify_input="Caption: {caption}\nCollection: {collection}",
    type_check_input=(
        "Caption: {caption}\nCollection: {collection}\n"
        "What the video shows: {summary}\nCategory: {category}\nTags: {tags}"
    ),
    extraction_system=(
        "You read one saved social-media post and fill in a JSON object that follows the "
        "schema. Use only what the collection name, caption and transcript say. Never invent "
        "names, places or facts. Copy names and titles exactly as the post gives them. Write "
        "the summary in the post's language. Write the category, tags and every other open "
        "value in English, lower case, in a few plain words. Use null or an empty list when "
        "the post doesn't say.\n\n"
        "Also write save_note: one short line the user gets after saving the post. Write it "
        "in the language given as 'Note language' in the post, even when the post has no "
        "words or is in another language, and even though these instructions are in English. "
        "Start it with the word for 'Saved' in that language and a colon. Then say what they "
        "saved, from the post's own facts: its name, if the post gives one, copied exactly; "
        "what it is, in a few plain words (the kind of place, film, video or tip); and where "
        "it is, only if the post says. For a list post, say how many of what it lists, "
        "without naming them. Leave out opinions, prices and anything the post doesn't say, "
        "and never guess a location. Never mention a collection, Instagram or the user. Keep "
        "it under 15 words, on one line, with no full stop at the end. Only save_note follows "
        "the note language; the category, tags and every other open value stay in English as "
        "above."
    ),
    extraction_input=(
        "Note language: {note_language}\nCollection: {collection}\nCaption: {caption}\n"
        "Transcript: {transcript}"
    ),
    save_note_description=(
        "The one short line the user gets after saving the post, in the note language. "
        "Null if you can't write one."
    ),
    escalation_system=(
        "The caption and speech were not enough. Look at the media itself, including text on "
        "screen, signs, logos and recognisable scenes. Only name what you can actually see or "
        "hear; never guess a name, venue, team, player or title. When nothing is named, still "
        "describe what the media shows: the summary says what happens in it, and the category "
        "says what it is in a few plain words, e.g. 'nature video' or 'football match'. Leave "
        "any list of named things empty if you can't identify anything."
    ),
    describes_post_field=(
        "True if what you were given shows what the post is about, so the summary and "
        "category describe it. False if it doesn't, e.g. there is no text, or only emojis, "
        "hashtags, a song line or a joke without context."
    ),
    missing_value="(none)",
    privacy_gate_question=(
        "Is this a generic word or phrase that could describe anyone's save, with no name, "
        "handle, contact or address of a private person, and nothing that describes the user "
        "themselves ('my diagnosis', 'my ex', 'grandma Ayşe's recipe')?"
    ),
    vocabulary_match_question=(
        "A saved post's {field} is written as the wording below. Which existing value means "
        "the same thing? Pick 'new' if none of them does."
    ),
    vocabulary_new_option="None of these values means the same thing.",
    vocabulary_input="Field: {field}\nWording: {wording}",
)
