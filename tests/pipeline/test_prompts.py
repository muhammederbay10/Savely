"""The prompt container refuses blank wording and wrong placeholders when it is built."""

import dataclasses
from pathlib import Path

import pytest

from app.pipeline.prompts import PIPELINE_PROMPTS
from tests.pipeline.support import TEST_PROMPTS

ARCHITECTURE = Path(__file__).resolve().parents[2] / "docs" / "ARCHITECTURE.md"


def test_the_test_prompts_are_valid() -> None:
    assert TEST_PROMPTS.version


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("classify_type_question", "  "),
        ("classify_input", "caption={caption}"),
        ("classify_input", "caption={caption} collection={collection} extra={extra}"),
        ("vocabulary_input", "{field!r} {wording}"),
        ("vocabulary_input", "{field:>10} {wording}"),
        ("vocabulary_input", "{field} {wording} {"),
        ("extraction_system", "a {placeholder} in a fixed text"),
        ("vocabulary_input", "{0} {wording} {field}"),
        ("extraction_input", "collection={collection} caption={caption} transcript={transcript}"),
        ("save_note_description", " "),
        ("type_check_input", "caption={caption} collection={collection} summary={summary}"),
        ("describes_post_field", "a {placeholder} in a fixed text"),
    ],
)
def test_wrong_wording_is_refused_when_built(field: str, text: str) -> None:
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(TEST_PROMPTS, **{field: text})


def test_post_text_with_braces_is_only_ever_a_value() -> None:
    caption = "{collection} {0} {caption!r}"

    text = TEST_PROMPTS.classify_input.format(caption=caption, collection="Food")

    assert text == "caption={collection} {0} {caption!r}\ncollection=Food"


def test_the_approved_prompts_are_valid_and_versioned() -> None:
    assert PIPELINE_PROMPTS.version == "2026-12-03.3"


def test_the_privacy_gate_asks_the_question_from_the_architecture_word_for_word() -> None:
    assert PIPELINE_PROMPTS.privacy_gate_question in ARCHITECTURE.read_text(encoding="utf-8")


def test_the_match_question_names_the_field_and_carries_no_wording() -> None:
    question = PIPELINE_PROMPTS.vocabulary_match_question.format(field="cuisine")

    assert question.startswith("A saved post's cuisine is written as the wording below.")


def test_the_extraction_input_names_the_language_the_save_note_is_written_in() -> None:
    text = PIPELINE_PROMPTS.extraction_input.format(
        note_language="ar", collection="(none)", caption="(none)", transcript="(none)"
    )

    assert text.startswith("Note language: ar\n")


# SAV-64 fix round 2: the save-note wording Muhammed approved on 3 Dec 2026 (v5).
APPROVED_SAVE_NOTE_RULES = (
    "Also write save_note: one short line the user gets after saving the post. Write it in "
    "the language given as 'Note language' in the post, even when the post has no words or "
    "is in another language, and even though these instructions are in English. Start it "
    "with the word for 'Saved' in that language and a colon. Then say what they saved, from "
    "the post's own facts: its name, if the post gives one, copied exactly; what it is, in a "
    "few plain words (the kind of place, film, video or tip); and where it is, only if the "
    "post says. For a list post, say how many of what it lists, without naming them. Leave "
    "out opinions, prices and anything the post doesn't say, and never guess a location. "
    "Never mention a collection, Instagram or the user. Keep it under 15 words, on one line, "
    "with no full stop at the end. Only save_note follows the note language; the category, "
    "tags and every other open value stay in English as above."
)
APPROVED_SAVE_NOTE_DESCRIPTION = (
    "The one short line the user gets after saving the post, in the note language. Null if "
    "you can't write one."
)


def test_the_save_note_rules_are_the_approved_wording_word_for_word() -> None:
    rules, save_note = PIPELINE_PROMPTS.extraction_system.split("\n\n")

    assert save_note == APPROVED_SAVE_NOTE_RULES
    assert PIPELINE_PROMPTS.save_note_description == APPROVED_SAVE_NOTE_DESCRIPTION
    # The first rules, which keep the open values in English, are unchanged.
    assert "Write the category, tags and every other open value in English" in rules


def test_no_english_example_note_is_left_for_a_post_without_words_to_copy() -> None:
    # 3 Dec live checks: on posts with no words the video model copied the
    # English example notes ("Saved: White Pizza, ...") in 3 of 6 saves.
    for wording in (PIPELINE_PROMPTS.extraction_system, PIPELINE_PROMPTS.save_note_description):
        assert "Saved:" not in wording
        assert "e.g." not in wording.split("save_note", 1)[-1]
