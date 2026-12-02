"""Extract: the text model with the type's schema, and the escalation when no entity was found."""

import logging
import uuid
from pathlib import Path

import pytest

from app.models.base import Image, Message, Video
from app.models.fakes import FakeGenerator
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.steps.extract import (
    SAVE_NOTE_FIELD,
    Escalation,
    ExtractionOutputError,
    ExtractionResult,
    Extractor,
    PostText,
)
from app.pipeline.steps.fetch import MediaKind, StoredMedia, UnavailableReason
from app.types.registry import CONTENT_TYPES
from tests.pipeline.support import (
    ESCALATION_MODEL,
    SAVE_NOTE,
    TEST_PROMPTS,
    movie_extraction,
    open_extraction,
    place_extraction,
    reply_without_save_note,
    structured_reply,
    study_extraction,
)

NO_MEDIA = StoredMedia.unavailable(UnavailableReason.NO_MEDIA_LINK)
POST = PostText(caption="synthetic caption", collection=None, transcript=None)


def extractor(
    tmp_path: Path, text: FakeGenerator, escalation: FakeGenerator | None = None
) -> Extractor:
    return Extractor(
        text,
        escalation or FakeGenerator([]),
        CONTENT_TYPES,
        TEST_PROMPTS,
        LocalMediaStore(tmp_path),
        temperature=0.0,
        max_output_tokens=800,
    )


async def stored(tmp_path: Path, kind: MediaKind, name: str) -> StoredMedia:
    key = await LocalMediaStore(tmp_path).put(uuid.uuid4(), uuid.uuid4(), name, b"synthetic media")
    return StoredMedia(kind=kind, media_key=key, still_key=key)


async def test_the_text_model_gets_the_post_and_the_types_schema(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(place_extraction(("Kronotrop", "coffee")))])
    post = PostText(caption="Bebek'te kahve", collection="Food", transcript="çok iyi")

    result = await extractor(tmp_path, text).extract("place", post, NO_MEDIA, note_language=None)

    request = text.requests[0]
    assert request.output_schema is not None
    place_schema = CONTENT_TYPES.extraction_schema("place").model_json_schema()
    assert request.output_schema.schema["properties"] == {
        **place_schema["properties"],
        SAVE_NOTE_FIELD: {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": TEST_PROMPTS.save_note_description,
            "title": "Save Note",
        },
    }
    assert request.output_schema.schema["required"] == [*place_schema["required"], SAVE_NOTE_FIELD]
    assert request.messages[0] == Message(role="system", content=TEST_PROMPTS.extraction_system)
    assert request.messages[1].content == [
        "note_language=en\ncollection=Food\ncaption=Bebek'te kahve\ntranscript=çok iyi"
    ]
    assert result.escalation is Escalation.NOT_NEEDED
    assert result.document["entities"] == [
        {"name": "Kronotrop", "area_hint": None, "cuisine": "coffee"}
    ]


async def test_a_list_post_returns_every_entity(tmp_path: Path) -> None:
    titles = ("Inception", "Dune", "Arrival")
    text = FakeGenerator([structured_reply(movie_extraction(*titles))])
    post = PostText(caption="3 films", collection=None, transcript=None)

    result = await extractor(tmp_path, text).extract("movie", post, NO_MEDIA, note_language=None)

    assert [entity["title"] for entity in result.document["entities"]] == list(titles)  # type: ignore[union-attr]
    assert text.requests[0].messages[1].content == [
        "note_language=en\ncollection=(none)\ncaption=3 films\ntranscript=(none)"
    ]


async def test_a_post_without_a_built_in_type_uses_the_shared_schema(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(open_extraction())])

    result = await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language=None)

    assert result.document == open_extraction()
    assert result.escalation is Escalation.NOT_NEEDED


async def test_a_type_without_a_resolver_is_never_escalated(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(study_extraction())])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text).extract("study", POST, media, note_language=None)

    assert result.escalation is Escalation.NOT_NEEDED


async def test_no_entity_escalates_to_the_video_model_with_the_video(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(place_extraction())])
    escalation = FakeGenerator(
        [structured_reply(place_extraction(("Sign Café", None)), model=ESCALATION_MODEL)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language=None
    )

    assert result.escalation is Escalation.FOUND
    assert result.escalation_model == ESCALATION_MODEL
    assert result.document["entities"][0]["name"] == "Sign Café"  # type: ignore[index]
    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and isinstance(content[1], Video)
    assert escalation.requests[0].messages[0].content == (
        TEST_PROMPTS.extraction_system + "\n\n" + TEST_PROMPTS.escalation_system
    )
    assert result.costs.calls == 2


async def test_an_image_post_escalates_with_the_image(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(movie_extraction())])
    escalation = FakeGenerator([structured_reply(movie_extraction("Dune"), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.IMAGE, "image.jpg")

    await extractor(tmp_path, text, escalation).extract("movie", POST, media, note_language=None)

    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and isinstance(content[1], Image)


async def test_an_escalation_that_finds_nothing_keeps_the_text_extraction(tmp_path: Path) -> None:
    text_document = place_extraction(category="cafe")
    text = FakeGenerator([structured_reply(text_document)])
    escalation = FakeGenerator([structured_reply(place_extraction(category="bakery"))])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language=None
    )

    assert result.escalation is Escalation.NOT_FOUND
    assert result.document == text_document


async def test_without_stored_media_there_is_nothing_to_escalate_with(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(place_extraction())])

    result = await extractor(tmp_path, text).extract("place", POST, NO_MEDIA, note_language=None)

    assert result.escalation is Escalation.NO_MEDIA


def unnamed_place_extraction() -> dict[str, object]:
    """A place post that says where the venue is and what it serves, but not its name."""
    document = place_extraction(category="restaurant")
    document["entities"] = [{"name": None, "area_hint": "Kadıköy", "cuisine": "italian"}]
    return document


async def test_a_venue_without_a_name_escalates_to_the_video_model(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(unnamed_place_extraction())])
    escalation = FakeGenerator(
        [structured_reply(place_extraction(("Sign Café", None)), model=ESCALATION_MODEL)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language=None
    )

    assert result.escalation is Escalation.FOUND
    assert result.document["entities"][0]["name"] == "Sign Café"  # type: ignore[index]


async def test_an_unnamed_venue_the_video_model_saw_replaces_a_wrong_text_reading(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # SAV-49: the speech was only a song line, so the text model read the post as a
    # song and found no venue. The video model saw a restaurant in an area, unnamed.
    text = FakeGenerator([structured_reply(place_extraction(category="song lyric"))])
    seen = place_extraction(category="restaurant", tags=("korean barbecue",))
    seen["entities"] = [{"name": None, "area_hint": "Moda", "cuisine": "korean barbecue"}]
    escalation = FakeGenerator([structured_reply(seen, model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    with caplog.at_level(logging.INFO, logger="app.pipeline.steps.extract"):
        result = await extractor(tmp_path, text, escalation).extract(
            "place", POST, media, note_language=None
        )

    assert result.escalation is Escalation.NOT_FOUND
    assert result.document == seen
    assert result.escalation_model == ESCALATION_MODEL
    assert result.costs.calls == 2
    [logged] = [r for r in caplog.records if r.getMessage() == "extraction_escalated"]
    assert logged.__dict__["found_entity"] is False
    assert logged.__dict__["kept_escalation"] is True


async def test_an_escalation_whose_venue_says_nothing_keeps_the_text_extraction(
    tmp_path: Path,
) -> None:
    text_document = unnamed_place_extraction()
    text = FakeGenerator([structured_reply(text_document)])
    blank = place_extraction(category="video")
    blank["entities"] = [{"name": None, "area_hint": None, "cuisine": None}]
    escalation = FakeGenerator([structured_reply(blank)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language=None
    )

    assert result.escalation is Escalation.NOT_FOUND
    assert result.document == text_document


async def test_a_broken_escalation_reply_fails_the_step_as_before(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(place_extraction(category="song lyric"))])
    escalation = FakeGenerator([structured_reply({**open_extraction(), "category": ""})])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    with pytest.raises(ExtractionOutputError):
        await extractor(tmp_path, text, escalation).extract(
            "place", POST, media, note_language=None
        )


async def test_a_dm_reel_keeps_the_area_of_a_venue_it_does_not_name(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(unnamed_place_extraction())])

    result = await extractor(tmp_path, text).extract("place", POST, NO_MEDIA, note_language=None)

    assert result.escalation is Escalation.NO_MEDIA
    assert result.document["entities"] == [  # type: ignore[comparison-overlap]
        {"name": None, "area_hint": "Kadıköy", "cuisine": "italian"}
    ]


async def test_a_reply_that_breaks_the_schema_fails_without_quoting_it(tmp_path: Path) -> None:
    secret = "synthetic private caption text"
    broken = {**open_extraction(), "category": "", "unexpected": secret}
    text = FakeGenerator([structured_reply(broken)])

    with pytest.raises(ExtractionOutputError) as raised:
        await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language=None)

    assert secret not in str(raised.value)
    assert "category" in str(raised.value)


async def test_the_save_note_is_asked_in_the_users_language_and_kept_apart_from_the_item(
    tmp_path: Path,
) -> None:
    note = "تم الحفظ: وايت بيتزا، مطعم بيتزا في مسلك"
    text = FakeGenerator(
        [structured_reply(place_extraction(("White Pizza", "pizza")), save_note=note)]
    )

    result = await extractor(tmp_path, text).extract("place", POST, NO_MEDIA, note_language="ar")

    content = text.requests[0].messages[1].content
    assert isinstance(content, list) and content[0].startswith("note_language=ar\n")
    assert (result.save_note, result.note_language) == (note, "ar")
    assert result.document == place_extraction(("White Pizza", "pizza"))
    assert SAVE_NOTE_FIELD not in result.document


async def test_a_reply_without_a_save_note_keeps_its_extraction(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(open_extraction(), save_note=None)])

    result = await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language="de")

    assert result.save_note is None
    assert result.document == open_extraction()


async def test_the_escalation_that_found_the_entity_writes_the_note(tmp_path: Path) -> None:
    text = FakeGenerator([structured_reply(place_extraction(), save_note="Saved: a café")])
    escalation = FakeGenerator(
        [
            structured_reply(
                place_extraction(("Sign Café", None)),
                save_note="Saved: Sign Café, a café",
                model=ESCALATION_MODEL,
            )
        ]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language="en"
    )

    assert result.save_note == "Saved: Sign Café, a café"
    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and content[0].startswith("note_language=en\n")


async def test_the_save_note_survives_a_retry_and_an_older_output_has_none(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([structured_reply(open_extraction())])
    result = await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language="tr")

    output = result.to_output("test-prompts-1")
    older = {
        key: value for key, value in output.items() if key not in {SAVE_NOTE_FIELD, "note_language"}
    }

    assert ExtractionResult.from_output(output) == result
    assert (result.save_note, result.note_language) == (SAVE_NOTE, "tr")
    restored = ExtractionResult.from_output(older)
    assert (restored.save_note, restored.note_language) == (None, None)


async def test_a_reply_that_leaves_the_save_note_key_out_keeps_its_extraction(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([reply_without_save_note(open_extraction())])

    result = await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language="de")

    assert result.save_note is None
    assert result.document == open_extraction()
    assert len(text.requests) == 1


async def test_an_escalation_that_leaves_the_save_note_key_out_keeps_its_entity(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([reply_without_save_note(place_extraction())])
    escalation = FakeGenerator(
        [reply_without_save_note(place_extraction(("Sign Café", None)), model=ESCALATION_MODEL)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language="en"
    )

    assert result.escalation is Escalation.FOUND
    assert result.document["entities"][0]["name"] == "Sign Café"  # type: ignore[index]
    assert result.save_note is None


async def test_a_reply_without_the_save_note_key_still_fails_on_broken_content(
    tmp_path: Path,
) -> None:
    broken = {**open_extraction(), "category": ""}
    text = FakeGenerator([reply_without_save_note(broken)])

    with pytest.raises(ExtractionOutputError, match="category"):
        await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language="en")
