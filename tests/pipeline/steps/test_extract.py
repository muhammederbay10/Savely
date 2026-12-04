"""Extract: the text model with the type's schema, and the video model when text isn't enough."""

import logging
import uuid
from pathlib import Path

import pytest

from app.models.base import Image, Message, Video
from app.models.fakes import FakeGenerator
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.extract import (
    DESCRIBES_POST_FIELD,
    SAVE_NOTE_FIELD,
    Escalation,
    EscalationReason,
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
NO_TEXT = PostText(caption=None, collection=None, transcript=None)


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
    sent = request.output_schema.schema
    place = CONTENT_TYPES.extraction_schema("place").model_json_schema()
    assert sent["properties"] == {
        **place["properties"],
        SAVE_NOTE_FIELD: {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": TEST_PROMPTS.save_note_description,
            "title": "Save Note",
        },
        DESCRIBES_POST_FIELD: {
            "description": TEST_PROMPTS.describes_post_field,
            "title": "Describes Post",
            "type": "boolean",
        },
    }
    assert sent["required"] == [*place["required"], SAVE_NOTE_FIELD, DESCRIBES_POST_FIELD]
    assert request.messages[0] == Message(role="system", content=TEST_PROMPTS.extraction_system)
    assert request.messages[1].content == [
        "note_language=en\ncollection=Food\ncaption=Bebek'te kahve\ntranscript=çok iyi"
    ]
    assert result.escalation is Escalation.NOT_NEEDED
    assert result.escalation_reason is None
    assert result.document["entities"] == [
        {"name": "Kronotrop", "area_hint": None, "cuisine": "coffee"}
    ]
    # The describes-post answer is asked, never stored.
    assert DESCRIBES_POST_FIELD not in result.document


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


@pytest.mark.parametrize(
    ("type_name", "document"),
    [
        pytest.param(None, open_extraction(), id="no-built-in-type"),
        pytest.param("study", study_extraction(), id="type-without-a-resolver"),
    ],
)
async def test_text_that_describes_the_post_never_reaches_the_video_model(
    tmp_path: Path, type_name: str | None, document: dict[str, object]
) -> None:
    text = FakeGenerator([structured_reply(document)])
    escalation = FakeGenerator([])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        type_name, POST, media, note_language=None
    )

    assert result.escalation is Escalation.NOT_NEEDED
    assert result.escalation_reason is None
    assert escalation.requests == []
    assert result.document == document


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
    assert result.escalation_reason is EscalationReason.NO_NAMED_ENTITY
    assert result.kept_escalation
    assert not result.described_without_entity
    assert result.escalation_model == ESCALATION_MODEL
    assert result.document["entities"][0]["name"] == "Sign Café"  # type: ignore[index]
    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and isinstance(content[0], Video)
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
    assert isinstance(content, list) and isinstance(content[0], Image)


async def test_an_escalation_that_finds_nothing_keeps_the_text_extraction(tmp_path: Path) -> None:
    text_document = place_extraction(category="cafe")
    text = FakeGenerator([structured_reply(text_document)])
    escalation = FakeGenerator(
        [structured_reply(place_extraction(category="bakery"), describes_post=False)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        "place", POST, media, note_language=None
    )

    assert result.escalation is Escalation.NOT_FOUND
    assert not result.kept_escalation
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
    assert logged.__dict__["reason"] == EscalationReason.NO_NAMED_ENTITY


async def test_an_escalation_whose_venue_says_nothing_keeps_the_text_extraction(
    tmp_path: Path,
) -> None:
    text_document = unnamed_place_extraction()
    text = FakeGenerator([structured_reply(text_document)])
    blank = place_extraction(category="video")
    blank["entities"] = [{"name": None, "area_hint": None, "cuisine": None}]
    escalation = FakeGenerator([structured_reply(blank, describes_post=False)])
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


# --- SAV-64: the video model whenever the text isn't enough ------------------------


def football_goal() -> dict[str, object]:
    """What the video model says about a silent football reel with no caption (synthetic)."""
    return open_extraction("football match", ("football", "goal"))


async def test_a_post_with_no_text_goes_straight_to_the_video_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # 2 Dec: a football goal reel with no caption and no speech was saved as "empty post".
    text = FakeGenerator([])
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    with caplog.at_level(logging.INFO, logger="app.pipeline.steps.extract"):
        result = await extractor(tmp_path, text, escalation).extract(
            None, NO_TEXT, media, note_language=None
        )

    assert text.requests == []
    assert len(escalation.requests) == 1
    content = escalation.requests[0].messages[1].content
    assert isinstance(content[0], Video)  # type: ignore[index]
    assert content[1] == (  # type: ignore[index]
        "note_language=en\ncollection=(none)\ncaption=(none)\ntranscript=(none)"
    )
    assert result.document == football_goal()
    assert result.escalation is Escalation.NOT_FOUND
    assert result.escalation_reason is EscalationReason.NO_TEXT
    assert result.kept_escalation
    assert (result.text_model, result.escalation_model) == (None, ESCALATION_MODEL)
    assert result.costs.calls == 1
    [logged] = [r for r in caplog.records if r.getMessage() == "extraction_escalated"]
    assert logged.__dict__["reason"] == EscalationReason.NO_TEXT
    assert "football" not in str(logged.__dict__)


async def test_with_no_text_the_video_models_only_answer_is_stored_even_if_it_says_nothing(
    tmp_path: Path,
) -> None:
    unclear = place_extraction(category="video", tags=())
    escalation = FakeGenerator([structured_reply(unclear, describes_post=False)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, FakeGenerator([]), escalation).extract(
        "place", NO_TEXT, media, note_language=None
    )

    assert result.document == unclear
    assert not result.kept_escalation
    assert not result.described_without_entity
    assert result.escalation is Escalation.NOT_FOUND


async def test_a_caption_that_says_nothing_about_the_post_escalates_an_untyped_post(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([structured_reply(open_extraction("unknown", ()), describes_post=False)])
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")
    post = PostText(caption="🔥🔥 #fyp", collection=None, transcript=None)

    result = await extractor(tmp_path, text, escalation).extract(
        None, post, media, note_language=None
    )

    assert len(text.requests) == len(escalation.requests) == 1
    assert result.escalation_reason is EscalationReason.TEXT_NOT_DESCRIPTIVE
    assert result.document == football_goal()
    assert result.kept_escalation
    assert result.costs.calls == 2


async def test_an_unclear_video_answer_after_unclear_text_keeps_the_text_answer(
    tmp_path: Path,
) -> None:
    text_document = open_extraction("unknown", ())
    text = FakeGenerator([structured_reply(text_document, describes_post=False)])
    escalation = FakeGenerator(
        [structured_reply(open_extraction("video", ()), describes_post=False)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        None, POST, media, note_language=None
    )

    assert result.document == text_document
    assert not result.kept_escalation
    assert result.escalation is Escalation.NOT_FOUND


async def test_unclear_text_without_stored_media_keeps_the_text_answer_and_says_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text_document = open_extraction("unknown", ())
    text = FakeGenerator([structured_reply(text_document, describes_post=False)])

    with caplog.at_level(logging.INFO, logger="app.pipeline.steps.extract"):
        result = await extractor(tmp_path, text).extract(None, POST, NO_MEDIA, note_language=None)

    assert result.escalation is Escalation.NO_MEDIA
    assert result.escalation_reason is EscalationReason.TEXT_NOT_DESCRIPTIVE
    assert result.document == text_document
    [logged] = [
        r for r in caplog.records if r.getMessage() == "extraction_escalation_without_media"
    ]
    assert logged.__dict__["reason"] == EscalationReason.TEXT_NOT_DESCRIPTIVE


async def test_a_described_scene_with_no_venue_is_kept_for_a_place_post(tmp_path: Path) -> None:
    # 2 Dec: two nature reels typed "place" reached the video model, but its
    # description was dropped because it named no venue.
    scenery = place_extraction(category="nature video", tags=("mountains", "lake"))
    escalation = FakeGenerator([structured_reply(scenery, model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, FakeGenerator([]), escalation).extract(
        "place", NO_TEXT, media, note_language=None
    )

    assert result.document == scenery
    assert result.kept_escalation
    assert result.described_without_entity


async def test_a_reply_without_the_describes_post_answer_breaks_the_schema(
    tmp_path: Path,
) -> None:
    reply = structured_reply(open_extraction())
    del reply.structured[DESCRIBES_POST_FIELD]  # type: ignore[union-attr]

    with pytest.raises(ExtractionOutputError, match=DESCRIBES_POST_FIELD):
        await extractor(tmp_path, FakeGenerator([reply])).extract(
            None, POST, NO_MEDIA, note_language=None
        )


async def test_the_reason_and_the_kept_answer_survive_the_step_output(tmp_path: Path) -> None:
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")
    result = await extractor(tmp_path, FakeGenerator([]), escalation).extract(
        None, NO_TEXT, media, note_language=None
    )

    restored = ExtractionResult.from_output(result.to_output(TEST_PROMPTS.version))

    assert restored == result


def test_an_output_from_before_sav_64_reads_as_no_reason_and_no_kept_answer() -> None:
    old = {
        "document": open_extraction(),
        "escalation": "not_found",
        "text_model": "fake/text",
        "escalation_model": ESCALATION_MODEL,
        "costs": {},
        "prompts_version": "2026-11-18.1",
    }

    restored = ExtractionResult.from_output(old)

    assert restored.escalation_reason is None
    assert not restored.kept_escalation
    assert not restored.described_without_entity


async def test_with_no_text_the_video_model_writes_the_note_in_the_users_language(
    tmp_path: Path,
) -> None:
    note = "Kaydedildi: bir futbol maçı videosu"
    escalation = FakeGenerator(
        [structured_reply(football_goal(), save_note=note, model=ESCALATION_MODEL)]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, FakeGenerator([]), escalation).extract(
        None, NO_TEXT, media, note_language="tr"
    )

    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and content[-1].startswith("note_language=tr\n")
    assert (result.save_note, result.note_language) == (note, "tr")
    assert SAVE_NOTE_FIELD not in result.document
    assert DESCRIBES_POST_FIELD not in result.document


async def test_an_unusable_video_answer_keeps_the_text_answers_note(tmp_path: Path) -> None:
    text = FakeGenerator(
        [
            structured_reply(
                open_extraction("unknown", ()), save_note="Saved: a post", describes_post=False
            )
        ]
    )
    escalation = FakeGenerator(
        [
            structured_reply(
                open_extraction("video", ()), save_note="Saved: a video", describes_post=False
            )
        ]
    )
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    result = await extractor(tmp_path, text, escalation).extract(
        None, POST, media, note_language="en"
    )

    assert not result.kept_escalation
    assert result.save_note == "Saved: a post"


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
    assert isinstance(content, list) and content[-1].startswith("note_language=en\n")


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


# --- SAV-64 fix round 1: the video request reads the note language last ------------
# Live check of 3 Dec on 422b5ee: with the profile language `tr`, the video model
# wrote 2 of 4 notes on the no-text path in English. The text request ends with the
# post text that carries the note language; the video request had it before the media.


async def test_with_no_text_the_video_request_ends_with_the_note_language_after_the_media(
    tmp_path: Path,
) -> None:
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")

    await extractor(tmp_path, FakeGenerator([]), escalation).extract(
        None, NO_TEXT, media, note_language="tr"
    )

    content = escalation.requests[0].messages[1].content
    assert isinstance(content, list) and len(content) == 2
    assert isinstance(content[0], Video)
    assert content[1] == "note_language=tr\ncollection=(none)\ncaption=(none)\ntranscript=(none)"


async def test_an_escalation_ends_with_the_same_post_text_the_text_request_sent(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([structured_reply(open_extraction("unknown", ()), describes_post=False)])
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.IMAGE, "image.jpg")

    await extractor(tmp_path, text, escalation).extract(None, POST, media, note_language="tr")

    [post_text] = text.requests[0].messages[1].content  # type: ignore[misc]
    assert post_text.startswith("note_language=tr\n")  # type: ignore[union-attr]
    assert escalation.requests[0].messages[1].content[-1] == post_text  # type: ignore[index]
    assert isinstance(escalation.requests[0].messages[1].content[0], Image)  # type: ignore[index]


async def test_the_video_only_request_asks_the_approved_note_rules_in_the_users_language(
    tmp_path: Path,
) -> None:
    # SAV-64 fix round 2: production wording (2026-12-03.3), no English example notes.
    escalation = FakeGenerator([structured_reply(football_goal(), model=ESCALATION_MODEL)])
    media = await stored(tmp_path, MediaKind.VIDEO, "video.mp4")
    production = Extractor(
        FakeGenerator([]),
        escalation,
        CONTENT_TYPES,
        PIPELINE_PROMPTS,
        LocalMediaStore(tmp_path),
        temperature=0.0,
        max_output_tokens=800,
    )

    await production.extract(None, NO_TEXT, media, note_language="tr")

    (request,) = escalation.requests
    system = request.messages[0].content
    assert isinstance(system, str)
    assert "Write it in the language given as 'Note language' in the post" in system
    assert "Saved:" not in system
    assert request.messages[1].content[-1].startswith("Note language: tr\n")  # type: ignore[index]
    assert request.output_schema is not None
    note_field = request.output_schema.schema["properties"][SAVE_NOTE_FIELD]
    assert note_field["description"] == PIPELINE_PROMPTS.save_note_description
