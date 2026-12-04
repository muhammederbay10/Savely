"""The save note says what was saved, in the user's language, never a collection it can't know.

The fake text model writes the note the way the real one is asked to (SAV-45):
the name if the post gives one, what it is in plain words, and the area only
if the post says one. These tests check that the pipeline asks for it in the
right language, sends it as written with no category label and no collection
the user didn't name, and never makes another model call for it. What the real
model writes is checked by the live check (`tests/live/test_save_note_live.py`).

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every caption, name and note is synthetic.
"""

import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.replies.templates import COLLECTION_MARK, FALLBACK_SAVE_NOTE
from app.db.models import EnrichmentRun
from app.models.errors import ModelUnavailableError
from app.models.fakes import FakeEmbedder
from app.pipeline.indexer import IndexOutcome, RetryLaterError
from app.pipeline.steps.classify import NONE_OF_THESE
from tests.database import TEST_EMBEDDING_DIMENSION
from tests.pipeline.harness import Pipeline, add_item, add_user
from tests.pipeline.support import (
    capture_event,
    movie_extraction,
    open_extraction,
    place_extraction,
    reply_without_save_note,
    structured_reply,
    transcript,
)

RECIPIENT_PREFIX = "1000000000000141"
# A caption the text model reads: a post with no caption and no speech would go
# straight to the video model (decision record 0023), and these tests are about the note.
CAPTION = "Synthetic caption"


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


def place_with_area(name: str, area: str | None) -> dict[str, object]:
    document = place_extraction((name, "pizza"), category="Restaurant Promotion")
    document["entities"] = [{"name": name, "area_hint": area, "cuisine": "pizza"}]
    return document


async def confirm_output(pipeline: Pipeline, item_id: uuid.UUID) -> dict[str, object]:
    async with pipeline.sessions() as session:
        output = await session.scalar(
            select(EnrichmentRun.output).where(
                EnrichmentRun.saved_item_id == item_id, EnrichmentRun.step == "confirm"
            )
        )
    assert isinstance(output, dict)
    return output


def asked_note_language(pipeline: Pipeline) -> str:
    content = pipeline.text_model.requests[0].messages[1].content
    assert isinstance(content, list)
    first_line = str(content[0]).split("\n", 1)[0]
    return first_line.removeprefix("note_language=")


async def save(
    pipeline: Pipeline,
    *,
    type_name: str,
    document: dict[str, object],
    note: str | None,
    collection: str | None = None,
    language: str | None = "en",
) -> tuple[uuid.UUID, list[str]]:
    """Index one share whose extraction wrote `note`; return the item and the DMs sent."""
    pipeline.classifier.content_type = type_name
    pipeline.script(
        transcripts=[transcript("")],
        fallback_transcripts=[transcript("")],
        extractions=[structured_reply(document, save_note=note)],
    )
    user_id = await add_user(pipeline.sessions, language=language)
    item_id = await add_item(
        pipeline.sessions, pipeline, capture_event(user_id, caption=CAPTION), collection=collection
    )

    await pipeline.indexer().index(user_id, item_id)

    return item_id, [text for _, text in pipeline.messenger.sent]


@pytest.mark.parametrize(
    ("type_name", "document", "note"),
    [
        (
            "place",
            place_with_area("White Pizza", "Maslak"),
            "Saved: White Pizza, a pizza place in Maslak",
        ),
        ("place", place_with_area("White Pizza", None), "Saved: White Pizza, a pizza place"),
        ("movie", movie_extraction("Inception"), "Saved: Inception, a sci-fi movie"),
        (NONE_OF_THESE, open_extraction(), "Saved: a review of a sports car"),
    ],
    ids=["place-with-name-and-area", "place-without-area", "movie", "other"],
)
async def test_the_note_describes_what_was_saved_not_a_category_or_a_collection(
    pipeline: Pipeline, type_name: str, document: dict[str, object], note: str
) -> None:
    item_id, sent = await save(pipeline, type_name=type_name, document=document, note=note)

    # One short message: the note as written, with no category label and no collection.
    assert sent == [note]
    assert COLLECTION_MARK not in sent[0]
    assert str(document["category"]) not in sent[0]
    output = await confirm_output(pipeline, item_id)
    assert output["collection_included"] is False
    assert output["note_problem"] is None
    # The note comes with the extraction: one text-model call per save, no other.
    assert len(pipeline.text_model.requests) == 1


async def test_a_collection_the_user_named_is_in_the_note_as_they_wrote_it(
    pipeline: Pipeline,
) -> None:
    note = "Saved: White Pizza, a pizza place in Maslak"

    item_id, sent = await save(
        pipeline,
        type_name="place",
        document=place_with_area("White Pizza", "Maslak"),
        note=note,
        collection="Food",
    )

    assert sent == [f"{note} · {COLLECTION_MARK} Food"]
    assert (await confirm_output(pipeline, item_id))["collection_included"] is True


async def test_a_non_english_user_gets_the_note_in_the_language_they_last_wrote_in(
    pipeline: Pipeline,
) -> None:
    note = "تم الحفظ: وايت بيتزا، مطعم بيتزا في مسلك"

    item_id, sent = await save(
        pipeline,
        type_name="place",
        document=place_with_area("White Pizza", "Maslak"),
        note=note,
        language="ar",
    )

    assert asked_note_language(pipeline) == "ar"
    assert sent == [note]
    output = await confirm_output(pipeline, item_id)
    assert (output["language"], output["language_choice"]) == ("ar", "user")


async def test_before_the_user_wrote_anything_the_note_is_asked_in_english(
    pipeline: Pipeline,
) -> None:
    item_id, sent = await save(
        pipeline,
        type_name=NONE_OF_THESE,
        document=open_extraction(),
        note="Saved: a review of a sports car",
        language=None,
    )

    assert asked_note_language(pipeline) == "en"
    assert sent == ["Saved: a review of a sports car"]
    output = await confirm_output(pipeline, item_id)
    assert (output["language"], output["language_choice"]) == ("en", "fallback_no_language")


async def test_a_note_the_model_left_out_becomes_a_short_english_note(
    pipeline: Pipeline,
) -> None:
    item_id, sent = await save(
        pipeline,
        type_name="movie",
        document=movie_extraction("Inception"),
        note=None,
        collection="Filmler",
        language="tr",
    )

    assert sent == [f"{FALLBACK_SAVE_NOTE} · {COLLECTION_MARK} Filmler"]
    output = await confirm_output(pipeline, item_id)
    assert output["note_problem"] == "missing"
    assert (output["language"], output["language_choice"]) == ("en", "fallback_no_note")


async def test_a_retry_after_the_extraction_sends_the_note_without_asking_the_model_again(
    pipeline: Pipeline,
) -> None:
    note = "Gespeichert: White Pizza, eine Pizzeria in Maslak"
    pipeline.classifier.content_type = "place"
    pipeline.script(
        transcripts=[transcript("")],
        fallback_transcripts=[transcript("")],
        extractions=[structured_reply(place_with_area("White Pizza", "Maslak"), save_note=note)],
    )
    outage = ModelUnavailableError("synthetic outage", operation="embed", model="fake/embed")
    pipeline.embedder = FakeEmbedder(dimensions=TEST_EMBEDDING_DIMENSION, error=outage)
    user_id = await add_user(pipeline.sessions, language="de")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id, caption=CAPTION))

    with pytest.raises(RetryLaterError):
        await pipeline.indexer().index(user_id, item_id)
    pipeline.embedder = FakeEmbedder(dimensions=TEST_EMBEDDING_DIMENSION)
    await pipeline.indexer().index(user_id, item_id)

    assert [text for _, text in pipeline.messenger.sent] == [note]
    assert len(pipeline.text_model.requests) == 1
    assert (await confirm_output(pipeline, item_id))["language"] == "de"


async def test_a_reply_that_leaves_the_note_key_out_still_saves_and_sends_the_fallback(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.content_type = NONE_OF_THESE
    pipeline.script(
        transcripts=[transcript("")],
        fallback_transcripts=[transcript("")],
        extractions=[reply_without_save_note(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions, language="ar")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id, caption=CAPTION))

    outcome = await pipeline.indexer().index(user_id, item_id)

    assert outcome is IndexOutcome.INDEXED
    assert [text for _, text in pipeline.messenger.sent] == [FALLBACK_SAVE_NOTE]
    assert FALLBACK_SAVE_NOTE == "Saved"
    assert len(pipeline.text_model.requests) == 1
    output = await confirm_output(pipeline, item_id)
    assert output["note_problem"] == "missing"
    assert (output["language"], output["language_choice"]) == ("en", "fallback_no_note")
