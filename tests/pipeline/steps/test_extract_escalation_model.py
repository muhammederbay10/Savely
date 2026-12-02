"""`Extractor.ask_escalation_model`: the escalation request alone, as the SAV-61 spike sends it.

The live pipeline never calls it. These tests pin it to the request `extract` sends.
"""

import uuid
from pathlib import Path

import pytest

from app.models.base import Image, Message, Video
from app.models.errors import ModelUnavailableError
from app.models.fakes import FakeGenerator
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.steps.extract import Escalation, ExtractionOutputError, Extractor, PostText
from app.pipeline.steps.fetch import MediaKind, StoredMedia
from app.types.base import Extraction
from app.types.registry import CONTENT_TYPES
from tests.pipeline.support import (
    ESCALATION_MODEL,
    TEST_PROMPTS,
    open_extraction,
    place_extraction,
    structured_reply,
    study_extraction,
)

POST = PostText(caption="synthetic caption", collection="Food", transcript="synthetic words")
VIDEO = Video(data=b"synthetic video", mime_type="video/mp4")
ESCALATION_SYSTEM = TEST_PROMPTS.extraction_system + "\n\n" + TEST_PROMPTS.escalation_system


def extractor(tmp_path: Path, text: FakeGenerator, escalation: FakeGenerator) -> Extractor:
    return Extractor(
        text,
        escalation,
        CONTENT_TYPES,
        TEST_PROMPTS,
        LocalMediaStore(tmp_path),
        temperature=0.0,
        max_output_tokens=800,
    )


async def test_only_the_escalation_model_gets_the_wording_post_media_and_schema(
    tmp_path: Path,
) -> None:
    text = FakeGenerator([])
    escalation = FakeGenerator(
        [structured_reply(place_extraction(("Example Roasters", "coffee")), cost_usd=0.001)]
    )

    extraction, model, costs = await extractor(tmp_path, text, escalation).ask_escalation_model(
        "place", POST, [VIDEO]
    )

    assert text.requests == []
    (request,) = escalation.requests
    assert request.messages[0] == Message(role="system", content=ESCALATION_SYSTEM)
    assert request.messages[1].content == [
        "collection=Food\ncaption=synthetic caption\ntranscript=synthetic words",
        VIDEO,
    ]
    assert request.output_schema is not None
    assert (
        request.output_schema.schema == CONTENT_TYPES.extraction_schema("place").model_json_schema()
    )
    assert (request.temperature, request.max_output_tokens) == (0.0, 800)
    assert extraction.model_dump(mode="json")["entities"][0]["name"] == "Example Roasters"
    assert model == "fake/text"
    assert (costs.cost_usd, costs.calls, costs.unpriced_calls) == (0.001, 1, 0)


async def test_frames_go_to_the_model_in_order_after_the_text(tmp_path: Path) -> None:
    frames: list[Video | Image] = [
        Image(data=bytes([index]), mime_type="image/jpeg") for index in range(3)
    ]
    escalation = FakeGenerator([structured_reply(place_extraction(), model=ESCALATION_MODEL)])

    await extractor(tmp_path, FakeGenerator([]), escalation).ask_escalation_model(
        "place", POST, frames
    )

    assert escalation.requests[0].messages[1].content[1:] == frames


async def test_a_post_without_a_type_gets_the_shared_schema(tmp_path: Path) -> None:
    escalation = FakeGenerator([structured_reply(open_extraction(), model=ESCALATION_MODEL)])

    extraction, _, _ = await extractor(
        tmp_path, FakeGenerator([]), escalation
    ).ask_escalation_model(None, POST, [VIDEO])

    output_schema = escalation.requests[0].output_schema
    assert output_schema is not None
    assert output_schema.schema == Extraction.model_json_schema()
    assert type(extraction) is Extraction


async def test_a_reply_that_breaks_the_schema_is_an_output_error(tmp_path: Path) -> None:
    escalation = FakeGenerator([structured_reply({"category": "cafe"}, model=ESCALATION_MODEL)])

    with pytest.raises(ExtractionOutputError):
        await extractor(tmp_path, FakeGenerator([]), escalation).ask_escalation_model(
            "place", POST, [VIDEO]
        )


async def test_a_failed_call_is_raised_as_it_is(tmp_path: Path) -> None:
    failure = ModelUnavailableError(
        "generate with fake/escalation failed: HTTP 503",
        operation="generate",
        model=ESCALATION_MODEL,
        status=503,
    )

    with pytest.raises(ModelUnavailableError):
        await extractor(tmp_path, FakeGenerator([]), FakeGenerator([failure])).ask_escalation_model(
            "place", POST, [VIDEO]
        )


async def test_its_request_is_exactly_the_one_extract_sends_to_the_video_model(
    tmp_path: Path,
) -> None:
    store = LocalMediaStore(tmp_path)
    key = await store.put(uuid.uuid4(), uuid.uuid4(), "video.mp4", b"synthetic video")
    stored = StoredMedia(kind=MediaKind.VIDEO, media_key=key, still_key=key)
    reply = structured_reply(place_extraction(("Example Roasters", None)), model=ESCALATION_MODEL)
    through_extract = FakeGenerator([reply])
    nothing_named = FakeGenerator([structured_reply(place_extraction())])
    alone = FakeGenerator([reply])

    result = await Extractor(
        nothing_named,
        through_extract,
        CONTENT_TYPES,
        TEST_PROMPTS,
        store,
        temperature=0.0,
        max_output_tokens=800,
    ).extract("place", POST, stored)
    await extractor(tmp_path, FakeGenerator([]), alone).ask_escalation_model(
        "place", POST, [Video(data=b"synthetic video", mime_type=stored.mime_type or "")]
    )

    assert result.escalation is Escalation.FOUND
    assert alone.requests == through_extract.requests


async def test_a_type_without_a_resolver_can_be_asked_too(tmp_path: Path) -> None:
    escalation = FakeGenerator([structured_reply(study_extraction(), model=ESCALATION_MODEL)])

    await extractor(tmp_path, FakeGenerator([]), escalation).ask_escalation_model(
        "study", POST, [VIDEO]
    )

    output_schema = escalation.requests[0].output_schema
    assert output_schema is not None
    assert output_schema.schema == CONTENT_TYPES.extraction_schema("study").model_json_schema()
