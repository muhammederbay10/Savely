"""The video model whenever the text isn't enough, through the whole pipeline (SAV-64).

On 2 Dec three reels with no caption and no speech were saved as "unknown" and
"empty post": two nature reels the decision model took for places, and a
football goal reel with no built-in type. These tests replay those cases on
fake models, with synthetic content, and check that the item gets what the
video showed, can be found by it, and that text which describes a post never
reaches the video model. Decision record 0023.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.search.query import SearchQuery
from app.db.deletion import delete_user_data
from app.db.models import EnrichmentRun, ItemStatus, SavedItem
from app.models.base import EmbeddingResult, GenerationResult
from app.models.errors import ModelCreditsError, ModelUnavailableError
from app.models.fakes import FakeEmbedder, FakeGenerator
from app.pipeline.indexer import TYPE_CHECK, IndexOutcome, RetryLaterError
from app.pipeline.media.tools import MediaProbe
from app.pipeline.recovery.runs import Step
from app.pipeline.steps.classify import NONE_OF_THESE, TYPE_QUESTION_KEY
from tests.agent.retrieval_support import build_retriever
from tests.database import TEST_EMBEDDING_DIMENSION
from tests.pipeline.harness import Pipeline, add_item, add_user, load
from tests.pipeline.support import (
    ESCALATION_MODEL,
    capture_event,
    open_extraction,
    place_extraction,
    structured_reply,
)

SILENT = MediaProbe(has_video=True, has_audio=False, duration_seconds=14)
VIDEO_COST_USD = 0.003


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    pipeline = Pipeline(sessions=session_factory, media_root=tmp_path / "media")
    pipeline.tools.probe_result = SILENT
    return pipeline


def football_goal() -> dict[str, object]:
    return {
        "summary": "A synthetic clip of a player scoring a goal in a football match.",
        "category": "Football Match",
        "tags": ["football", "goal"],
    }


def scenery() -> dict[str, object]:
    """A nature reel's description; the place schema, with no venue."""
    return place_extraction(category="Nature Video", tags=("mountains", "lake"))


FOOTBALL_NOTE = "Saved: a football match video, a goal"
NATURE_NOTE = "Saved: a nature video of a lake in the mountains"


def video_reply(
    document: dict[str, object], *, note: str | None = None, describes_post: bool = True
) -> GenerationResult:
    return structured_reply(
        document,
        save_note=note,
        model=ESCALATION_MODEL,
        cost_usd=VIDEO_COST_USD,
        describes_post=describes_post,
    )


def asked_note_language(model: FakeGenerator) -> str:
    content = model.requests[0].messages[1].content
    assert isinstance(content, list)
    return str(content[-1]).split("\n", 1)[0].removeprefix("note_language=")


async def runs_of(pipeline: Pipeline, item_id: object) -> dict[str, EnrichmentRun]:
    async with pipeline.sessions() as session:
        rows = await session.execute(
            select(EnrichmentRun).where(EnrichmentRun.saved_item_id == item_id)
        )
        return {run.step: run for run in rows.scalars()}


class SummaryOutageOnce(FakeEmbedder):
    """Fails the first time it is asked to embed the scenery summary, as the embed step does."""

    def __init__(self, dimensions: int) -> None:
        super().__init__(dimensions)
        self.failed = False

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        if not self.failed and scenery()["summary"] in texts:
            self.failed = True
            raise ModelUnavailableError("synthetic outage", operation="embed", model="fake/e")
        return await super().embed(texts)


def type_questions(pipeline: Pipeline) -> int:
    return pipeline.classifier.asked_keys().count(TYPE_QUESTION_KEY)


async def test_a_football_reel_with_no_text_is_saved_as_what_the_video_shows(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.script(escalations=[video_reply(football_goal(), note=FOOTBALL_NOTE)])
    user_id = await add_user(pipeline.sessions, language="en")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    caplog.set_level(logging.INFO, logger="app.pipeline")

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.INDEXED

    item = await load(pipeline.sessions, item_id)
    assert (item.type, item.category, item.tags) == (None, "football match", ["football", "goal"])
    assert item.summary == football_goal()["summary"]
    assert pipeline.text_model.requests == []
    assert len(pipeline.escalation_model.requests) == 1
    # Untyped stays untyped: no type check.
    assert type_questions(pipeline) == 1
    runs = await runs_of(pipeline, item_id)
    assert runs["extract"].output["escalation_reason"] == "no_text"
    assert runs["extract"].output["kept_escalation"] is True
    assert runs["normalize"].output[TYPE_CHECK] is None
    # The video model, answering alone, wrote the note in the user's language.
    assert asked_note_language(pipeline.escalation_model) == "en"
    assert pipeline.messenger.sent[0][1] == FOOTBALL_NOTE
    indexed = next(record for record in caplog.records if record.message == "saved_item_indexed")
    assert indexed.escalation_reason == "no_text"
    # The video model and the decisions (the type, then the vocabulary's); no text model.
    decisions = len(pipeline.classifier.calls) * pipeline.classifier.cost_usd  # type: ignore[operator]
    assert indexed.cost_usd == pytest.approx(VIDEO_COST_USD + decisions)


async def test_a_nature_reel_typed_place_drops_the_type_and_is_found_by_its_category(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.classifier.checked_type = NONE_OF_THESE
    pipeline.script(escalations=[video_reply(scenery(), note=NATURE_NOTE)])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.INDEXED

    item = await load(pipeline.sessions, item_id)
    assert (item.type, item.category, item.tags) == (None, "nature video", ["mountains", "lake"])
    assert item.summary == scenery()["summary"]
    # Only the shared fields stay: no empty list of venues on an untyped item.
    assert item.fields == {}
    assert pipeline.text_model.requests == []
    assert len(pipeline.escalation_model.requests) == 1
    assert type_questions(pipeline) == 2
    check = (await runs_of(pipeline, item_id))["normalize"].output[TYPE_CHECK]
    assert (check["kept"], check["choice"]) == (False, NONE_OF_THESE)
    # Dropping the type keeps the note the video model wrote.
    assert pipeline.messenger.sent[0][1] == NATURE_NOTE
    retriever = build_retriever()
    async with pipeline.sessions() as session:
        by_category = await retriever.search(
            session, SearchQuery(user_id=user_id, category="nature video")
        )
        as_place = await retriever.search(session, SearchQuery(user_id=user_id, type="place"))
    assert [hit.item_id for hit in by_category.hits] == [item_id]
    assert item_id not in [hit.item_id for hit in as_place.hits]


async def test_a_place_the_check_confirms_keeps_its_type_and_unnamed_venue(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.content_type = "place"
    seen = place_extraction(category="Restaurant", tags=("korean barbecue",))
    seen["entities"] = [{"name": None, "area_hint": "Moda", "cuisine": "korean barbecue"}]
    pipeline.script(escalations=[video_reply(seen)])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    await pipeline.indexer().index(user_id, item_id)

    item = await load(pipeline.sessions, item_id)
    assert (item.type, item.category) == ("place", "restaurant")
    assert item.fields["entities"] == [
        {"name": None, "area_hint": "Moda", "cuisine": "korean barbecue"}
    ]
    check = (await runs_of(pipeline, item_id))["normalize"].output[TYPE_CHECK]
    assert check["kept"] is True


async def test_a_caption_that_describes_the_post_never_reaches_the_video_model(
    pipeline: Pipeline,
) -> None:
    pipeline.script(extractions=[structured_reply(open_extraction("car review", ("bmw",)))])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(
        pipeline.sessions, pipeline, capture_event(user_id, caption="Synthetic M3 review")
    )

    await pipeline.indexer().index(user_id, item_id)

    assert len(pipeline.text_model.requests) == 1
    assert pipeline.escalation_model.requests == []
    assert type_questions(pipeline) == 1
    runs = await runs_of(pipeline, item_id)
    assert runs["extract"].output["escalation"] == "not_needed"
    assert runs["extract"].output["escalation_reason"] is None


async def test_a_failed_type_check_is_tried_again_without_another_video_call(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.classifier.checked_type = NONE_OF_THESE

    async def fail_the_next_call() -> None:
        async def fail() -> None:
            raise ModelUnavailableError("synthetic outage", operation="decide", model="fake/d")

        pipeline.classifier.before_decide = fail

    # The first call is classify; the hook it runs makes the second, the type check, fail.
    pipeline.classifier.before_decide = fail_the_next_call
    pipeline.script(escalations=[video_reply(scenery())])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    indexer = pipeline.indexer()

    with pytest.raises(RetryLaterError) as raised:
        await indexer.index(user_id, item_id)

    assert raised.value.step is Step.NORMALIZE
    first_try = await runs_of(pipeline, item_id)
    assert first_try["extract"].status == "done"
    assert first_try["normalize"].status == "failed"
    assert (await load(pipeline.sessions, item_id)).type == "place"

    assert await indexer.index(user_id, item_id) is IndexOutcome.INDEXED

    assert len(pipeline.escalation_model.requests) == 1
    assert type_questions(pipeline) == 3  # classify once, the check twice
    item = await load(pipeline.sessions, item_id)
    assert (item.type, item.category, item.status) == (None, "nature video", ItemStatus.DONE)


async def test_a_resumed_job_keeps_the_type_the_check_dropped(pipeline: Pipeline) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.classifier.checked_type = NONE_OF_THESE
    pipeline.script(escalations=[video_reply(scenery())])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    # The embed step fails once, after normalize has recorded the dropped type.
    pipeline.embedder = SummaryOutageOnce(dimensions=TEST_EMBEDDING_DIMENSION)
    indexer = pipeline.indexer()

    with pytest.raises(RetryLaterError) as raised:
        await indexer.index(user_id, item_id)
    assert raised.value.step is Step.EMBED
    assert await indexer.index(user_id, item_id) is IndexOutcome.INDEXED

    assert type_questions(pipeline) == 2
    assert (await load(pipeline.sessions, item_id)).type is None


async def test_out_of_credits_at_the_video_model_fails_the_item_without_a_text_call(
    pipeline: Pipeline,
) -> None:
    pipeline.script(
        escalations=[
            ModelCreditsError(
                "generate with fake/escalation failed: HTTP 402",
                operation="generate",
                model=ESCALATION_MODEL,
                status=402,
            )
        ]
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.FAILED

    assert pipeline.text_model.requests == []
    assert len(pipeline.escalation_model.requests) == 1
    assert (await runs_of(pipeline, item_id))["extract"].status == "failed"


async def test_stored_media_that_is_gone_is_retried_not_saved_as_empty(pipeline: Pipeline) -> None:
    pipeline.script(escalations=[video_reply(football_goal())])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    erase = pipeline.store.erase_item

    async def lose_the_media() -> None:
        await erase(user_id, item_id)

    # Classify reads the media first; it is gone when the video model needs it.
    pipeline.classifier.before_decide = lose_the_media

    with pytest.raises(RetryLaterError) as raised:
        await pipeline.indexer().index(user_id, item_id)

    assert raised.value.step is Step.EXTRACT
    assert pipeline.text_model.requests == []
    assert pipeline.escalation_model.requests == []
    assert (await load(pipeline.sessions, item_id)).category is None


async def test_deleting_the_user_during_the_type_check_stores_nothing(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.classifier.checked_type = NONE_OF_THESE
    pipeline.script(escalations=[video_reply(scenery())])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    async def delete_at_the_next_call() -> None:
        async def delete() -> None:
            async with pipeline.sessions() as session, session.begin():
                await delete_user_data(session, user_id, pipeline.store)

        pipeline.classifier.before_decide = delete

    pipeline.classifier.before_decide = delete_at_the_next_call

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.GONE

    async with pipeline.sessions() as session:
        assert await session.get(SavedItem, item_id) is None
    assert not (pipeline.media_root / str(user_id)).exists()
    assert pipeline.messenger.sent == []
