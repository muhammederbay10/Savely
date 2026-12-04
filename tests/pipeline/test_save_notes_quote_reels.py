"""Each note about a save quotes its own reel, whatever order the saves finish in (SAV-41).

Saving takes long enough that a user who shares several reels in a row gets
their notes later, one after another. Each note replies to the message its
item was saved with, so Instagram shows the right reel above it.

These tests need Postgres with PostGIS and pgvector (`TEST_DATABASE_ADMIN_URL`).
The Send API is a recording fake. Every id and text is synthetic, except the
collection save's message id, which comes from a recorded, anonymized webhook.
"""

import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.instagram import InstagramShare, parse_webhook
from app.db.models import EnrichmentRun
from app.pipeline.indexer import IndexOutcome
from tests.agent.support import build_messenger, json_response, sent
from tests.pipeline.harness import Pipeline, add_item, add_user
from tests.pipeline.notices import notice_text
from tests.pipeline.support import (
    SAVE_NOTE,
    capture_event,
    open_extraction,
    structured_reply,
    transcript,
)

REELS_IN_A_ROW = 3
COLLECTION_SAVE_WEBHOOK = (
    Path(__file__).parents[1] / "fixtures" / "webhooks" / "instagram_collection_save_reel_1.json"
)


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


def collection_save_message_id() -> str:
    (share,) = parse_webhook(COLLECTION_SAVE_WEBHOOK.read_bytes())
    assert isinstance(share, InstagramShare)
    return share.message_id


async def confirm_output(pipeline: Pipeline, item_id: uuid.UUID) -> dict[str, object]:
    async with pipeline.sessions() as session:
        run = (
            await session.execute(
                select(EnrichmentRun).where(
                    EnrichmentRun.saved_item_id == item_id, EnrichmentRun.step == "confirm"
                )
            )
        ).scalar_one()
    assert run.output is not None
    return dict(run.output)


async def test_three_reels_in_a_row_each_get_a_confirmation_quoting_their_own_reel(
    pipeline: Pipeline,
) -> None:
    pipeline.script(
        transcripts=[transcript("")] * REELS_IN_A_ROW,
        fallback_transcripts=[transcript("")] * REELS_IN_A_ROW,
        extractions=[structured_reply(open_extraction())] * REELS_IN_A_ROW,
    )
    user_id = await add_user(pipeline.sessions)
    events = [capture_event(user_id, caption="Synthetic car review") for _ in range(REELS_IN_A_ROW)]
    events[1] = events[1].model_copy(update={"source_message_id": collection_save_message_id()})
    item_ids = [await add_item(pipeline.sessions, pipeline, event) for event in events]

    # The last share finishes first, as a shorter reel would.
    for item_id in reversed(item_ids):
        await pipeline.indexer().index(user_id, item_id)

    assert pipeline.messenger.replied_to == [event.source_message_id for event in reversed(events)]
    assert [text for _, text in pipeline.messenger.sent] == [SAVE_NOTE] * 3
    for item_id in item_ids:
        assert (await confirm_output(pipeline, item_id))["quote"] == "quoted"


async def test_the_notice_of_a_failed_save_quotes_its_reel(pipeline: Pipeline) -> None:
    user_id = await add_user(pipeline.sessions)
    event = capture_event(user_id, media_url=None)
    item_id = await add_item(pipeline.sessions, pipeline, event, collection="Food")

    outcome = await pipeline.indexer().index(user_id, item_id)

    assert outcome is IndexOutcome.FAILED
    assert [text for _, text in pipeline.messenger.sent] == [notice_text("en", "Food")]
    assert pipeline.messenger.replied_to == [event.source_message_id]
    assert (await confirm_output(pipeline, item_id))["quote"] == "quoted"


async def test_a_failure_notice_whose_quote_is_refused_is_sent_once_as_a_plain_message(
    pipeline: Pipeline,
) -> None:
    under_test = build_messenger(
        [json_response("synthetic_error_invalid_parameter.json", 400), sent()]
    )
    pipeline.messenger = under_test.messenger  # type: ignore[assignment]
    user_id = await add_user(pipeline.sessions)
    event = capture_event(user_id, media_url=None)
    item_id = await add_item(pipeline.sessions, pipeline, event)

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.FAILED

    bodies = under_test.api.bodies()
    assert [body.get("reply_to") for body in bodies] == [  # type: ignore[attr-defined]
        {"mid": event.source_message_id},
        None,
    ]
    assert (await confirm_output(pipeline, item_id))["quote"] == "refused_sent_plain"
