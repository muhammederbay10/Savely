"""The failure notice of a failed item never outlives "delete my data" (SAV-39, SAV-46).

These tests need Postgres with PostGIS and pgvector (`TEST_DATABASE_ADMIN_URL`)
and Redis (`TEST_REDIS_URL`). Their writes are committed, so the eraser and the
sender lock the user's row on separate connections. The Send API is a recording
fake. Every id and text is synthetic.
"""

import asyncio
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from arq.connections import ArqRedis
from sqlalchemy import func, select, update

from app.adapters.base import CaptureEvent, ChatMessage
from app.agent.replies.messenger import OutgoingMessage, SendResult
from app.db.deletion import UserDataEraser
from app.db.models import EnrichmentRun, ItemStatus, SavedItem, User
from app.ingestion.erasure import IngestionDataEraser
from app.ingestion.jobs import ArqJobQueue
from app.ingestion.repository import lock_user
from app.ingestion.service import IngestionOutcome, IngestionService
from app.ingestion.session_state import RedisIngestionState
from app.pipeline.recovery.failure_notice import (
    FailureNotice,
    claim_failure_notice,
)
from app.pipeline.recovery.runs import RunStatus, Step, load_item
from tests.pipeline.harness import Pipeline, add_item, add_user
from tests.pipeline.notices import notice_text
from tests.pipeline.support import RecordingMessenger, capture_event
from tests.webhooks import RecordingJobQueue

COLLECTION = "Filmler"
STATE_LIFETIME = timedelta(hours=1)
# Long enough for an erasure that doesn't wait to finish.
ERASURE_WAITS_SECONDS = 0.5
# Bounds on waits that must not block on the send's hold; far longer than they take.
INGESTION_MAX_SECONDS = 5.0
OVERLAP_WAIT_SECONDS = 0.5
HINT_WINDOW_SECONDS = 30
NOTICE = notice_text("tr", COLLECTION)


class PausedMessenger(RecordingMessenger):
    """Records each DM, but holds the first send until the test lets it go."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        self.entered.set()
        await self.release.wait()
        return await super().send(recipient_id, message, last_user_message_at)


@pytest.fixture
def pipeline(committed_pipeline: Pipeline) -> Pipeline:
    return committed_pipeline


@pytest.fixture
def messenger(pipeline: Pipeline) -> Iterator[PausedMessenger]:
    """A paused Send API, always let go: a failed test never leaves a send holding locks."""
    paused = PausedMessenger()
    pipeline.messenger = paused
    yield paused
    paused.release.set()


async def entered_send(messenger: PausedMessenger) -> None:
    await asyncio.wait_for(messenger.entered.wait(), INGESTION_MAX_SECONDS)


def eraser(pipeline: Pipeline, redis: ArqRedis) -> UserDataEraser:
    """The eraser with Postgres, ingestion's Redis state and jobs, and the media store."""
    state = RedisIngestionState(redis, STATE_LIFETIME)
    return UserDataEraser(
        pipeline.sessions, [IngestionDataEraser(state, ArqJobQueue(redis)), pipeline.store]
    )


async def failed_named_item(pipeline: Pipeline) -> FailureNotice:
    """A named item whose indexing failed for good, with its notice claimed."""
    user_id = await add_user(pipeline.sessions, language="tr")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    async with pipeline.sessions() as session, session.begin():
        assert await lock_user(session, user_id)
        await session.execute(
            update(SavedItem)
            .where(SavedItem.id == item_id)
            .values(collection=COLLECTION, status=ItemStatus.FAILED)
        )
        item = await load_item(session, item_id)
        assert item is not None
        claimed = await claim_failure_notice(session, item)
    assert claimed is not None
    return claimed


async def left_of(pipeline: Pipeline, claimed: FailureNotice) -> tuple[int, int, int]:
    """How many of the user's rows, items and step rows are left."""
    async with pipeline.sessions() as session:
        users = await session.scalar(
            select(func.count()).select_from(User).where(User.id == claimed.user_id)
        )
        items = await session.scalar(
            select(func.count()).select_from(SavedItem).where(SavedItem.user_id == claimed.user_id)
        )
        runs = await session.scalar(
            select(func.count())
            .select_from(EnrichmentRun)
            .where(EnrichmentRun.saved_item_id == claimed.saved_item_id)
        )
    return users or 0, items or 0, runs or 0


def new_text(user_id: uuid.UUID) -> ChatMessage:
    return ChatMessage(
        user_id=user_id,
        platform="instagram",
        text="What did i save?",
        message_id=f"mid-synthetic-{uuid.uuid4().hex}",
        received_at=datetime.now(UTC),
    )


def new_share(user_id: uuid.UUID) -> CaptureEvent:
    return capture_event(user_id).model_copy(
        update={
            "source_message_id": f"mid-synthetic-share-{uuid.uuid4().hex}",
            "platform_post_id": f"synthetic-post-{uuid.uuid4().hex}",
            "received_at": datetime.now(UTC),
        }
    )


async def ingestion_state_cleanup(redis: ArqRedis, user_id: uuid.UUID) -> None:
    await RedisIngestionState(redis, STATE_LIFETIME).erase_user(user_id)


async def redis_keys_of(redis: ArqRedis, user_id: uuid.UUID) -> list[bytes]:
    return list(await redis.keys(f"savely:*{user_id}*"))


async def test_a_user_deleted_after_the_claim_gets_no_dm_and_nothing_is_recreated(
    pipeline: Pipeline, ingestion_redis: ArqRedis
) -> None:
    claimed = await failed_named_item(pipeline)
    notifier = pipeline.notifier()
    assert await eraser(pipeline, ingestion_redis).erase(claimed.user_id) == 1
    assert await left_of(pipeline, claimed) == (0, 0, 0)

    await notifier.send(claimed)

    assert pipeline.messenger.sent == []
    assert await left_of(pipeline, claimed) == (0, 0, 0)
    assert await redis_keys_of(ingestion_redis, claimed.user_id) == []


async def test_deletion_waits_for_a_notice_being_sent_and_then_erases_everything(
    pipeline: Pipeline, ingestion_redis: ArqRedis, messenger: PausedMessenger
) -> None:
    claimed = await failed_named_item(pipeline)
    notifier = pipeline.notifier()

    sending = asyncio.create_task(notifier.send(claimed))
    await entered_send(messenger)
    erasing = asyncio.create_task(eraser(pipeline, ingestion_redis).erase(claimed.user_id))
    await asyncio.sleep(ERASURE_WAITS_SECONDS)

    # The send holds the user's row, so the erasure waits for it.
    assert not erasing.done()
    assert await left_of(pipeline, claimed) == (1, 1, 1)
    messenger.release.set()
    await sending
    assert await erasing == 1

    assert [text for _, text in messenger.sent] == [NOTICE]
    assert await left_of(pipeline, claimed) == (0, 0, 0)
    assert await redis_keys_of(ingestion_redis, claimed.user_id) == []
    await notifier.send(claimed)
    assert len(messenger.sent) == 1
    assert await left_of(pipeline, claimed) == (0, 0, 0)


async def test_new_messages_are_ingested_while_a_notice_is_being_sent(
    pipeline: Pipeline, ingestion_redis: ArqRedis, messenger: PausedMessenger
) -> None:
    claimed = await failed_named_item(pipeline)
    notifier = pipeline.notifier()
    jobs = RecordingJobQueue()
    ingestion = IngestionService(
        pipeline.sessions,
        jobs,
        RedisIngestionState(ingestion_redis, STATE_LIFETIME),
        timedelta(seconds=HINT_WINDOW_SECONDS),
    )
    sending = asyncio.create_task(notifier.send(claimed))
    await entered_send(messenger)

    # The send holds the user's row only against "delete my data", not against the webhook.
    text = await asyncio.wait_for(
        ingestion.ingest_chat_message(new_text(claimed.user_id)), INGESTION_MAX_SECONDS
    )
    share = await asyncio.wait_for(
        ingestion.ingest_capture(new_share(claimed.user_id)), INGESTION_MAX_SECONDS
    )

    assert (text, share) == (IngestionOutcome.CHAT_QUEUED, IngestionOutcome.ITEM_SAVED)
    assert not sending.done()
    messenger.release.set()
    await asyncio.wait_for(sending, INGESTION_MAX_SECONDS)
    assert [text for _, text in messenger.sent] == [NOTICE]
    await ingestion_state_cleanup(ingestion_redis, claimed.user_id)


async def test_overlapping_sends_of_one_claim_send_it_once(
    pipeline: Pipeline, messenger: PausedMessenger
) -> None:
    claimed = await failed_named_item(pipeline)
    notifier = pipeline.notifier()

    first = asyncio.create_task(notifier.send(claimed))
    await entered_send(messenger)
    second = asyncio.create_task(notifier.send(claimed))
    # The second waits for the first's claim; it never reaches the Send API meanwhile.
    done, _ = await asyncio.wait({second}, timeout=OVERLAP_WAIT_SECONDS)
    assert done == set()
    messenger.release.set()
    await asyncio.wait_for(asyncio.gather(first, second), INGESTION_MAX_SECONDS)

    assert [text for _, text in messenger.sent] == [NOTICE]
    async with pipeline.sessions() as session:
        status = await session.scalar(
            select(EnrichmentRun.status).where(
                EnrichmentRun.saved_item_id == claimed.saved_item_id,
                EnrichmentRun.step == Step.CONFIRM,
            )
        )
    assert status == RunStatus.DONE


async def test_a_collection_named_after_the_failure_but_before_the_notice_is_in_it(
    pipeline: Pipeline,
) -> None:
    """The chat worker leaves a failed item's label to its notice, which reads it when sent."""
    user_id = await add_user(pipeline.sessions, language="tr")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    async with pipeline.sessions() as session, session.begin():
        assert await lock_user(session, user_id)
        await session.execute(
            update(SavedItem).where(SavedItem.id == item_id).values(status=ItemStatus.FAILED)
        )
        item = await load_item(session, item_id)
        assert item is not None
        claimed = await claim_failure_notice(session, item)
    assert claimed is not None
    async with pipeline.sessions() as session, session.begin():
        await session.execute(
            update(SavedItem).where(SavedItem.id == item_id).values(collection=COLLECTION)
        )

    await pipeline.notifier().send(claimed)

    assert [text for _, text in pipeline.messenger.sent] == [NOTICE]
