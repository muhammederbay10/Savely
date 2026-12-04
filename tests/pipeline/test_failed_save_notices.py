"""A save that fails for good gets one short notice, in the user's language (SAV-46).

On 26 Nov 2026 six reels failed to save while OpenRouter was out of credits,
and the user heard nothing: only an item with a collection got a message, and
that one said "Saved to Food". Now whatever marks an item `failed` (the
indexer or the stuck-item sweeper) sends one notice written by the text model,
quoting the reel, which names the collection when the user gave one and never
says the post was saved (decision record 0018).

These tests need Postgres with PostGIS and pgvector (`TEST_DATABASE_ADMIN_URL`)
and Redis (`TEST_REDIS_URL`). Their writes are committed, so the eraser can
lock the user's row on its own connection. The text model is a fake
(`tests/pipeline/notices.py`); every id and text is synthetic.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator
from datetime import datetime, timedelta

import pytest
from arq.connections import ArqRedis
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from app.agent.replies.messenger import OutgoingMessage, SendResult
from app.agent.replies.templates import EMERGENCY_ERROR_TEXT
from app.db.deletion import UserDataEraser
from app.db.models import EnrichmentRun, ItemStatus, SavedItem, User
from app.ingestion.erasure import IngestionDataEraser
from app.ingestion.jobs import ArqJobQueue
from app.ingestion.session_state import RedisIngestionState
from app.models.base import GenerationRequest, GenerationResult
from app.models.errors import ModelCreditsError, ModelUnavailableError
from app.pipeline.indexer import IndexOutcome
from tests.agent.support import NOW, build_messenger
from tests.pipeline.conftest import hold_owner_lock
from tests.pipeline.harness import MAX_TRIES, Pipeline, add_item, add_user, load
from tests.pipeline.notices import NoticeModel, notice_text
from tests.pipeline.recovery.test_sweeper import STALE_AFTER, sweeper
from tests.pipeline.support import RecordingMessenger, capture_event
from tests.pipeline.test_worker_deadline import age

COLLECTION = "Filmler"
STATE_LIFETIME = timedelta(hours=1)
# Bounds on waits; far longer than the work takes.
SEND_STARTS_SECONDS = 5.0
ERASURE_WAITS_SECONDS = 0.5
# What the user must never be told about a failed save.
SAVED_WORDING = ("Saved to", "koleksiyonuna kaydedildi")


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
def paused(pipeline: Pipeline) -> Iterator[PausedMessenger]:
    """A paused Send API, always let go: a failed test never leaves a send holding locks."""
    messenger = PausedMessenger()
    pipeline.messenger = messenger
    yield messenger
    messenger.release.set()


def notices(pipeline: Pipeline) -> list[str]:
    return [text for _, text in pipeline.messenger.sent]


async def item_that_fails(
    pipeline: Pipeline, *, language: str | None = "tr", collection: str | None = None
) -> tuple[uuid.UUID, uuid.UUID, str]:
    """An item with nothing to index (no media, no caption), so its first run fails it."""
    user_id = await add_user(pipeline.sessions, language=language)
    event = capture_event(user_id, media_url=None)
    item_id = await add_item(pipeline.sessions, pipeline, event, collection=collection)
    assert event.source_message_id is not None
    return user_id, item_id, event.source_message_id


async def confirm_run(pipeline: Pipeline, item_id: uuid.UUID) -> EnrichmentRun | None:
    async with pipeline.sessions() as session:
        return (
            await session.execute(
                select(EnrichmentRun).where(
                    EnrichmentRun.saved_item_id == item_id, EnrichmentRun.step == "confirm"
                )
            )
        ).scalar_one_or_none()


async def set_attempts(pipeline: Pipeline, item_id: uuid.UUID, attempts: int) -> None:
    async with pipeline.sessions() as session, session.begin():
        await session.execute(
            update(SavedItem).where(SavedItem.id == item_id).values(indexing_attempts=attempts)
        )


# --- 1. A failed save without a collection gets one notice ---------------------------


async def test_a_failed_save_without_a_collection_gets_one_notice_quoting_its_reel(
    pipeline: Pipeline,
) -> None:
    user_id, item_id, share_id = await item_that_fails(pipeline, language="tr")

    outcome = await pipeline.indexer().index(user_id, item_id)

    assert outcome is IndexOutcome.FAILED
    assert notices(pipeline) == [notice_text("tr")]
    assert pipeline.messenger.replied_to == [share_id]
    # The model is told the language and the collection, and nothing about the failure.
    (request,) = pipeline.notice_model.requests
    assert request.messages[-1].content == "Language: tr\nCollection: (none)"
    assert "NothingToIndex" not in " ".join(str(m.content) for m in request.messages)
    run = await confirm_run(pipeline, item_id)
    assert run is not None and run.status == "done"
    assert run.output is not None
    assert (run.output["after_failure"], run.output["collection_included"]) == (True, False)


async def credits_at_classify(pipeline: Pipeline) -> None:
    async def run_out_of_credits() -> None:
        raise ModelCreditsError(
            "decide with fake/model failed: HTTP 402", operation="decide", model="fake/model"
        )

    pipeline.classifier.before_decide = run_out_of_credits


async def outage_at_classify(pipeline: Pipeline) -> None:
    async def outage() -> None:
        raise ModelUnavailableError("synthetic outage", operation="decide", model="fake/model")

    pipeline.classifier.before_decide = outage


@pytest.mark.parametrize(
    ("break_it", "attempts", "max_tries"),
    [
        pytest.param(credits_at_classify, 0, MAX_TRIES, id="out-of-credits"),
        pytest.param(outage_at_classify, MAX_TRIES - 1, MAX_TRIES, id="last-try-fails"),
        pytest.param(None, MAX_TRIES, MAX_TRIES, id="tries-spent"),
    ],
)
async def test_every_way_the_indexer_fails_an_item_for_good_sends_one_notice(
    pipeline: Pipeline,
    break_it: Callable[[Pipeline], Awaitable[None]] | None,
    attempts: int,
    max_tries: int,
) -> None:
    user_id = await add_user(pipeline.sessions, language="es")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    await set_attempts(pipeline, item_id, attempts)
    if break_it is not None:
        await break_it(pipeline)

    outcome = await pipeline.indexer(max_tries=max_tries).index(user_id, item_id)

    assert outcome is IndexOutcome.FAILED
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.FAILED
    assert notices(pipeline) == [notice_text("es")]


# --- 2. With a collection: one combined notice, never "Saved to" -----------------------


async def test_a_failed_save_with_a_collection_gets_one_combined_notice(
    pipeline: Pipeline,
) -> None:
    user_id, item_id, _ = await item_that_fails(pipeline, language="tr", collection=COLLECTION)

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.FAILED

    assert notices(pipeline) == [notice_text("tr", COLLECTION)]
    assert not any(saved in notices(pipeline)[0] for saved in SAVED_WORDING)
    run = await confirm_run(pipeline, item_id)
    assert run is not None and run.output is not None
    assert run.output["collection_included"] is True


# --- 3. The sweeper's path --------------------------------------------------------------


@pytest.mark.parametrize("collection", [None, "Food"])
async def test_an_item_the_sweeper_fails_gets_one_notice(
    pipeline: Pipeline, job_queue: ArqJobQueue, collection: str | None
) -> None:
    user_id = await add_user(pipeline.sessions, language=None)
    event = capture_event(user_id)
    item_id = await add_item(pipeline.sessions, pipeline, event, collection=collection)
    await set_attempts(pipeline, item_id, MAX_TRIES)
    await age(pipeline, item_id, STALE_AFTER + timedelta(minutes=1))

    first = await sweeper(pipeline, job_queue).sweep()
    second = await sweeper(pipeline, job_queue).sweep()

    assert (first.failed, second.failed) == (1, 0)
    # No language known yet: English, as for every other message (SAV-14).
    assert notices(pipeline) == [notice_text("en", collection)]
    assert pipeline.messenger.replied_to == [event.source_message_id]


# --- 4. Never twice ----------------------------------------------------------------------


async def test_a_failed_item_is_never_notified_twice(
    pipeline: Pipeline, job_queue: ArqJobQueue
) -> None:
    user_id, item_id, _ = await item_that_fails(pipeline, collection=COLLECTION)

    first = await pipeline.indexer().index(user_id, item_id)
    again = await pipeline.indexer().index(user_id, item_id)
    await age(pipeline, item_id, STALE_AFTER + timedelta(minutes=1))
    swept = await sweeper(pipeline, job_queue).sweep()

    assert (first, again, swept.failed) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING, 0)
    assert notices(pipeline) == [notice_text("tr", COLLECTION)]
    assert len(pipeline.notice_model.requests) == 1


# --- 5. The reply window -----------------------------------------------------------------


async def test_a_notice_past_the_reply_window_is_not_sent_and_is_recorded_as_skipped(
    pipeline: Pipeline,
) -> None:
    under_test = build_messenger([])
    pipeline.messenger = under_test.messenger  # type: ignore[assignment]
    user_id, item_id, _ = await item_that_fails(pipeline)
    async with pipeline.sessions() as session, session.begin():
        await session.execute(
            update(SavedItem)
            .where(SavedItem.id == item_id)
            .values(saved_at=NOW - timedelta(days=2))
        )

    first = await pipeline.indexer().index(user_id, item_id)
    again = await pipeline.indexer().index(user_id, item_id)

    assert (first, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    assert under_test.api.bodies() == []
    run = await confirm_run(pipeline, item_id)
    assert run is not None and run.output is not None
    assert (run.status, run.output["status"]) == ("skipped", "outside_reply_window")


# --- 6. "Delete my data" never races the notice ----------------------------------------


def eraser(pipeline: Pipeline, redis: ArqRedis) -> UserDataEraser:
    state = RedisIngestionState(redis, STATE_LIFETIME)
    return UserDataEraser(
        pipeline.sessions, [IngestionDataEraser(state, ArqJobQueue(redis)), pipeline.store]
    )


async def rows_left(pipeline: Pipeline, user_id: uuid.UUID) -> tuple[int, int]:
    async with pipeline.sessions() as session:
        users = await session.scalar(
            select(func.count()).select_from(User).where(User.id == user_id)
        )
        items = await session.scalar(
            select(func.count()).select_from(SavedItem).where(SavedItem.user_id == user_id)
        )
    return users or 0, items or 0


async def test_deletion_waits_for_a_notice_being_sent_then_erases_everything(
    pipeline: Pipeline, ingestion_redis: ArqRedis, paused: PausedMessenger
) -> None:
    user_id, item_id, _ = await item_that_fails(pipeline)

    indexing = asyncio.create_task(pipeline.indexer().index(user_id, item_id))
    await asyncio.wait_for(paused.entered.wait(), SEND_STARTS_SECONDS)
    erasing = asyncio.create_task(eraser(pipeline, ingestion_redis).erase(user_id))
    await asyncio.sleep(ERASURE_WAITS_SECONDS)

    # The notice holds the user's row, so the erasure waits for it.
    assert not erasing.done()
    assert await rows_left(pipeline, user_id) == (1, 1)
    paused.release.set()
    assert await indexing is IndexOutcome.FAILED
    assert await erasing == 1

    assert notices(pipeline) == [notice_text("tr")]
    assert await rows_left(pipeline, user_id) == (0, 0)


# --- The notice's wording never uses up the time left to send it (review of 42fc163) ---

# The failure must be recorded and the notice sent within this; the wording may
# take NOTICE_TIMEOUT of it, the rest is kept for sending.
RECORDING_SECONDS = 1.0
NOTICE_TIMEOUT = 0.8
# How long "delete my data" (or another writer) holds the owner's row when the
# failure is recorded: longer than RECORDING_SECONDS - NOTICE_TIMEOUT.
OWNER_LOCKED_SECONDS = 0.5


class SilentNoticeModel(NoticeModel):
    """A text model that never answers, as a stalled provider."""

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def test_wording_that_stalls_after_a_slow_recording_still_leaves_time_for_the_fallback(
    pipeline: Pipeline, committed_engine: AsyncEngine
) -> None:
    pipeline.notice_model = SilentNoticeModel()
    user_id = await add_user(pipeline.sessions, language="tr")
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    locked = asyncio.Event()
    holds: list[asyncio.Task[None]] = []

    async def lock_owner_then_fail() -> None:
        # The owner's row is locked when the job records the failure, so the
        # recording allowance is partly used up before the notice is written.
        holds.append(
            asyncio.create_task(
                hold_owner_lock(committed_engine, user_id, OWNER_LOCKED_SECONDS, locked)
            )
        )
        await locked.wait()
        raise ModelUnavailableError("synthetic outage", operation="decide", model="fake/model")

    pipeline.classifier.before_decide = lock_owner_then_fail

    outcome = await pipeline.indexer(
        max_tries=1,
        failure_recording_seconds=RECORDING_SECONDS,
        notice_timeout_seconds=NOTICE_TIMEOUT,
    ).index(user_id, item_id)
    await asyncio.gather(*holds)

    assert outcome is IndexOutcome.FAILED
    assert notices(pipeline) == [EMERGENCY_ERROR_TEXT]
    run = await confirm_run(pipeline, item_id)
    assert run is not None and run.output is not None
    assert (run.status, run.output["notice_source"]) == ("done", "generic_error")
