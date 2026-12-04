"""One deadline per run, enforced by the real arq worker, and what the sweeper repairs after it.

A run's budget (`INDEXING_RUN_DEADLINE_SECONDS`) starts before the payload is
read, so a slow start-up uses it up too. Recording a failure then has its own
allowance, and a clean-up reserve is kept free; arq's own limit is longer than
all three. What a job can't write (the owner's row stays locked), the
stuck-item sweeper repairs later from Postgres. The tests hold the owner's row
lock from another connection, as "delete my data" does. The start/retry and
sweep tests release it at a point they choose (a run starting, a worker
stopping); the delayed-start test holds it for a fixed 1.2 s. The runs still
have real deadlines, so a run that should get through must finish inside its
budget.

These tests need Postgres with PostGIS and pgvector (`TEST_DATABASE_ADMIN_URL`)
and Redis (`TEST_REDIS_URL`).
"""

import asyncio
import contextlib
import signal
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import timedelta
from typing import Any, Final

import pytest
from arq.connections import ArqRedis
from arq.jobs import Job
from arq.worker import Worker
from sqlalchemy import URL, func, update
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.adapters.base import CaptureEvent
from app.config.base import Settings
from app.db.models import ItemStatus, SavedItem
from app.ingestion.jobs import INDEX_SAVED_ITEM_JOB, INDEXING_QUEUE, ArqJobQueue, index_job_id
from app.models.base import GenerationRequest, GenerationResult
from app.models.errors import ModelUnavailableError
from app.models.fakes import FakeGenerator
from app.pipeline.indexer import ItemIndexer
from app.pipeline.worker import WorkerResources, build_worker
from tests.pipeline.conftest import OwnerLock, hold_owner_lock
from tests.pipeline.harness import IdleSweeper, MemoryPayloads, Pipeline, add_item, add_user, load
from tests.pipeline.support import (
    capture_event,
    open_extraction,
    pipeline_settings,
    structured_reply,
    transcript,
)


@pytest.fixture
async def committed_engine(migrated_database_url: URL) -> AsyncIterator[AsyncEngine]:
    """The committed pipeline's engine, with a connection pool as the app's has.

    A run opens a short transaction for its start and for every step. With a
    new connection for each, as the shared fixture makes, a run that nothing
    holds up used half or more of a 0.4 s budget (SAV-60).
    """
    engine = create_async_engine(migrated_database_url)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def pipeline(committed_pipeline: Pipeline) -> Pipeline:
    return committed_pipeline


async def no_close() -> None:
    return None


def startup_with(indexer: ItemIndexer) -> Callable[[dict[str, Any]], Awaitable[None]]:
    async def startup(ctx: dict[str, Any]) -> None:
        ctx["indexing_resources"] = WorkerResources(
            indexer=indexer,
            sweeper=IdleSweeper(),  # type: ignore[arg-type]
            retry_delay_seconds=0.01,
            close=no_close,
        )

    return startup


def burst_worker(
    settings: Settings,
    redis: ArqRedis,
    indexer: ItemIndexer,
    *,
    max_tries: int,
    run_deadline_seconds: float,
    recording_seconds: float,
    cleanup_reserve_seconds: float,
    job_timeout_seconds: float,
) -> Worker:
    """Build the app's worker, to run until its queue is empty."""
    worker_settings = pipeline_settings(
        indexing_max_tries=max_tries,
        indexing_run_deadline_seconds=run_deadline_seconds,
        indexing_failure_recording_seconds=recording_seconds,
        indexing_cleanup_reserve_seconds=cleanup_reserve_seconds,
        # The reserve must cover stopping a media tool twice over.
        media_tool_stop_timeout_seconds=cleanup_reserve_seconds / 2,
        indexing_job_timeout_seconds=job_timeout_seconds,
    )
    # The worker borrows the fixture's Redis client, which the fixture closes.
    return build_worker(
        settings, worker_settings, on_startup=startup_with(indexer), redis_pool=redis, burst=True
    )


async def run_burst_worker(
    settings: Settings,
    redis: ArqRedis,
    indexer: ItemIndexer,
    *,
    max_tries: int,
    run_deadline_seconds: float,
    recording_seconds: float,
    cleanup_reserve_seconds: float,
    job_timeout_seconds: float,
) -> None:
    """Run the app's worker until its queue is empty."""
    worker = burst_worker(
        settings,
        redis,
        indexer,
        max_tries=max_tries,
        run_deadline_seconds=run_deadline_seconds,
        recording_seconds=recording_seconds,
        cleanup_reserve_seconds=cleanup_reserve_seconds,
        job_timeout_seconds=job_timeout_seconds,
    )
    await worker.main()


async def stop_worker(worker: Worker, running: asyncio.Task[None]) -> None:
    """Stop a running worker as a shutdown signal does; arq queues its cancelled job again."""
    worker.handle_sig(signal.SIGTERM)
    await asyncio.gather(*worker.tasks.values(), return_exceptions=True)
    running.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await running


# The budget of a worker whose runs stall on the owner's row. A stalled run
# gives up at its deadline, waits out its recording allowance for the row,
# then closes its cancelled connection; the reserve covers that close, and
# arq's limit covers all three.
STALL_BUDGET: Final = {
    "run_deadline_seconds": 0.4,
    "recording_seconds": 0.3,
    "cleanup_reserve_seconds": 0.3,
    "job_timeout_seconds": 1.1,
}


def standard_budget() -> dict[str, float]:
    """The standard test budget, for runs whose speed a test doesn't check."""
    standard = pipeline_settings()
    return {
        "run_deadline_seconds": standard.indexing_run_deadline_seconds,
        "recording_seconds": standard.indexing_failure_recording_seconds,
        "cleanup_reserve_seconds": standard.indexing_cleanup_reserve_seconds,
        "job_timeout_seconds": standard.indexing_job_timeout_seconds,
    }


def worker_for(
    pipeline: Pipeline,
    settings: Settings,
    redis: ArqRedis,
    budget: dict[str, float],
    *,
    arq_tries: int,
    item_tries: int,
    payloads: object | None = None,
) -> Worker:
    """Build a worker and its indexer on one budget; arq and the item count tries apart."""
    indexer = pipeline.indexer(
        payloads=payloads,
        run_deadline_seconds=budget["run_deadline_seconds"],
        failure_recording_seconds=budget["recording_seconds"],
        max_tries=item_tries,
    )
    return burst_worker(settings, redis, indexer, max_tries=arq_tries, **budget)


async def run_until_held(worker: Worker, payloads: "HoldingPayloads") -> None:
    """Run the worker until a run reaches the held payload read, then stop it there."""
    running = asyncio.create_task(worker.main())
    reached = asyncio.create_task(payloads.reached.wait())
    try:
        await asyncio.wait({running, reached}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        reached.cancel()
        await stop_worker(worker, running)


async def queue_index_job(job_queue: ArqJobQueue, user_id: uuid.UUID, item_id: uuid.UUID) -> None:
    await job_queue.enqueue(
        INDEX_SAVED_ITEM_JOB,
        index_job_id(item_id),
        {"user_id": str(user_id), "saved_item_id": str(item_id)},
    )


async def result_of(redis: ArqRedis, item_id: uuid.UUID) -> object:
    return await Job(index_job_id(item_id), redis, _queue_name=INDEXING_QUEUE).result(timeout=5)


async def job_seconds(redis: ArqRedis, item_id: uuid.UUID) -> float:
    """How long the item's finished job ran, by arq's own record of its start and finish.

    That is the span arq's job timeout limits. The worker's own run time isn't:
    a burst worker also waits for any sweep its cron has queued for the next
    minute, up to a second ahead, so it depends on the clock (SAV-74).
    """
    info = await Job(index_job_id(item_id), redis, _queue_name=INDEXING_QUEUE).result_info()
    assert info is not None
    return (info.finish_time - info.start_time).total_seconds()


async def age(pipeline: Pipeline, item_id: uuid.UUID, by: timedelta) -> None:
    """Make it look as if no job or sweep has worked on the item for a while."""
    async with pipeline.sessions() as session, session.begin():
        await session.execute(
            update(SavedItem)
            .where(SavedItem.id == item_id)
            .values(indexing_updated_at=func.now() - by)
        )


async def index_with_lock(
    pipeline: Pipeline,
    engine: AsyncEngine,
    settings: Settings,
    redis: ArqRedis,
    job_queue: ArqJobQueue,
    *,
    lock_seconds: float,
    run_deadline_seconds: float,
    recording_seconds: float,
    cleanup_reserve_seconds: float,
    job_timeout_seconds: float,
    max_tries: int,
) -> tuple[uuid.UUID, object]:
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    # Queued before the lock, so a queue that fails leaves no row locked.
    await queue_index_job(job_queue, user_id, item_id)
    locked = asyncio.Event()
    lock = asyncio.create_task(hold_owner_lock(engine, user_id, lock_seconds, locked))
    await locked.wait()
    indexer = pipeline.indexer(
        run_deadline_seconds=run_deadline_seconds,
        failure_recording_seconds=recording_seconds,
        max_tries=max_tries,
    )
    try:
        await run_burst_worker(
            settings,
            redis,
            indexer,
            max_tries=max_tries,
            run_deadline_seconds=run_deadline_seconds,
            recording_seconds=recording_seconds,
            cleanup_reserve_seconds=cleanup_reserve_seconds,
            job_timeout_seconds=job_timeout_seconds,
        )
    finally:
        await lock
    return item_id, await result_of(redis, item_id)


class HoldingPayloads:
    """Lets the given run start, then holds it at its payload read until it is cancelled."""

    def __init__(self, inner: MemoryPayloads, *, on_read: int) -> None:
        self.inner = inner
        self.on_read = on_read
        self.reads = 0
        self.reached = asyncio.Event()

    async def capture(self, user_id: uuid.UUID, saved_item_id: uuid.UUID) -> CaptureEvent | None:
        self.reads += 1
        if self.reads == self.on_read:
            self.reached.set()
            await asyncio.Event().wait()
        return await self.inner.capture(user_id, saved_item_id)


async def test_a_start_stalled_by_the_owners_lock_is_retried_before_arq_cancels_it(
    pipeline: Pipeline,
    committed_engine: AsyncEngine,
    settings: Settings,
    ingestion_redis: ArqRedis,
    job_queue: ArqJobQueue,
) -> None:
    # Two runs wait for the owner's row; each gives up at its deadline and arq
    # runs the job again, while the lock outlasts arq's limit. When a third run
    # starts, its worker is stopped and the lock released. No run got past the
    # lock, so no try was spent; a worker with the standard budget then
    # indexes the item, so its outcome doesn't depend on how fast it runs.
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    # Queued before the lock, so a queue that fails leaves no row locked.
    await queue_index_job(job_queue, user_id, item_id)
    lock = OwnerLock(committed_engine, user_id)
    await lock.hold()
    payloads = HoldingPayloads(pipeline.payloads, on_read=3)
    try:
        await run_until_held(
            worker_for(
                pipeline,
                settings,
                ingestion_redis,
                STALL_BUDGET,
                arq_tries=12,
                item_tries=12,
                payloads=payloads,
            ),
            payloads,
        )
    finally:
        await lock.release()

    await worker_for(
        pipeline, settings, ingestion_redis, standard_budget(), arq_tries=12, item_tries=12
    ).main()

    assert payloads.reached.is_set()
    assert await result_of(ingestion_redis, item_id) == "indexed"
    done = await load(pipeline.sessions, item_id)
    # Only the run that indexed the item spent a try.
    assert (done.status, done.indexing_attempts) == (ItemStatus.DONE, 1)
    # Each of the two runs waited a deadline and a recording allowance for the row.
    assert lock.held_seconds > STALL_BUDGET["job_timeout_seconds"]


async def test_a_delayed_start_then_a_slow_step_shares_one_deadline(
    pipeline: Pipeline,
    committed_engine: AsyncEngine,
    settings: Settings,
    ingestion_redis: ArqRedis,
    job_queue: ArqJobQueue,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The reviewer's case: start-up waits 1.2 s, then classify hangs. With one
    # budget, the run stops at 2.2 s, inside classify; fetch and speech-to-text
    # have the 1 s between to finish and record. Recording the failure, and
    # closing its query if that ran past the allowance, then have the 0.65 s
    # left before arq's 2.85 s limit (SAV-75). With a fresh budget after
    # start-up, the run would still be in classify at 3.4 s, after arq cancels
    # it: the start-up delay is longer than that 0.65 s.
    pipeline.classifier.stalled_calls = 1
    caplog.set_level("INFO", logger="app.pipeline")

    item_id, result = await index_with_lock(
        pipeline,
        committed_engine,
        settings,
        ingestion_redis,
        job_queue,
        lock_seconds=1.2,
        run_deadline_seconds=2.2,
        recording_seconds=0.3,
        cleanup_reserve_seconds=0.3,
        job_timeout_seconds=2.85,
        max_tries=3,
    )

    assert result == "indexed"
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.DONE
    retry = next(
        record for record in caplog.records if record.message == "saved_item_indexing_retry"
    )
    assert retry.step == "classify"
    assert "IndexingDeadlineError" in retry.error
    # Only classify was cut: the next run reused fetch and speech-to-text.
    assert pipeline.media_server.requests == 1
    assert len(pipeline.primary_stt.calls) == 1


# --- What a job couldn't write, a later sweep repairs ---------------------------


class LockingTextModel:
    """The text model, but the owner's row gets locked while it answers with an outage."""

    def __init__(self, inner: FakeGenerator, engine: AsyncEngine) -> None:
        self.inner = inner
        self.engine = engine
        self.user_id: uuid.UUID | None = None
        self.lock: OwnerLock | None = None

    @property
    def requests(self) -> list[GenerationRequest]:
        return self.inner.requests

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        if self.lock is None and self.user_id is not None:
            self.lock = OwnerLock(self.engine, self.user_id)
            await self.lock.hold()
        return await self.inner.generate(request)


async def test_a_last_try_that_cannot_write_failed_is_repaired_by_a_later_sweep(
    pipeline: Pipeline,
    committed_engine: AsyncEngine,
    settings: Settings,
    ingestion_redis: ArqRedis,
    job_queue: ArqJobQueue,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The item's only try fails at extract, and the owner's row is locked from
    # then until the worker stops, so the job can't write `failed`. It gives up
    # in time and ends.
    outage = ModelUnavailableError("synthetic outage", operation="generate", model="fake/text")
    text_model = LockingTextModel(FakeGenerator([outage]), committed_engine)
    pipeline.text_model = text_model  # type: ignore[assignment]
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    text_model.user_id = user_id
    await queue_index_job(job_queue, user_id, item_id)
    caplog.set_level("INFO", logger="app.pipeline")

    try:
        await run_burst_worker(
            settings,
            ingestion_redis,
            pipeline.indexer(run_deadline_seconds=1.5, failure_recording_seconds=0.3, max_tries=1),
            max_tries=1,
            run_deadline_seconds=1.5,
            recording_seconds=0.3,
            cleanup_reserve_seconds=0.5,
            job_timeout_seconds=3.0,
        )
    finally:
        if text_model.lock is not None:
            await text_model.lock.release()

    assert await result_of(ingestion_redis, item_id) == "failed"
    # The job ended itself, before arq's limit, while the owner's row was locked.
    assert await job_seconds(ingestion_redis, item_id) < 3.0
    assert any(record.message == "indexing_failure_not_recorded" for record in caplog.records)
    stranded = await load(pipeline.sessions, item_id)
    assert (stranded.status, stranded.indexing_attempts) == (ItemStatus.ENRICHING, 1)

    assert text_model.lock is not None
    await age(pipeline, item_id, timedelta(hours=1))
    report = await pipeline.sweeper(job_queue, max_tries=1).sweep()

    assert report.failed == 1
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.FAILED
    assert pipeline.media_server.requests == 1
    assert pipeline.classifier.asked_keys().count("content_type") == 1
    assert len(pipeline.primary_stt.calls) == 1
    assert len(text_model.requests) == 1


async def test_a_job_arq_gave_up_on_is_requeued_by_a_later_sweep_and_resumes(
    pipeline: Pipeline,
    committed_engine: AsyncEngine,
    settings: Settings,
    ingestion_redis: ArqRedis,
    job_queue: ArqJobQueue,
) -> None:
    # Try 1 fails at extract. Try 2 can't even start (the owner's row is
    # locked), so arq runs out of tries with the item still enriching and a try
    # left.
    outage = ModelUnavailableError("synthetic outage", operation="generate", model="fake/text")
    pipeline.script(
        transcripts=[transcript("synthetic speech")],
        extractions=[outage, structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    await queue_index_job(job_queue, user_id, item_id)

    # Try 1 has the standard budget, so it reaches extract however slow the
    # machine is; its worker is stopped as try 2 starts, before it spends a try.
    payloads = HoldingPayloads(pipeline.payloads, on_read=2)
    await run_until_held(
        worker_for(
            pipeline,
            settings,
            ingestion_redis,
            standard_budget(),
            arq_tries=2,
            item_tries=2,
            payloads=payloads,
        ),
        payloads,
    )
    assert payloads.reached.is_set()
    # Try 2 then stalls on the owner's row and gives up at its short deadline.
    # arq counted the stopped run, so this is its third and last try.
    lock = OwnerLock(committed_engine, user_id)
    await lock.hold()
    try:
        await worker_for(
            pipeline, settings, ingestion_redis, STALL_BUDGET, arq_tries=3, item_tries=2
        ).main()
    finally:
        await lock.release()

    stranded = await load(pipeline.sessions, item_id)
    assert (stranded.status, stranded.indexing_attempts) == (ItemStatus.ENRICHING, 1)
    await age(pipeline, item_id, timedelta(hours=1))
    report = await pipeline.sweeper(job_queue, max_tries=2).sweep()
    assert report.requeued == 1

    # How fast the recovered run is isn't what this test checks, so it gets the
    # standard test budget rather than the short one that stranded the item.
    await worker_for(
        pipeline, settings, ingestion_redis, standard_budget(), arq_tries=2, item_tries=2
    ).main()

    done = await load(pipeline.sessions, item_id)
    assert (done.status, done.indexing_attempts) == (ItemStatus.DONE, 2)
    assert pipeline.media_server.requests == 1
    assert pipeline.classifier.asked_keys().count("content_type") == 1
    assert len(pipeline.primary_stt.calls) == 1
