"""Classify and speech-to-text run at the same time (SAV-65), each keeping its own result.

Every test makes the two steps meet: one waits, with a time limit, until the
other has started. Run one after the other, the first step would wait for a
step that only starts after it, so these tests fail on a sequential pipeline.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every caption and transcript is synthetic.
"""

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.deletion import delete_user_data
from app.db.models import EnrichmentRun, ItemStatus, User
from app.models.base import Audio, Transcript
from app.models.errors import ModelCreditsError, ModelError, ModelUnavailableError
from app.models.fakes import FakeTranscriber
from app.pipeline.indexer import IndexOutcome, RetryLaterError
from app.pipeline.media.tools import MediaToolError
from app.pipeline.recovery.runs import Step
from app.pipeline.steps.classify import TYPE_QUESTION_KEY
from tests.pipeline.harness import Pipeline, add_item, add_user, load
from tests.pipeline.support import (
    FakeMediaTools,
    capture_event,
    open_extraction,
    structured_reply,
    transcript,
)

# How long one step waits for the other to start. Far above the time the
# other needs, so only a step that never starts makes it run out.
MEETING_SECONDS = 5.0
# How long a whole test run may take before it counts as hung.
RUN_LIMIT_SECONDS = 15.0
SPEECH = "synthetic speech for the concurrent steps"


class GatedTranscriber(FakeTranscriber):
    """A speech model that says when it was asked, and answers only once released.

    Attributes:
        started: Set when a call starts.
        release: Answering waits for it; `None` answers at once.
        cancelled: Whether a call was cancelled while it waited.
    """

    def __init__(
        self, results: list[Transcript | ModelError], *, release: asyncio.Event | None
    ) -> None:
        super().__init__(results)
        self.started = asyncio.Event()
        self.release = release
        self.cancelled = False

    async def transcribe(self, audio: Audio) -> Transcript:
        self.started.set()
        if self.release is not None:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().transcribe(audio)


@dataclass
class FailingAudioTools(FakeMediaTools):
    """ffmpeg stand-ins whose audio extraction fails once classify has started."""

    classify_started: asyncio.Event | None = None
    extraction_started: asyncio.Event | None = None
    failures: int = 1

    async def extract_audio(self, source: Path) -> bytes:
        assert self.classify_started is not None and self.extraction_started is not None
        self.extraction_started.set()
        if self.failures > 0:
            self.failures -= 1
            await asyncio.wait_for(self.classify_started.wait(), MEETING_SECONDS)
            raise MediaToolError("ffmpeg failed: synthetic")
        return await super().extract_audio(source)


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


def outage() -> ModelUnavailableError:
    return ModelUnavailableError("synthetic outage", operation="decide", model="fake/decision")


def credits_error(operation: str) -> ModelCreditsError:
    return ModelCreditsError(
        f"{operation} with fake/model failed: HTTP 402",
        operation=operation,
        model="fake/model",
        status=402,
    )


def gate_speech(pipeline: Pipeline, *, released: bool) -> GatedTranscriber:
    """Put a gated speech model in; `released` lets it answer at once."""
    release = asyncio.Event()
    if released:
        release.set()
    speech = GatedTranscriber([transcript(SPEECH)], release=release)
    pipeline.primary_stt = speech
    return speech


async def new_item(pipeline: Pipeline) -> tuple[uuid.UUID, uuid.UUID]:
    pipeline.script(extractions=[structured_reply(open_extraction())])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    return user_id, item_id


async def index(
    pipeline: Pipeline, user_id: uuid.UUID, item_id: uuid.UUID, **options: float
) -> IndexOutcome:
    indexer = pipeline.indexer(**options)  # type: ignore[arg-type]
    return await asyncio.wait_for(indexer.index(user_id, item_id), RUN_LIMIT_SECONDS)


async def runs_of(pipeline: Pipeline, item_id: uuid.UUID) -> dict[str, EnrichmentRun]:
    async with pipeline.sessions() as session:
        rows = await session.execute(
            select(EnrichmentRun).where(EnrichmentRun.saved_item_id == item_id)
        )
        return {run.step: run for run in rows.scalars()}


def classify_calls(pipeline: Pipeline) -> int:
    return pipeline.classifier.asked_keys().count(TYPE_QUESTION_KEY)


async def test_classify_and_speech_to_text_run_at_the_same_time(pipeline: Pipeline) -> None:
    user_id, item_id = await new_item(pipeline)
    release = asyncio.Event()
    speech = GatedTranscriber([transcript(SPEECH)], release=release)
    pipeline.primary_stt = speech

    async def classify_while_transcribing() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        release.set()

    pipeline.classifier.before_decide = classify_while_transcribing

    assert await index(pipeline, user_id, item_id) is IndexOutcome.INDEXED
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.transcript) == (ItemStatus.DONE, SPEECH)
    runs = await runs_of(pipeline, item_id)
    assert (runs[Step.CLASSIFY].status, runs[Step.TRANSCRIBE].status) == ("done", "done")


async def test_a_classify_failure_keeps_the_transcript_and_the_next_run_does_not_repeat_it(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = gate_speech(pipeline, released=False)

    async def fail_while_transcribing() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        assert speech.release is not None
        speech.release.set()
        raise outage()

    pipeline.classifier.before_decide = fail_while_transcribing

    with pytest.raises(RetryLaterError) as raised:
        await index(pipeline, user_id, item_id)
    first = await runs_of(pipeline, item_id)
    assert await index(pipeline, user_id, item_id) is IndexOutcome.INDEXED

    assert raised.value.step == Step.CLASSIFY
    assert (first[Step.CLASSIFY].status, first[Step.TRANSCRIBE].status) == ("failed", "done")
    assert "ModelUnavailableError" in str(first[Step.CLASSIFY].error)
    # The finished transcript was kept: the speech model was asked once in all.
    assert len(speech.calls) == 1
    assert classify_calls(pipeline) == 2
    assert (await load(pipeline.sessions, item_id)).transcript == SPEECH


async def test_a_speech_to_text_failure_keeps_the_classification_and_does_not_repeat_it(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    pipeline.primary_stt = FakeTranscriber([transcript(SPEECH)])
    classify_started, extraction_started = asyncio.Event(), asyncio.Event()
    pipeline.tools = FailingAudioTools(
        classify_started=classify_started, extraction_started=extraction_started
    )

    async def classify_while_extracting_audio() -> None:
        classify_started.set()
        await asyncio.wait_for(extraction_started.wait(), MEETING_SECONDS)

    pipeline.classifier.before_decide = classify_while_extracting_audio

    with pytest.raises(RetryLaterError) as raised:
        await index(pipeline, user_id, item_id)
    first = await runs_of(pipeline, item_id)
    assert await index(pipeline, user_id, item_id) is IndexOutcome.INDEXED

    assert raised.value.step == Step.TRANSCRIBE
    assert (first[Step.CLASSIFY].status, first[Step.TRANSCRIBE].status) == ("done", "failed")
    assert "MediaToolError" in str(first[Step.TRANSCRIBE].error)
    assert classify_calls(pipeline) == 1
    assert len(pipeline.primary_stt.calls) == 1
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.DONE


async def test_out_of_credits_at_classify_stops_speech_to_text_and_fails_the_item_at_once(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = gate_speech(pipeline, released=False)

    async def run_out_of_credits() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        raise credits_error("decide")

    pipeline.classifier.before_decide = run_out_of_credits

    outcome = await index(pipeline, user_id, item_id)
    again = await index(pipeline, user_id, item_id)

    assert (outcome, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    assert speech.cancelled
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.CLASSIFY].status == "failed"
    assert str(runs[Step.CLASSIFY].error).startswith("ModelCreditsError")
    assert Step.TRANSCRIBE not in runs
    assert pipeline.text_model.requests == []


async def test_out_of_credits_in_speech_to_text_stops_classify_and_fails_the_item_at_once(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = GatedTranscriber([credits_error("transcribe")], release=None)
    pipeline.primary_stt = speech
    classify_cancelled = asyncio.Event()

    async def wait_until_stopped() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            classify_cancelled.set()
            raise

    pipeline.classifier.before_decide = wait_until_stopped

    assert await index(pipeline, user_id, item_id) is IndexOutcome.FAILED

    assert classify_cancelled.is_set()
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.TRANSCRIBE].status == "failed"
    assert str(runs[Step.TRANSCRIBE].error).startswith("ModelCreditsError")
    assert Step.CLASSIFY not in runs
    assert pipeline.fallback_stt.calls == []
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.FAILED


async def test_a_failure_on_the_last_try_stops_the_other_step_at_once(pipeline: Pipeline) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = gate_speech(pipeline, released=False)

    async def fail_while_transcribing() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        raise outage()

    pipeline.classifier.before_decide = fail_while_transcribing

    assert await index(pipeline, user_id, item_id, max_tries=1) is IndexOutcome.FAILED

    assert speech.cancelled
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.CLASSIFY].status == "failed"
    assert Step.TRANSCRIBE not in runs


async def test_the_deadline_stops_both_steps_and_records_the_first_as_failed(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = gate_speech(pipeline, released=False)

    async def wait_past_the_deadline() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        await asyncio.Event().wait()

    pipeline.classifier.before_decide = wait_past_the_deadline

    with pytest.raises(RetryLaterError) as raised:
        await index(pipeline, user_id, item_id, run_deadline_seconds=0.5)

    assert raised.value.step == Step.CLASSIFY
    assert speech.cancelled
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.CLASSIFY].status == "failed"
    assert "IndexingDeadlineError" in str(runs[Step.CLASSIFY].error)
    assert Step.TRANSCRIBE not in runs
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.ENRICHING


async def test_deleting_the_user_while_both_steps_run_stops_them_and_ends_the_job(
    pipeline: Pipeline,
) -> None:
    user_id, item_id = await new_item(pipeline)
    speech = gate_speech(pipeline, released=False)

    async def delete_the_user() -> None:
        await asyncio.wait_for(speech.started.wait(), MEETING_SECONDS)
        async with pipeline.sessions() as session, session.begin():
            await delete_user_data(session, user_id, pipeline.store)

    pipeline.classifier.before_decide = delete_the_user

    assert await index(pipeline, user_id, item_id) is IndexOutcome.GONE

    assert speech.cancelled
    assert await runs_of(pipeline, item_id) == {}
    assert not (pipeline.media_root / str(user_id)).exists()


# --- Out of credits while the other step waits for the owner's row lock -----------
#
# Isolated Postgres, real connections. The owner's row is locked (as "delete my
# data" does) so that the other step blocks while writing its result; the test
# then ends the run's deadline, which stops that wait. The lock is released as
# soon as Postgres shows the wait stopped, well inside the recording allowance.
# The stopped step's connection is only cleaned up once the lock is free, so the
# run records its failure after that.

# How often Postgres is asked who waits for a lock.
POLL_SECONDS = 0.02


async def hold_owner_lock_until(
    engine: AsyncEngine, user_id: uuid.UUID, locked: asyncio.Event, release: asyncio.Event
) -> None:
    async with engine.connect() as connection, connection.begin():
        await connection.execute(select(User.id).where(User.id == user_id).with_for_update())
        locked.set()
        await release.wait()


_LOCK_WAITERS = text(
    "SELECT pid FROM pg_stat_activity "
    "WHERE datname = current_database() AND wait_event_type = 'Lock'"
)


async def lock_waiters(engine: AsyncEngine) -> frozenset[int]:
    """Return the backends that wait for a row lock, once there are any.

    Postgres is polled; there is no event to wait for in this process.
    """
    async with engine.connect() as connection:
        for _ in range(int(MEETING_SECONDS / POLL_SECONDS)):
            waiting = frozenset((await connection.execute(_LOCK_WAITERS)).scalars())
            if waiting:
                return waiting
            await asyncio.sleep(POLL_SECONDS)
    raise AssertionError("no connection waited for the owner's row lock")


async def no_longer_waiting(engine: AsyncEngine, backends: frozenset[int]) -> None:
    """Return once none of `backends` waits for a row lock any more."""
    async with engine.connect() as connection:
        for _ in range(int(MEETING_SECONDS / POLL_SECONDS)):
            if not backends & frozenset((await connection.execute(_LOCK_WAITERS)).scalars()):
                return
            await asyncio.sleep(POLL_SECONDS)
    raise AssertionError("the run's deadline did not stop the wait for the owner's row lock")


class RunDeadline:
    """The run's deadline, ended by the test once the steps met, not after a fixed time.

    A fixed deadline must outlast the steps meeting at the owner's lock. On a
    busy machine it sometimes did not, and stopped the run before the step that
    ends it had failed (SAV-80). Unless the test ends it, the harness's deadline
    is longer than `RUN_LIMIT_SECONDS`, so a run that is never ended counts as hung.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._deadlines: list[asyncio.Timeout] = []
        start = asyncio.timeout

        def recorded(delay: float | None) -> asyncio.Timeout:
            deadline = start(delay)
            self._deadlines.append(deadline)
            return deadline

        # The indexer starts its run deadline with `asyncio.timeout`.
        monkeypatch.setattr(asyncio, "timeout", recorded)

    def end_once_seen(self) -> None:
        """End the run's deadline once the calling step has ended and the run has seen it.

        The run waits for the step through a done callback added before the step
        started. Done callbacks are scheduled in the order they were added, so
        the run wakes and keeps the step's error before the deadline's end is handled.
        """
        (run_deadline,) = self._deadlines
        step = asyncio.current_task()
        assert step is not None
        step.add_done_callback(lambda _: run_deadline.reschedule(asyncio.get_running_loop().time()))


@dataclass
class LockedOwner:
    """The owner's row lock, taken during a run and released when the run records its failure."""

    engine: AsyncEngine
    user_id: uuid.UUID
    locked: asyncio.Event
    release: asyncio.Event
    tasks: list[asyncio.Task[None]]

    @classmethod
    def of(cls, engine: AsyncEngine, user_id: uuid.UUID) -> "LockedOwner":
        return cls(engine, user_id, asyncio.Event(), asyncio.Event(), [])

    async def lock(self) -> None:
        self.tasks.append(
            asyncio.create_task(
                hold_owner_lock_until(self.engine, self.user_id, self.locked, self.release)
            )
        )
        await asyncio.wait_for(self.locked.wait(), MEETING_SECONDS)

    async def step_waits(self) -> None:
        """Wait until a step waits for the lock; release it once the deadline stopped that wait."""
        waiting = await lock_waiters(self.engine)
        self.tasks.append(asyncio.create_task(self._release_after_the_deadline(waiting)))

    async def _release_after_the_deadline(self, waiting: frozenset[int]) -> None:
        try:
            await no_longer_waiting(self.engine, waiting)
        finally:
            self.release.set()

    async def close(self) -> None:
        self.release.set()
        await asyncio.gather(*self.tasks)


async def test_out_of_credits_at_classify_fails_the_item_while_speech_waits_for_the_owner_lock(
    committed_pipeline: Pipeline, committed_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = committed_pipeline
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    speech = gate_speech(pipeline, released=False)
    owner = LockedOwner.of(committed_engine, user_id)
    deadline = RunDeadline(monkeypatch)

    async def run_out_of_credits_while_speech_writes() -> None:
        await owner.lock()
        assert speech.release is not None
        speech.release.set()
        # Speech-to-text finished and waits for the lock to write its result.
        await owner.step_waits()
        deadline.end_once_seen()
        raise credits_error("decide")

    pipeline.classifier.before_decide = run_out_of_credits_while_speech_writes
    try:
        outcome = await index(pipeline, user_id, item_id)
    finally:
        await owner.close()
    again = await index(pipeline, user_id, item_id)

    assert (outcome, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.indexing_attempts) == (ItemStatus.FAILED, 1)
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.CLASSIFY].status == "failed"
    assert str(runs[Step.CLASSIFY].error).startswith("ModelCreditsError")
    # The deadline stopped speech-to-text's write; it was rolled back.
    assert Step.TRANSCRIBE not in runs
    assert pipeline.text_model.requests == []


class CreditsWhenClassifyWaits(FakeTranscriber):
    """A speech model that runs out of credits once classify waits for the owner lock."""

    def __init__(self, owner: LockedOwner, deadline: RunDeadline) -> None:
        super().__init__([])
        self.owner = owner
        self.deadline = deadline

    async def transcribe(self, audio: Audio) -> Transcript:
        await asyncio.wait_for(self.owner.locked.wait(), MEETING_SECONDS)
        await self.owner.step_waits()
        self.deadline.end_once_seen()
        raise credits_error("transcribe")


async def test_out_of_credits_in_speech_to_text_fails_the_item_while_classify_waits_for_the_lock(
    committed_pipeline: Pipeline, committed_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = committed_pipeline
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    owner = LockedOwner.of(committed_engine, user_id)
    pipeline.primary_stt = CreditsWhenClassifyWaits(owner, RunDeadline(monkeypatch))
    # Classify takes the lock and goes on: it finishes and waits for the lock to write.
    pipeline.classifier.before_decide = owner.lock

    try:
        outcome = await index(pipeline, user_id, item_id)
    finally:
        await owner.close()
    again = await index(pipeline, user_id, item_id)

    assert (outcome, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.indexing_attempts) == (ItemStatus.FAILED, 1)
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.TRANSCRIBE].status == "failed"
    assert str(runs[Step.TRANSCRIBE].error).startswith("ModelCreditsError")
    assert Step.CLASSIFY not in runs
    assert pipeline.fallback_stt.calls == []
    assert pipeline.text_model.requests == []
