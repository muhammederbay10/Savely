"""Timing of indexing (SAV-40): every part of a run, its model calls and fetch phases, in order.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every caption, transcript and name is synthetic.
"""

import logging
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.replies.messenger import (
    MessengerDeliveryUnknownError,
    OutgoingMessage,
    SendResult,
    SendStatus,
)
from app.db.models import ItemStatus, PlatformAccount, SavedItem
from app.models.errors import ModelUnavailableError
from app.models.timed import MODEL_CALL_EVENT
from app.pipeline.indexer import RUN_TIMED_EVENT, STEP_TIMED_EVENT, IndexOutcome, RetryLaterError
from app.pipeline.media.tools import MediaProbe
from app.pipeline.steps.fetch import PHASE_TIMED_EVENT
from scripts.timing_summary import summarize
from tests.pipeline.harness import Pipeline, add_item, add_user
from tests.pipeline.support import (
    ESCALATION_MODEL,
    RecordingMessenger,
    capture_event,
    open_extraction,
    place_extraction,
    structured_reply,
    transcript,
)

EVERY_PART = [
    "start",
    "fetch",
    "read_post",
    "classify",
    "transcribe",
    "extract",
    "normalize",
    "embed",
    "finish",
    "confirm",
]
PRIVATE_CAPTION = "synthetic private caption"
PRIVATE_SPEECH = "synthetic private speech"
SILENT = MediaProbe(has_video=True, has_audio=False, duration_seconds=9)
# With no caption and no speech the text model is skipped (decision record 0023);
# tests that time the text model's call give the post a caption.
CAPTION = "Synthetic caption"


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


@pytest.fixture(autouse=True)
def capture_timing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


def records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == event]


def steps(caplog: pytest.LogCaptureFixture) -> list[tuple[str, str]]:
    """The parts in the order they were logged; classify before speech-to-text.

    The two run at the same time and each is logged when it ends, so either
    may come first.
    """
    logged = [
        (record.step, record.outcome)  # type: ignore[attr-defined]
        for record in records(caplog, STEP_TIMED_EVENT)
    ]
    for index in range(len(logged) - 1):
        if (logged[index][0], logged[index + 1][0]) == ("transcribe", "classify"):
            logged[index], logged[index + 1] = logged[index + 1], logged[index]
    return logged


def step_record(caplog: pytest.LogCaptureFixture, step: str) -> logging.LogRecord:
    return next(
        record
        for record in records(caplog, STEP_TIMED_EVENT)
        if record.step == step  # type: ignore[attr-defined]
    )


async def test_every_part_of_a_run_is_timed_in_the_order_it_runs(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.script(
        transcripts=[transcript(PRIVATE_SPEECH)],
        extractions=[structured_reply(place_extraction(("Kronotrop", "Specialty Coffee")))],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(timed_models=True).index(user_id, item_id)

    assert outcome is IndexOutcome.INDEXED
    assert steps(caplog) == [(step, "done") for step in EVERY_PART]
    for record in records(caplog, STEP_TIMED_EVENT):
        assert record.saved_item_id == str(item_id)  # type: ignore[attr-defined]
        assert record.duration_ms >= 0  # type: ignore[attr-defined]
    (run,) = records(caplog, RUN_TIMED_EVENT)
    assert run.outcome == "indexed"  # type: ignore[attr-defined]
    assert run.saved_item_id == str(item_id)  # type: ignore[attr-defined]
    fetch = step_record(caplog, "fetch")
    assert (fetch.media_kind, fetch.has_audio, fetch.media_duration_seconds) == (  # type: ignore[attr-defined]
        "video",
        True,
        12.5,
    )
    assert step_record(caplog, "classify").type == "place"  # type: ignore[attr-defined]
    assert step_record(caplog, "transcribe").speech_outcome == "speech"  # type: ignore[attr-defined]
    assert step_record(caplog, "extract").escalation == "not_needed"  # type: ignore[attr-defined]
    # From the share's time as the platform dated it, so it holds the time since then.
    assert step_record(caplog, "start").since_received_ms > 0  # type: ignore[attr-defined]
    assert step_record(caplog, "confirm").since_received_ms > 0  # type: ignore[attr-defined]


async def test_the_fetch_phases_and_every_model_call_are_timed_within_their_step(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.classifier.content_type = "place"
    pipeline.tools.probe_result = SILENT
    pipeline.script(
        extractions=[structured_reply(place_extraction(category="cafe"))],
        escalations=[
            structured_reply(
                place_extraction(("Sign Café", None), category="cafe"), model=ESCALATION_MODEL
            )
        ],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id, caption=CAPTION))

    await pipeline.indexer(timed_models=True).index(user_id, item_id)

    phases = [
        (record.step, record.phase, record.outcome)  # type: ignore[attr-defined]
        for record in records(caplog, PHASE_TIMED_EVENT)
    ]
    assert phases == [
        ("fetch", "download", "ok"),
        ("fetch", "probe", "ok"),
        ("fetch", "video_copy", "ok"),
        ("fetch", "still", "ok"),
        ("fetch", "store", "ok"),
        ("fetch", "store", "ok"),
    ]
    calls = [
        (record.step, record.role)  # type: ignore[attr-defined]
        for record in records(caplog, MODEL_CALL_EVENT)
    ]
    assert calls[:3] == [("classify", "classifier"), ("extract", "text"), ("extract", "escalation")]
    assert {step for step, _ in calls[3:]} == {"normalize", "embed"}
    assert all(
        record.saved_item_id == str(item_id)  # type: ignore[attr-defined]
        for record in records(caplog, MODEL_CALL_EVENT)
    )
    escalation = next(
        record
        for record in records(caplog, MODEL_CALL_EVENT)
        if record.role == "escalation"  # type: ignore[attr-defined]
    )
    assert escalation.model == ESCALATION_MODEL  # type: ignore[attr-defined]
    assert step_record(caplog, "transcribe").speech_outcome == "no_audio_track"  # type: ignore[attr-defined]
    assert step_record(caplog, "extract").escalation == "found"  # type: ignore[attr-defined]


async def test_a_retried_run_times_the_failed_step_and_reuses_the_finished_ones(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    outage = ModelUnavailableError("synthetic outage", operation="generate", model="fake/text")
    pipeline.script(
        transcripts=[transcript(PRIVATE_SPEECH)],
        extractions=[outage, structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    indexer = pipeline.indexer(timed_models=True)

    with pytest.raises(RetryLaterError):
        await indexer.index(user_id, item_id)
    first_steps = steps(caplog)
    first_run = records(caplog, RUN_TIMED_EVENT)
    failed_call = records(caplog, MODEL_CALL_EVENT)[-1]
    caplog.clear()
    await indexer.index(user_id, item_id)

    assert first_steps == [
        ("start", "done"),
        ("fetch", "done"),
        ("read_post", "done"),
        ("classify", "done"),
        ("transcribe", "done"),
        ("extract", "error"),
    ]
    assert [(run.outcome, run.error) for run in first_run] == [  # type: ignore[attr-defined]
        ("retry", "RetryLaterError")
    ]
    assert (failed_call.role, failed_call.outcome, failed_call.error) == (  # type: ignore[attr-defined]
        "text",
        "error",
        "ModelUnavailableError",
    )
    assert steps(caplog) == [
        ("start", "done"),
        ("fetch", "reused"),
        ("read_post", "done"),
        ("classify", "reused"),
        ("transcribe", "reused"),
        ("extract", "done"),
        ("normalize", "done"),
        ("embed", "done"),
        ("finish", "done"),
        ("confirm", "done"),
    ]
    # A reused step asks no model again.
    assert {record.step for record in records(caplog, MODEL_CALL_EVENT)} == {  # type: ignore[attr-defined]
        "extract",
        "normalize",
        "embed",
    }


async def test_a_failed_transcription_is_timed_as_failed_and_the_run_as_indexed(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    outage = ModelUnavailableError("synthetic outage", operation="transcribe", model="fake/stt")
    pipeline.script(
        transcripts=[outage],
        fallback_transcripts=[outage],
        extractions=[structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id, caption=CAPTION))

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.INDEXED

    transcribe = step_record(caplog, "transcribe")
    assert (transcribe.outcome, transcribe.speech_outcome) == ("failed", "failed")  # type: ignore[attr-defined]
    assert records(caplog, RUN_TIMED_EVENT)[0].outcome == "indexed"  # type: ignore[attr-defined]


async def test_a_failure_on_the_last_try_is_timed_with_the_run_marked_failed(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    outage = ModelUnavailableError("synthetic outage", operation="generate", model="fake/text")
    pipeline.script(transcripts=[transcript(PRIVATE_SPEECH)], extractions=[outage])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    assert await pipeline.indexer(max_tries=1).index(user_id, item_id) is IndexOutcome.FAILED

    extract = step_record(caplog, "extract")
    assert (extract.outcome, extract.error) == ("error", "ModelUnavailableError")  # type: ignore[attr-defined]
    assert records(caplog, RUN_TIMED_EVENT)[0].outcome == "failed"  # type: ignore[attr-defined]


async def test_a_run_past_its_deadline_times_the_step_as_cancelled_and_the_run_as_a_retry(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.classifier.stalled_calls = 1
    # Speech-to-text runs while classify hangs, and finishes.
    pipeline.script(transcripts=[transcript(PRIVATE_SPEECH)])
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    with pytest.raises(RetryLaterError):
        await pipeline.indexer(run_deadline_seconds=0.5, timed_models=True).index(user_id, item_id)

    classify = step_record(caplog, "classify")
    assert (classify.outcome, classify.error) == ("cancelled", "CancelledError")  # type: ignore[attr-defined]
    call = next(
        record
        for record in records(caplog, MODEL_CALL_EVENT)
        if record.role == "classifier"  # type: ignore[attr-defined]
    )
    assert (call.step, call.outcome) == ("classify", "cancelled")  # type: ignore[attr-defined]
    assert step_record(caplog, "transcribe").outcome == "done"  # type: ignore[attr-defined]
    assert records(caplog, RUN_TIMED_EVENT)[0].outcome == "retry"  # type: ignore[attr-defined]


async def test_an_item_that_is_not_pending_is_timed_as_skipped_at_the_start(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    async with pipeline.sessions() as session, session.begin():
        await session.execute(
            update(SavedItem).where(SavedItem.id == item_id).values(status=ItemStatus.DONE)
        )

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.NOT_PENDING

    assert steps(caplog) == [("start", "not_pending")]
    assert records(caplog, RUN_TIMED_EVENT)[0].outcome == "not_pending"  # type: ignore[attr-defined]


async def test_a_job_without_a_payload_is_timed_as_gone(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    del pipeline.payloads.events[item_id]

    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.GONE

    assert steps(caplog) == [("start", "gone")]
    assert records(caplog, RUN_TIMED_EVENT)[0].outcome == "gone"  # type: ignore[attr-defined]


async def test_timing_records_hold_no_caption_transcript_or_media_link(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    pipeline.script(
        transcripts=[transcript(PRIVATE_SPEECH)],
        extractions=[structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    event = capture_event(user_id, caption=PRIVATE_CAPTION)
    item_id = await add_item(pipeline.sessions, pipeline, event)
    caplog.set_level(logging.DEBUG)

    await pipeline.indexer(timed_models=True).index(user_id, item_id)

    timing = [record for record in caplog.records if record.getMessage().endswith("_timed")]
    assert timing
    logged = " ".join(str(record.__dict__) for record in timing)
    assert "synthetic private" not in logged
    assert str(event.media_url) not in logged


# --- The confirmation: only a delivered note is the user's wait ------------------


class ClosedWindowMessenger(RecordingMessenger):
    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        return SendResult(status=SendStatus.OUTSIDE_REPLY_WINDOW, message_id=None, attempts=0)


class FailingMessenger(RecordingMessenger):
    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        raise MessengerDeliveryUnknownError(
            "synthetic timeout", status=None, error_code=None, error_subcode=None, attempts=1
        )


async def index_one(pipeline: Pipeline, *, without_recipient: bool = False) -> None:
    pipeline.script(
        transcripts=[transcript(PRIVATE_SPEECH)],
        extractions=[structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    if without_recipient:
        async with pipeline.sessions() as session, session.begin():
            await session.execute(delete(PlatformAccount).where(PlatformAccount.user_id == user_id))
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    assert await pipeline.indexer().index(user_id, item_id) is IndexOutcome.INDEXED


@pytest.mark.parametrize(
    ("messenger", "without_recipient", "outcome", "reason"),
    [
        (FailingMessenger(), False, "failed", "MessengerDeliveryUnknownError"),
        (ClosedWindowMessenger(), False, "outside_reply_window", None),
        (RecordingMessenger(), True, "skipped", "no_recipient"),
    ],
    ids=["failed", "outside-window", "no-recipient"],
)
async def test_a_note_that_was_not_delivered_keeps_its_outcome_and_no_wait(
    pipeline: Pipeline,
    caplog: pytest.LogCaptureFixture,
    messenger: RecordingMessenger,
    without_recipient: bool,
    outcome: str,
    reason: str | None,
) -> None:
    pipeline.messenger = messenger

    await index_one(pipeline, without_recipient=without_recipient)

    confirm = step_record(caplog, "confirm")
    assert (confirm.outcome, confirm.reason) == (outcome, reason)  # type: ignore[attr-defined]
    assert not hasattr(confirm, "since_received_ms")
    summary = summarize([logged(record) for record in caplog.records])
    assert row(summary, "Indexing: share to saved note", "confirm") is None
    confirm_row = row(summary, "Indexing: steps", "confirm")
    assert confirm_row is not None and confirm_row.endswith(f"| {outcome}: 1 |")


async def test_a_delivered_note_is_the_users_wait_in_the_summary(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    await index_one(pipeline)

    confirm = step_record(caplog, "confirm")
    assert confirm.outcome == "done"  # type: ignore[attr-defined]
    assert not hasattr(confirm, "reason")
    summary = summarize([logged(record) for record in caplog.records])
    confirm_row = row(summary, "Indexing: share to saved note", "confirm")
    assert confirm_row is not None and confirm_row.startswith("| confirm | 1 |")


def logged(record: logging.LogRecord) -> dict[str, object]:
    """A captured record as the JSON line the worker writes."""
    return {**record.__dict__, "message": record.getMessage()}


def row(summary: str, table: str, part: str) -> str | None:
    """The summary's row of one part in one table, or `None`."""
    section = summary.split(f"### {table}\n", 1)[1].split("###", 1)[0]
    return next((line for line in section.splitlines() if line.startswith(f"| {part} |")), None)
