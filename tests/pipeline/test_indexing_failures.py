"""The indexer's failure path (SAV-47): out of credits stops; a failed transcription doesn't.

- A `ModelCreditsError` (HTTP 402) is tried once by the client and fails the
  item on the run it happens in, with no item retry, also during speech-to-text.
- A transcription that fails for any other reason, after its own retries and
  fallback, is recorded as a failed step, and the item is saved without a
  transcript, as a reel with no speech is.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every caption and transcript is synthetic.
"""

import logging
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import EnrichmentRun, ItemStatus
from app.models.clients.transcriber import OpenRouterTranscriber
from app.models.errors import ModelCreditsError, ModelUnavailableError
from app.models.fakes import FakeGenerator
from app.models.openrouter.transport import OpenRouterTransport, RetryPolicy, build_http_client
from app.pipeline.indexer import IndexOutcome, RetryLaterError
from app.pipeline.recovery.runs import Step
from tests.models.support import (
    SYNTHETIC_API_KEY,
    TIMEOUT_SECONDS,
    TRANSCRIPTIONS_URL,
    FakeOpenRouter,
    SleepRecorder,
    error_response,
)
from tests.pipeline.harness import MAX_TRIES, Pipeline, add_item, add_user, load
from tests.pipeline.support import (
    ESCALATION_MODEL,
    FALLBACK_STT_MODEL,
    PRIMARY_STT_MODEL,
    capture_event,
    open_extraction,
    structured_reply,
    transcript,
)

PRIVATE_CAPTION = "synthetic private caption 4e2a"
RETRY_ATTEMPTS = 3


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


@pytest.fixture
async def openrouter_stt(pipeline: Pipeline) -> AsyncIterator[tuple[FakeOpenRouter, SleepRecorder]]:
    """Use the real speech-to-text clients and transport, over a mocked OpenRouter."""
    server = FakeOpenRouter([])
    sleeps = SleepRecorder()
    http_client = build_http_client(SYNTHETIC_API_KEY, httpx.MockTransport(server.handle))
    transport = OpenRouterTransport(
        http_client,
        RetryPolicy(max_attempts=RETRY_ATTEMPTS, base_delay_seconds=0.5, max_delay_seconds=4.0),
        sleep=sleeps,
    )
    for name, model in (("primary_stt", PRIMARY_STT_MODEL), ("fallback_stt", FALLBACK_STT_MODEL)):
        client = OpenRouterTranscriber(
            transport,
            url=TRANSCRIPTIONS_URL,
            model=model,
            response_format="json",
            timeout_seconds=TIMEOUT_SECONDS,
        )
        setattr(pipeline, name, client)
    yield server, sleeps
    await http_client.aclose()


def credits_error(operation: str) -> ModelCreditsError:
    return ModelCreditsError(
        f"{operation} with fake/model failed: HTTP 402",
        operation=operation,
        model="fake/model",
        status=402,
    )


def outage(operation: str) -> ModelUnavailableError:
    return ModelUnavailableError("synthetic outage", operation=operation, model="fake/model")


async def runs_of(pipeline: Pipeline, item_id: uuid.UUID) -> dict[str, EnrichmentRun]:
    async with pipeline.sessions() as session:
        rows = await session.execute(
            select(EnrichmentRun).where(EnrichmentRun.saved_item_id == item_id)
        )
        return {run.step: run for run in rows.scalars()}


def extraction_input(model: FakeGenerator) -> str:
    return " ".join(str(message.content) for message in model.requests[0].messages)


def error_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.levelno >= logging.ERROR]


# --- Out of credits: one call, no item retry ---------------------------------------


async def test_out_of_credits_at_classify_fails_the_item_at_once_without_an_item_retry(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app")

    async def run_out_of_credits() -> None:
        raise credits_error("decide")

    pipeline.classifier.before_decide = run_out_of_credits
    pipeline.script(transcripts=[transcript("synthetic speech")])
    user_id = await add_user(pipeline.sessions)
    event = capture_event(user_id, caption=PRIVATE_CAPTION)
    item_id = await add_item(pipeline.sessions, pipeline, event)

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)
    again = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert (outcome, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    assert len(pipeline.classifier.calls) == 1
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.indexing_attempts) == (ItemStatus.FAILED, 1)
    runs = await runs_of(pipeline, item_id)
    assert runs[Step.CLASSIFY].status == "failed"
    assert str(runs[Step.CLASSIFY].error).startswith("ModelCreditsError")
    # Speech-to-text runs at the same time: kept if it finished first, else stopped
    # (both orders are pinned in `test_concurrent_steps.py`). Nothing runs after.
    assert len(pipeline.primary_stt.calls) <= 1
    assert pipeline.text_model.requests == []
    [logged] = error_records(caplog)
    assert logged.getMessage() == "saved_item_indexing_out_of_credits"
    assert logged.__dict__["step"] == Step.CLASSIFY
    assert logged.__dict__["operation"] == "decide"
    assert PRIVATE_CAPTION not in f"{logged.getMessage()} {logged.__dict__}"


async def test_out_of_credits_from_openrouter_in_transcription_is_one_request_and_stops_the_save(
    pipeline: Pipeline,
    openrouter_stt: tuple[FakeOpenRouter, SleepRecorder],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app")
    server, sleeps = openrouter_stt
    server.script(error_response(402))
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)
    again = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert (outcome, again) == (IndexOutcome.FAILED, IndexOutcome.NOT_PENDING)
    # One HTTP request in all: no transport retry, no fallback model, no second run.
    assert [request.body["model"] for request in server.requests] == [PRIMARY_STT_MODEL]
    assert sleeps.delays == []
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.indexing_attempts) == (ItemStatus.FAILED, 1)
    runs = await runs_of(pipeline, item_id)
    # Classify runs at the same time: kept if it finished first, else stopped.
    assert Step.CLASSIFY not in runs or runs[Step.CLASSIFY].status == "done"
    assert runs[Step.TRANSCRIBE].status == "failed"
    assert str(runs[Step.TRANSCRIBE].error).startswith("ModelCreditsError")
    assert Step.EXTRACT not in runs
    assert pipeline.text_model.requests == []
    assert [record.getMessage() for record in error_records(caplog)] == [
        "saved_item_indexing_out_of_credits"
    ]


async def test_out_of_credits_on_the_fallback_model_stops_the_save(pipeline: Pipeline) -> None:
    pipeline.script(
        transcripts=[outage("transcribe")],
        fallback_transcripts=[credits_error("transcribe")],
        extractions=[structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert outcome is IndexOutcome.FAILED
    assert (await load(pipeline.sessions, item_id)).status == ItemStatus.FAILED
    runs = await runs_of(pipeline, item_id)
    assert str(runs[Step.TRANSCRIBE].error).startswith("ModelCreditsError")
    assert pipeline.text_model.requests == []


async def test_out_of_credits_at_extraction_fails_the_item_and_keeps_the_finished_steps(
    pipeline: Pipeline,
) -> None:
    pipeline.script(
        transcripts=[transcript("synthetic speech")], extractions=[credits_error("generate")]
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert outcome is IndexOutcome.FAILED
    assert len(pipeline.text_model.requests) == 1
    runs = await runs_of(pipeline, item_id)
    assert {step: run.status for step, run in runs.items()} == {
        Step.FETCH: "done",
        Step.CLASSIFY: "done",
        Step.TRANSCRIBE: "done",
        Step.EXTRACT: "failed",
        # The failure notice (SAV-46), not a save confirmation.
        Step.CONFIRM: "done",
    }
    assert runs[Step.CONFIRM].output["after_failure"] is True


# --- A transcription failure that isn't credits doesn't fail the save ----------------


async def test_a_transcription_that_fails_on_both_models_still_saves_the_item_without_speech(
    pipeline: Pipeline, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app.pipeline")
    # With no caption either, the post has no text, so the video model extracts it (SAV-64).
    pipeline.script(
        transcripts=[outage("transcribe")],
        fallback_transcripts=[outage("transcribe")],
        escalations=[structured_reply(open_extraction(), model=ESCALATION_MODEL)],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert outcome is IndexOutcome.INDEXED
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.indexing_attempts) == (ItemStatus.DONE, 1)
    assert item.transcript is None
    assert item.embedding is not None
    runs = await runs_of(pipeline, item_id)
    transcribe = runs[Step.TRANSCRIBE]
    assert transcribe.status == "failed"
    assert str(transcribe.error).startswith("TranscriptionFailedError")
    assert transcribe.output is not None
    assert (transcribe.output["outcome"], transcribe.output["has_speech"]) == ("failed", False)
    assert [run.status for step, run in runs.items() if step != Step.TRANSCRIBE] == ["done"] * 6
    assert "transcript=(none)" in extraction_input(pipeline.escalation_model)
    assert pipeline.text_model.requests == []
    assert pipeline.messenger.sent != []
    failed = next(r for r in caplog.records if r.getMessage() == "transcription_failed")
    assert failed.levelno == logging.WARNING
    indexed = next(r for r in caplog.records if r.getMessage() == "saved_item_indexed")
    assert indexed.__dict__["has_speech"] is False


async def test_no_words_then_a_fallback_error_saves_the_item_and_records_a_failure_not_silence(
    pipeline: Pipeline,
) -> None:
    pipeline.script(
        transcripts=[transcript("")],
        fallback_transcripts=[outage("transcribe")],
        escalations=[structured_reply(open_extraction(), model=ESCALATION_MODEL)],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))

    outcome = await pipeline.indexer(max_tries=MAX_TRIES).index(user_id, item_id)

    assert outcome is IndexOutcome.INDEXED
    assert (await load(pipeline.sessions, item_id)).transcript is None
    transcribe = (await runs_of(pipeline, item_id))[Step.TRANSCRIBE]
    assert transcribe.status == "failed"
    assert transcribe.output is not None and transcribe.output["outcome"] == "failed"
    assert "ModelUnavailableError" in str(transcribe.error)


async def test_a_failed_transcription_is_asked_again_when_a_later_failure_runs_the_job_again(
    pipeline: Pipeline,
) -> None:
    # The first run has no text, so it asks the video model; the second has speech.
    pipeline.script(
        transcripts=[outage("transcribe"), transcript("synthetic speech")],
        fallback_transcripts=[outage("transcribe")],
        escalations=[outage("generate")],
        extractions=[structured_reply(open_extraction())],
    )
    user_id = await add_user(pipeline.sessions)
    item_id = await add_item(pipeline.sessions, pipeline, capture_event(user_id))
    indexer = pipeline.indexer(max_tries=MAX_TRIES)

    with pytest.raises(RetryLaterError) as raised:
        await indexer.index(user_id, item_id)

    assert raised.value.step is Step.EXTRACT
    first_try = await runs_of(pipeline, item_id)
    assert first_try[Step.TRANSCRIBE].status == "failed"
    assert first_try[Step.EXTRACT].status == "failed"

    assert await indexer.index(user_id, item_id) is IndexOutcome.INDEXED

    assert pipeline.classifier.asked_keys().count("content_type") == 1
    assert pipeline.media_server.requests == 1
    assert len(pipeline.primary_stt.calls) == 2
    item = await load(pipeline.sessions, item_id)
    assert (item.status, item.transcript) == (ItemStatus.DONE, "synthetic speech")
    assert (await runs_of(pipeline, item_id))[Step.TRANSCRIBE].status == "done"
