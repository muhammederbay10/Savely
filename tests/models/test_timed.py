"""The timing wrappers: each call is passed on unchanged and logged by role, with no content."""

import logging

import pytest

from app.logging_config import log_context
from app.models.base import (
    Audio,
    GenerationRequest,
    GenerationResult,
    Message,
    Transcript,
    YesNoAnswer,
    YesNoQuestion,
)
from app.models.errors import ModelUnavailableError
from app.models.factory import ModelClients, timed_model_clients
from app.models.fakes import FakeClassifier, FakeEmbedder, FakeGenerator, FakeTranscriber
from app.models.timed import (
    MODEL_CALL_EVENT,
    ModelRole,
    TimedClassifier,
    TimedEmbedder,
    TimedGenerator,
    TimedTranscriber,
)

DIMENSIONS = 8
PRIVATE_TEXT = "synthetic private words"
REQUEST = GenerationRequest(messages=[Message(role="user", content=PRIVATE_TEXT)])
REPLY = GenerationResult(
    text=PRIVATE_TEXT, structured=None, tool_calls=(), finish_reason="stop", model="fake/text"
)
QUESTION = YesNoQuestion(key="is_list", instructions=PRIVATE_TEXT)


def model_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == MODEL_CALL_EVENT]


@pytest.fixture(autouse=True)
def capture_timing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="app.models.timed")


async def test_a_generator_call_is_passed_on_and_logged_with_its_role_and_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inner = FakeGenerator([REPLY])

    with log_context(saved_item_id="item-1", step="extract"):
        result = await TimedGenerator(inner, ModelRole.ESCALATION).generate(REQUEST)

    assert result is REPLY
    assert inner.requests == [REQUEST]
    (record,) = model_records(caplog)
    assert record.role == "escalation"  # type: ignore[attr-defined]
    assert record.model == "fake/text"  # type: ignore[attr-defined]
    assert record.outcome == "ok"  # type: ignore[attr-defined]
    assert record.saved_item_id == "item-1"  # type: ignore[attr-defined]
    assert record.step == "extract"  # type: ignore[attr-defined]
    assert record.duration_ms >= 0  # type: ignore[attr-defined]
    assert PRIVATE_TEXT not in str(record.__dict__)


async def test_a_failed_call_is_logged_by_error_class_and_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    outage = ModelUnavailableError(PRIVATE_TEXT, operation="generate", model="fake/text")

    with pytest.raises(ModelUnavailableError):
        await TimedGenerator(FakeGenerator([outage]), ModelRole.TEXT).generate(REQUEST)

    (record,) = model_records(caplog)
    assert record.outcome == "error"  # type: ignore[attr-defined]
    assert record.error == "ModelUnavailableError"  # type: ignore[attr-defined]
    assert PRIVATE_TEXT not in str(record.__dict__)


async def test_a_decision_is_logged_with_how_many_questions_it_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    inner = FakeClassifier({"is_list": YesNoAnswer(probability_yes=0.9, confidence=None)})

    result = await TimedClassifier(inner).decide([], [QUESTION])

    assert result.answers["is_list"] == YesNoAnswer(probability_yes=0.9, confidence=None)
    (record,) = model_records(caplog)
    assert record.role == "classifier"  # type: ignore[attr-defined]
    assert record.operation == "decide"  # type: ignore[attr-defined]
    assert record.questions == 1  # type: ignore[attr-defined]
    assert record.model == result.model  # type: ignore[attr-defined]
    assert PRIVATE_TEXT not in str(record.__dict__)


async def test_a_transcription_is_logged_with_its_model_and_attempts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    transcript = Transcript(text=PRIVATE_TEXT, model="fake/stt")

    result = await TimedTranscriber(FakeTranscriber([transcript])).transcribe(
        Audio(data=b"audio", format="wav")
    )

    assert result is transcript
    (record,) = model_records(caplog)
    assert record.role == "transcriber"  # type: ignore[attr-defined]
    assert record.model == "fake/stt"  # type: ignore[attr-defined]
    assert record.attempts == 0  # type: ignore[attr-defined]
    assert PRIVATE_TEXT not in str(record.__dict__)


async def test_an_embedding_batch_is_logged_with_its_size(
    caplog: pytest.LogCaptureFixture,
) -> None:
    result = await TimedEmbedder(FakeEmbedder(DIMENSIONS)).embed([PRIVATE_TEXT, "another"])

    assert len(result.vectors) == 2
    (record,) = model_records(caplog)
    assert record.role == "embedder"  # type: ignore[attr-defined]
    assert record.texts == 2  # type: ignore[attr-defined]
    assert PRIVATE_TEXT not in str(record.__dict__)


async def test_every_role_is_wrapped_and_named(caplog: pytest.LogCaptureFixture) -> None:
    models = timed_model_clients(
        ModelClients(
            classifier=FakeClassifier(),
            transcriber=FakeTranscriber([Transcript(text="", model="fake/stt")]),
            text_generator=FakeGenerator([REPLY]),
            escalation_generator=FakeGenerator([REPLY]),
            embedder=FakeEmbedder(DIMENSIONS),
        )
    )

    await models.classifier.decide([], [QUESTION])
    await models.transcriber.transcribe(Audio(data=b"audio", format="wav"))
    await models.text_generator.generate(REQUEST)
    await models.escalation_generator.generate(REQUEST)
    await models.embedder.embed(["text"])

    assert [record.role for record in model_records(caplog)] == [  # type: ignore[attr-defined]
        "classifier",
        "transcriber",
        "text",
        "escalation",
        "embedder",
    ]
