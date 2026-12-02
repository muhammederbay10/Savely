"""`timed()` and `log_context()`: one timing record per block, with ids and never content."""

import asyncio
import io
import json
import logging
from datetime import UTC, datetime, timedelta

import pytest

from app.logging_config import configure_logging, log_context, milliseconds_since, timed

logger = logging.getLogger("app.timing_test")
EVENT = "something_timed"


def timing_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == EVENT]


def test_a_block_that_ends_normally_logs_ok_with_its_duration_and_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    with timed(logger, EVENT, step="classify") as timer:
        timer.fields["type"] = "place"

    (record,) = timing_records(caplog)
    assert record.step == "classify"  # type: ignore[attr-defined]
    assert record.type == "place"  # type: ignore[attr-defined]
    assert record.outcome == "ok"  # type: ignore[attr-defined]
    assert isinstance(record.duration_ms, float)  # type: ignore[attr-defined]
    assert record.duration_ms >= 0  # type: ignore[attr-defined]


def test_an_outcome_the_block_set_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    with timed(logger, EVENT) as timer:
        timer.outcome = "reused"

    (record,) = timing_records(caplog)
    assert record.outcome == "reused"  # type: ignore[attr-defined]


def test_an_error_is_logged_by_class_name_only_and_raised_as_it_was(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    with pytest.raises(ValueError, match="synthetic private caption"), timed(logger, EVENT):
        raise ValueError("synthetic private caption")

    (record,) = timing_records(caplog)
    assert record.outcome == "error"  # type: ignore[attr-defined]
    assert record.error == "ValueError"  # type: ignore[attr-defined]
    assert "synthetic private" not in str(record.__dict__)


def test_an_outcome_set_before_an_error_is_kept_with_the_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    with pytest.raises(RuntimeError), timed(logger, EVENT) as timer:
        timer.outcome = "retry"
        raise RuntimeError

    (record,) = timing_records(caplog)
    assert record.outcome == "retry"  # type: ignore[attr-defined]
    assert record.error == "RuntimeError"  # type: ignore[attr-defined]


async def test_a_cancelled_block_is_logged_as_cancelled(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    async def wait_forever() -> None:
        with timed(logger, EVENT):
            await asyncio.Event().wait()

    task = asyncio.create_task(wait_forever())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (record,) = timing_records(caplog)
    assert record.outcome == "cancelled"  # type: ignore[attr-defined]
    assert record.error == "CancelledError"  # type: ignore[attr-defined]


async def test_context_fields_reach_records_of_inner_blocks_and_started_tasks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    async def call_a_model() -> None:
        with timed(logger, EVENT, role="text"):
            pass

    with log_context(saved_item_id="item-1"), log_context(step="extract"):
        await asyncio.gather(asyncio.create_task(call_a_model()))
    with timed(logger, EVENT, role="after"):
        pass

    inside, after = timing_records(caplog)
    assert inside.saved_item_id == "item-1"  # type: ignore[attr-defined]
    assert inside.step == "extract"  # type: ignore[attr-defined]
    assert inside.role == "text"  # type: ignore[attr-defined]
    assert not hasattr(after, "saved_item_id")
    assert not hasattr(after, "step")


def test_a_field_of_the_block_wins_over_the_same_context_field(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=logger.name)

    with log_context(step="classify"), timed(logger, EVENT, step="start"):
        pass

    (record,) = timing_records(caplog)
    assert record.step == "start"  # type: ignore[attr-defined]


def test_the_record_is_one_json_line_with_its_duration() -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    with timed(logging.getLogger("app.pipeline"), EVENT, step="embed"):
        pass

    (line,) = stream.getvalue().splitlines()
    entry = json.loads(line)
    assert entry["message"] == EVENT
    assert entry["step"] == "embed"
    assert entry["outcome"] == "ok"
    assert isinstance(entry["duration_ms"], float)


def test_milliseconds_since_counts_from_a_wall_clock_time() -> None:
    sent_at = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)

    elapsed = milliseconds_since(sent_at, sent_at + timedelta(seconds=54, microseconds=250))

    assert elapsed == 54000.2
