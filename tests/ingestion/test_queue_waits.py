"""How long a job's run waited in the queue, read from arq's job context."""

from datetime import UTC, datetime, timedelta

from app.ingestion.jobs import queue_waits

STARTED = datetime(2026, 11, 27, 12, 0, 10, tzinfo=UTC)


def test_the_wait_counts_from_when_the_run_was_due_and_from_the_first_queueing() -> None:
    due = STARTED - timedelta(seconds=3)
    queued = STARTED - timedelta(seconds=40)
    job_context = {
        "job_try": 2,
        "score": int(due.timestamp() * 1000),
        "enqueue_time": queued,
    }

    assert queue_waits(job_context, STARTED) == {
        "queue_wait_ms": 3000.0,
        "since_queued_ms": 40000.0,
    }


def test_a_context_without_arqs_times_gives_no_waits() -> None:
    assert queue_waits({"job_try": 1}, STARTED) == {}
