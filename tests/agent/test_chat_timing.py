"""Timing of answers (SAV-40): queue wait, phases, model steps, tool calls and the send.

These tests need Postgres (`TEST_DATABASE_ADMIN_URL`) and Redis
(`TEST_REDIS_URL`), except the worker's own. Every id and text is synthetic.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from app.agent.agent import STEP_TIMED_EVENT, TOOL_TIMED_EVENT
from app.agent.chat import PHASE_TIMED_EVENT, RUN_TIMED_EVENT, ChatOutcome, RetryLaterError
from app.agent.tools import GET_ITEM_TOOL, SEARCH_ITEMS_TOOL, UNKNOWN_TOOL, loggable_tool_name
from app.agent.worker import ChatWorkerResources, answer_chat_message
from app.logging_config import timed
from app.models.errors import ModelUnavailableError
from scripts.timing_summary import summarize
from tests.agent.agent_support import cut_off_answer, final_answer, text_reply, tool_calls
from tests.agent.chat_support import ChatStores, build_chat, seed_place

SENDER_ID = "1000000000000193"
PRIVATE_TEXT = "synthetic private question"
# A made-up tool name can be anything the model wrote, even private text.
PRIVATE_TOOL_NAME = "ask synthetic.person@example.test"
PRIVATE_ITEM_ID = "synthetic-private-not-an-id"
MODEL_DOWN = ModelUnavailableError("synthetic outage", operation="generate", model="fake/text")


@pytest.fixture(autouse=True)
def capture_timing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


def records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.getMessage() == event]


def values(caplog: pytest.LogCaptureFixture, event: str, *names: str) -> list[tuple[object, ...]]:
    return [
        tuple(getattr(record, name, None) for name in names) for record in records(caplog, event)
    ]


async def test_an_answer_times_each_phase_model_step_tool_call_and_send(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    item = await seed_place(
        chat_stores, user_id, "Synthetic Meze", district="Beşiktaş", price="cheap", saved_days_ago=1
    )
    chat = build_chat(
        chat_stores,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"category": "restaurant"})),
            text_reply("A draft without the answer object."),
            cut_off_answer(),
            final_answer("en", "Your restaurant:", [item.id]),
        ],
    )
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    outcome = await chat.responder.respond(user_id, receipt, last_try=False)

    assert outcome is ChatOutcome.ANSWERED
    assert values(caplog, PHASE_TIMED_EVENT, "phase", "outcome") == [
        ("prepare", "answer"),
        ("agent", "ok"),
        ("send", "ok"),
        ("store", "ok"),
    ]
    assert values(caplog, STEP_TIMED_EVENT, "step", "kind", "outcome", "error") == [
        (1, "tool_step", "tool_calls", None),
        (2, "tool_step", "reply", None),
        (3, "answer_step", "error", "SchemaOutputError"),
        (4, "answer_step", "reply", None),
    ]
    assert values(caplog, TOOL_TIMED_EVENT, "tool", "outcome", "phase") == [
        ("begin_turn", "ok", "agent"),
        (SEARCH_ITEMS_TOOL, "ok", "agent"),
        ("result_cards", "ok", "agent"),
    ]
    (search,) = [
        record
        for record in records(caplog, TOOL_TIMED_EVENT)
        if record.tool == SEARCH_ITEMS_TOOL  # type: ignore[attr-defined]
    ]
    assert search.offered_items == 1  # type: ignore[attr-defined]
    send = records(caplog, PHASE_TIMED_EVENT)[2]
    assert (send.kind, send.results, send.complete) == ("answer", 1, True)  # type: ignore[attr-defined]
    # From when the user sent the text, as the platform dated it.
    assert isinstance(send.since_received_ms, float)  # type: ignore[attr-defined]
    assert values(caplog, RUN_TIMED_EVENT, "outcome") == [("answered",)]
    for record in [*records(caplog, PHASE_TIMED_EVENT), *records(caplog, STEP_TIMED_EVENT)]:
        assert record.duration_ms >= 0  # type: ignore[attr-defined]


async def test_a_model_outage_times_the_agent_as_an_error_and_the_run_as_a_retry(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    chat = build_chat(chat_stores, [MODEL_DOWN])
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    with pytest.raises(RetryLaterError):
        await chat.responder.respond(user_id, receipt, last_try=False)

    assert values(caplog, PHASE_TIMED_EVENT, "phase", "outcome", "error") == [
        ("prepare", "answer", None),
        ("agent", "error", "ModelUnavailableError"),
    ]
    assert values(caplog, STEP_TIMED_EVENT, "step", "outcome", "error") == [
        (1, "error", "ModelUnavailableError")
    ]
    assert values(caplog, RUN_TIMED_EVENT, "outcome", "error") == [("retry", "RetryLaterError")]


async def test_the_error_message_on_the_last_try_is_timed_as_its_own_send(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    chat = build_chat(chat_stores, [MODEL_DOWN])
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    outcome = await chat.responder.respond(user_id, receipt, last_try=True)

    assert outcome is ChatOutcome.FAILED
    assert values(caplog, PHASE_TIMED_EVENT, "phase", "kind") == [
        ("prepare", None),
        ("agent", None),
        ("send", "error_message"),
    ]
    assert values(caplog, RUN_TIMED_EVENT, "outcome") == [("failed",)]


async def test_an_answer_already_sent_is_timed_as_found_in_prepare(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    chat = build_chat(chat_stores, [final_answer("en", "Nothing saved yet.")])
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)
    await chat.responder.respond(user_id, receipt, last_try=False)
    caplog.clear()

    outcome = await chat.responder.respond(user_id, receipt, last_try=False)

    assert outcome is ChatOutcome.ALREADY_SENT
    assert values(caplog, PHASE_TIMED_EVENT, "phase", "outcome") == [("prepare", "already_sent")]
    assert values(caplog, RUN_TIMED_EVENT, "outcome") == [("already_sent",)]


async def test_chat_timing_records_hold_no_text_or_id_of_the_user_or_message(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    item = await seed_place(
        chat_stores, user_id, "Synthetic Meze", district="Beşiktaş", price="cheap", saved_days_ago=1
    )
    chat = build_chat(
        chat_stores,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"category": "restaurant"})),
            final_answer("en", "Your private restaurant:", [item.id]),
        ],
    )
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    await chat.responder.respond(user_id, receipt, last_try=False)

    timing = [record for record in caplog.records if record.getMessage().endswith("_timed")]
    assert timing
    logged = " ".join(str(record.__dict__) for record in timing)
    for private in (PRIVATE_TEXT, "Your private restaurant", "Beşiktaş", "Synthetic Meze"):
        assert private not in logged
    for identifier in (user_id, receipt, item.id):
        assert str(identifier) not in logged
    assert SENDER_ID not in logged


def summary_of(caplog: pytest.LogCaptureFixture) -> str:
    """The timing summary of the captured records, as of the worker's JSON lines."""
    return summarize(
        [{**record.__dict__, "message": record.getMessage()} for record in caplog.records]
    )


def summary_row(summary: str, table: str, part: str) -> str | None:
    section = summary.split(f"### {table}\n", 1)[1].split("###", 1)[0]
    return next((line for line in section.splitlines() if line.startswith(f"| {part} |")), None)


async def test_a_tool_name_that_is_no_tool_is_logged_as_unknown_tool(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    chat = build_chat(
        chat_stores,
        [tool_calls((PRIVATE_TOOL_NAME, {})), final_answer("en", "Nothing saved yet.")],
    )
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    assert await chat.responder.respond(user_id, receipt, last_try=False) is ChatOutcome.ANSWERED

    assert values(caplog, TOOL_TIMED_EVENT, "tool", "outcome") == [
        ("begin_turn", "ok"),
        (UNKNOWN_TOOL, "error"),
        ("result_cards", "ok"),
    ]
    assert values(caplog, "agent_tool_called", "tool") == [(UNKNOWN_TOOL,)]
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    assert "synthetic.person" not in logged
    summary = summary_of(caplog)
    assert "synthetic.person" not in summary
    assert summary_row(summary, "Chat: tool calls", UNKNOWN_TOOL) is not None
    # Every tool the model is offered is logged under its own name.
    offered = [tool.name for tool in chat.agent.generator.requests[0].tools]
    assert offered and [loggable_tool_name(name) for name in offered] == offered


async def test_a_tool_that_returns_an_error_is_timed_as_an_error_without_its_text(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    item = await seed_place(
        chat_stores, user_id, "Synthetic Meze", district="Beşiktaş", price="cheap", saved_days_ago=1
    )
    chat = build_chat(
        chat_stores,
        [
            tool_calls((GET_ITEM_TOOL, {"item_id": PRIVATE_ITEM_ID})),
            tool_calls((SEARCH_ITEMS_TOOL, {"category": "restaurant"})),
            final_answer("en", "Your restaurant:", [item.id]),
        ],
    )
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    assert await chat.responder.respond(user_id, receipt, last_try=False) is ChatOutcome.ANSWERED

    assert values(caplog, TOOL_TIMED_EVENT, "tool", "outcome", "error") == [
        ("begin_turn", "ok", None),
        (GET_ITEM_TOOL, "error", None),
        (SEARCH_ITEMS_TOOL, "ok", None),
        ("result_cards", "ok", None),
    ]
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    assert PRIVATE_ITEM_ID not in logged
    summary = summary_of(caplog)
    get_item = summary_row(summary, "Chat: tool calls", GET_ITEM_TOOL)
    search = summary_row(summary, "Chat: tool calls", SEARCH_ITEMS_TOOL)
    assert get_item is not None and get_item.endswith("| error: 1 |")
    assert search is not None and search.endswith("| - |")


async def test_an_answer_stopped_by_the_closed_window_is_timed_as_incomplete_without_a_wait(
    chat_stores: ChatStores, caplog: pytest.LogCaptureFixture
) -> None:
    user_id = await chat_stores.new_user(SENDER_ID)
    chat = build_chat(chat_stores, [final_answer("en", "Too late.")])
    # Sent long before the mock Send API's clock: Instagram's window has closed.
    chat_stores.texts_sent = -int(timedelta(days=2).total_seconds() // 60)
    receipt = await chat_stores.send_text(user_id, PRIVATE_TEXT)

    outcome = await chat.responder.respond(user_id, receipt, last_try=False)

    assert outcome is ChatOutcome.OUTSIDE_REPLY_WINDOW
    send = records(caplog, PHASE_TIMED_EVENT)[2]
    assert (send.phase, send.kind, send.outcome, send.complete) == (  # type: ignore[attr-defined]
        "send",
        "answer",
        "incomplete",
        False,
    )
    assert not hasattr(send, "since_received_ms")
    summary = summary_of(caplog)
    assert summary_row(summary, "Chat: text to answer", "send / answer") is None
    send_row = summary_row(summary, "Chat: phases", "send / answer")
    assert send_row is not None and send_row.endswith("| incomplete: 1 |")


@dataclass
class StubResponder:
    """Stands in for `ChatResponder`; it times one phase, as the real one does."""

    async def respond(
        self, user_id: uuid.UUID, receipt_id: uuid.UUID, *, last_try: bool
    ) -> ChatOutcome:
        with timed(logging.getLogger("app.agent.chat"), PHASE_TIMED_EVENT, phase="agent"):
            return ChatOutcome.ANSWERED


async def no_close() -> None:
    return None


async def test_the_worker_logs_the_queue_wait_under_a_random_run_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    due = datetime.now(UTC) - timedelta(seconds=2)
    user_id, receipt_id = uuid.uuid4(), uuid.uuid4()
    ctx: dict[str, Any] = {
        "chat_resources": ChatWorkerResources(
            responder=StubResponder(),  # type: ignore[arg-type]
            max_tries=3,
            retry_delay_seconds=1.0,
            close=no_close,
        ),
        "job_try": 2,
        "score": int(due.timestamp() * 1000),
        "enqueue_time": due - timedelta(seconds=30),
    }

    await answer_chat_message(ctx, user_id=str(user_id), message_receipt_id=str(receipt_id))

    (started,) = records(caplog, "chat_job_started")
    assert started.job_try == 2  # type: ignore[attr-defined]
    assert started.queue_wait_ms >= 2000  # type: ignore[attr-defined]
    assert started.since_queued_ms >= 32000  # type: ignore[attr-defined]
    run_id = started.chat_run_id  # type: ignore[attr-defined]
    assert len(run_id) == 32
    (phase,) = records(caplog, PHASE_TIMED_EVENT)
    assert (phase.chat_run_id, phase.job_try) == (run_id, 2)  # type: ignore[attr-defined]
    assert str(user_id) not in str(started.__dict__)
    assert str(receipt_id) not in str(started.__dict__)
