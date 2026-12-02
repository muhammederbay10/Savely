"""The save note: what the model wrote, in the user's language, or a short English fallback."""

import logging
from datetime import datetime

import pytest

from app.agent.replies.messenger import (
    MAX_TEXT_BYTES,
    MessengerDeliveryUnknownError,
    OutgoingMessage,
    SendResult,
    SendStatus,
)
from app.agent.replies.quoting import QuoteOutcome
from app.agent.replies.templates import FALLBACK_LANGUAGE, FALLBACK_SAVE_NOTE
from app.pipeline.steps.confirm import (
    Confirmation,
    ConfirmationStatus,
    LanguageChoice,
    NoteProblem,
    SaveConfirmer,
    SkipReason,
)
from tests.pipeline.support import SHARED_AT, RecordingMessenger

RECIPIENT = "1000000000000141"
PIZZA_NOTE = "Saved: White Pizza, a pizza place in Maslak"


async def confirm(
    messenger: RecordingMessenger,
    *,
    note: str | None = PIZZA_NOTE,
    note_language: str | None = "en",
    recipient: str | None = RECIPIENT,
    collection: str | None = None,
) -> Confirmation:
    return await SaveConfirmer(messenger).confirm(
        recipient_id=recipient,
        note=note,
        note_language=note_language,
        collection=collection,
        source_message_id=None,
        last_user_message_at=SHARED_AT,
    )


@pytest.mark.parametrize(
    ("note", "note_language", "used", "choice"),
    [
        (PIZZA_NOTE, "en-GB", "en-GB", LanguageChoice.USER),
        ("تم الحفظ: وايت بيتزا، مطعم بيتزا في مسلك", "ar", "ar", LanguageChoice.USER),
        ("Gespeichert: ein Lerntipp zu Karteikarten", "de", "de", LanguageChoice.USER),
        (PIZZA_NOTE, None, FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_LANGUAGE),
    ],
    ids=["english", "arabic", "german", "language-unknown"],
)
async def test_the_note_the_model_wrote_is_sent_as_it_is_in_the_language_it_was_written_in(
    note: str, note_language: str | None, used: str, choice: LanguageChoice
) -> None:
    messenger = RecordingMessenger()

    confirmation = await confirm(messenger, note=note, note_language=note_language)

    assert messenger.sent == [(RECIPIENT, note)]
    assert confirmation.to_output() == {
        "status": ConfirmationStatus.SENT,
        "reason": None,
        "language": used,
        "language_choice": choice,
        "quote": QuoteOutcome.NO_SOURCE_MESSAGE,
        "note_problem": None,
    }


async def test_without_a_named_collection_the_note_says_nothing_about_collections() -> None:
    messenger = RecordingMessenger()

    await confirm(messenger, collection=None)

    assert messenger.sent == [(RECIPIENT, PIZZA_NOTE)]


@pytest.mark.parametrize(
    ("note", "note_language", "collection"),
    [(PIZZA_NOTE, "en", "Food"), ("تم الحفظ: فيلم رعب", "ar", "أفلام")],
)
async def test_a_collection_the_user_named_is_in_the_one_note_as_they_wrote_it(
    note: str, note_language: str, collection: str
) -> None:
    messenger = RecordingMessenger()

    await confirm(messenger, note=note, note_language=note_language, collection=collection)

    assert messenger.sent == [(RECIPIENT, f"{note} · 📁 {collection}")]


async def test_a_note_broken_over_lines_is_sent_on_one_line() -> None:
    messenger = RecordingMessenger()

    await confirm(messenger, note="  Saved: White Pizza,\na pizza place\tin Maslak \n")

    assert messenger.sent == [(RECIPIENT, PIZZA_NOTE)]


@pytest.mark.parametrize(
    ("note", "problem"),
    [
        (None, NoteProblem.MISSING),
        (" \n ", NoteProblem.EMPTY),
        ("Gespeichert " * MAX_TEXT_BYTES, NoteProblem.TOO_LONG),
    ],
    ids=["missing", "empty", "too-long"],
)
async def test_a_note_that_cant_be_sent_is_replaced_by_a_short_english_note_and_logged(
    note: str | None, problem: NoteProblem, caplog: pytest.LogCaptureFixture
) -> None:
    messenger = RecordingMessenger()

    with caplog.at_level(logging.WARNING):
        confirmation = await confirm(messenger, note=note, note_language="de", collection="Lernen")

    assert messenger.sent == [(RECIPIENT, f"{FALLBACK_SAVE_NOTE} · 📁 Lernen")]
    assert confirmation.status is ConfirmationStatus.SENT
    assert confirmation.language == FALLBACK_LANGUAGE
    assert confirmation.language_choice is LanguageChoice.FALLBACK_NO_NOTE
    assert confirmation.note_problem is problem
    [record] = [record for record in caplog.records if record.message == "save_note_fallback"]
    assert record.__dict__["problem"] == problem
    assert "Gespeichert" not in caplog.text


async def test_without_an_account_on_the_platform_nothing_is_sent() -> None:
    messenger = RecordingMessenger()

    confirmation = await confirm(messenger, recipient=None)

    assert messenger.sent == []
    assert confirmation.status is ConfirmationStatus.SKIPPED
    assert confirmation.reason == SkipReason.NO_RECIPIENT


class FailingMessenger(RecordingMessenger):
    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        raise MessengerDeliveryUnknownError(
            "synthetic timeout", status=None, error_code=None, error_subcode=None, attempts=1
        )


class ClosedWindowMessenger(RecordingMessenger):
    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        return SendResult(status=SendStatus.OUTSIDE_REPLY_WINDOW, message_id=None, attempts=0)


async def test_a_failed_send_is_recorded_and_not_tried_again() -> None:
    confirmation = await confirm(FailingMessenger())

    assert confirmation.status is ConfirmationStatus.FAILED
    assert confirmation.reason == "MessengerDeliveryUnknownError"


async def test_a_closed_reply_window_is_recorded() -> None:
    confirmation = await confirm(ClosedWindowMessenger())

    assert confirmation.status is ConfirmationStatus.OUTSIDE_REPLY_WINDOW
