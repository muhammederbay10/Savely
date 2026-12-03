"""Save confirmations and collection confirmations quote the reel they are about (SAV-41).

The message ids come from the recorded, anonymized webhooks of a DM share and
of a save into the collaborative collection (`tests/fixtures/webhooks/`). The
Send API is a scripted mock answering with the synthetic payloads in
`tests/fixtures/send_api/`.
"""

import uuid
from pathlib import Path

import httpx
import pytest

from app.adapters.instagram import InstagramShare, parse_webhook, to_capture_event
from app.agent.replies.quoting import QuoteOutcome
from app.pipeline.steps.confirm import Confirmation, ConfirmationStatus, SaveConfirmer
from tests.agent.support import NOW, RECIPIENT_ID, build_messenger, json_response, sent

WEBHOOKS = Path(__file__).parents[2] / "fixtures" / "webhooks"
DM_SHARE = "instagram_reel_share.json"
COLLECTION_SAVE = "instagram_collection_save_reel_1.json"


def saved_message_id(webhook: str) -> str:
    """The `mid` ingestion stores as the item's `source_message_id` for a recorded webhook."""
    (share,) = parse_webhook((WEBHOOKS / webhook).read_bytes())
    assert isinstance(share, InstagramShare)
    message_id = to_capture_event(share, uuid.uuid4()).source_message_id
    assert message_id is not None
    return message_id


def refused() -> httpx.Response:
    return json_response("synthetic_error_invalid_parameter.json", 400)


def replied_to(bodies: list[object]) -> list[str | None]:
    return [body.get("reply_to", {}).get("mid") for body in bodies]  # type: ignore[attr-defined]


async def confirm(confirmer: SaveConfirmer, source_message_id: str | None) -> Confirmation:
    return await confirmer.confirm(
        recipient_id=RECIPIENT_ID,
        note="Saved: a synthetic car review",
        note_language="en",
        collection=None,
        source_message_id=source_message_id,
        last_user_message_at=NOW,
    )


@pytest.mark.parametrize("webhook", [DM_SHARE, COLLECTION_SAVE])
async def test_the_save_confirmation_quotes_the_saved_reel(webhook: str) -> None:
    message_id = saved_message_id(webhook)
    under_test = build_messenger([sent()])

    confirmation = await confirm(SaveConfirmer(under_test.messenger), message_id)

    assert replied_to(under_test.api.bodies()) == [message_id]
    assert confirmation.status is ConfirmationStatus.SENT
    assert confirmation.to_output()["quote"] == QuoteOutcome.QUOTED


@pytest.mark.parametrize("webhook", [DM_SHARE, COLLECTION_SAVE])
async def test_the_collection_confirmation_quotes_the_saved_reel(webhook: str) -> None:
    message_id = saved_message_id(webhook)
    under_test = build_messenger([sent()])

    confirmation = await SaveConfirmer(under_test.messenger).confirm_collection(
        recipient_id=RECIPIENT_ID,
        language="en",
        collection="Food",
        source_message_id=message_id,
        last_user_message_at=NOW,
    )

    assert replied_to(under_test.api.bodies()) == [message_id]
    assert confirmation.to_output()["quote"] == QuoteOutcome.QUOTED


async def test_a_refused_quote_is_confirmed_once_as_a_plain_message() -> None:
    under_test = build_messenger([refused(), sent()])

    confirmation = await confirm(SaveConfirmer(under_test.messenger), saved_message_id(DM_SHARE))

    assert replied_to(under_test.api.bodies()) == [saved_message_id(DM_SHARE), None]
    assert confirmation.status is ConfirmationStatus.SENT
    assert confirmation.to_output()["quote"] == QuoteOutcome.REFUSED_SENT_PLAIN


async def test_a_refused_quote_and_plain_message_is_recorded_as_failed_after_two_requests() -> None:
    under_test = build_messenger([refused(), refused()])

    confirmation = await confirm(SaveConfirmer(under_test.messenger), saved_message_id(DM_SHARE))

    assert len(under_test.api.requests) == 2
    assert confirmation.status is ConfirmationStatus.FAILED
    assert confirmation.reason == "MessengerRequestError"
    assert confirmation.to_output()["quote"] is None


async def test_a_confirmation_whose_delivery_is_unknown_is_not_sent_again() -> None:
    under_test = build_messenger([httpx.Response(503)])

    confirmation = await confirm(SaveConfirmer(under_test.messenger), saved_message_id(DM_SHARE))

    assert len(under_test.api.requests) == 1
    assert confirmation.status is ConfirmationStatus.FAILED
    assert confirmation.reason == "MessengerDeliveryUnknownError"


async def test_an_item_without_a_message_id_is_confirmed_with_a_plain_message() -> None:
    under_test = build_messenger([sent()])

    confirmation = await confirm(SaveConfirmer(under_test.messenger), None)

    assert replied_to(under_test.api.bodies()) == [None]
    assert confirmation.to_output()["quote"] == QuoteOutcome.NO_SOURCE_MESSAGE
