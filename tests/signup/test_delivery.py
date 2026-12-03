"""Sending signup replies: fixed texts, and the confirmation with the request's masked email."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.instagram_profiles import ProfileLookupError
from app.agent.replies.messenger import (
    MessengerDeliveryUnknownError,
    OutgoingMessage,
    SendResult,
    SendStatus,
)
from app.db.models import PairingRequest, PairingStatus
from app.signup.delivery import DeliveryOutcome, SignupReplySender
from app.signup.replies import SignupAnswer, SignupReplies, SignupReply, read_signup_tap
from tests.signup.support import (
    CODE_LIFETIME,
    MASKED_EMAIL,
    NOW,
    PLATFORM,
    add_linked_account,
    add_pairing_request,
    new_code,
)

SIGNUP_URL = "https://signup.example.test/"
SENDER_ID = "1000000000000201"
LAST_MESSAGE_AT = NOW - timedelta(minutes=1)


@dataclass
class RecordingMessenger:
    status: SendStatus = SendStatus.SENT
    error: Exception | None = None
    sent: list[tuple[str, OutgoingMessage, datetime]] = field(default_factory=list)

    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        if self.error is not None:
            raise self.error
        self.sent.append((recipient_id, message, last_user_message_at))
        return SendResult(status=self.status, message_id="synthetic-mid", attempts=1)


@dataclass
class FakeProfiles:
    username_found: str | None = "savely.fan"
    fails: bool = False

    async def username(self, sender_id: str) -> str | None:
        if self.fails:
            raise ProfileLookupError("synthetic outage")
        return self.username_found


def sender_with(
    session_factory: async_sessionmaker[AsyncSession],
    messenger: RecordingMessenger,
    profiles: FakeProfiles | None = None,
) -> SignupReplySender:
    return SignupReplySender(
        session_factory,
        SignupReplies(SIGNUP_URL, timedelta(minutes=10)),
        messenger,
        profiles or FakeProfiles(),
        clock=lambda: NOW,
    )


async def claimed_request(
    session_factory: async_sessionmaker[AsyncSession],
    expires_at: datetime = NOW + CODE_LIFETIME,
) -> uuid.UUID:
    async with session_factory.begin() as session:
        request = await add_pairing_request(
            session,
            new_code(),
            expires_at=expires_at,
            status=PairingStatus.CLAIMED,
            claimed_by=SENDER_ID,
        )
        return request.id


async def stored_request(
    session_factory: async_sessionmaker[AsyncSession], request_id: uuid.UUID
) -> PairingRequest:
    async with session_factory() as session:
        statement = select(PairingRequest).where(PairingRequest.id == request_id)
        return (await session.execute(statement)).scalar_one()


async def test_a_fixed_reply_is_sent_within_the_senders_reply_window(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    messenger = RecordingMessenger()

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.INVITE, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.SENT
    ((recipient, message, last_message_at),) = messenger.sent
    assert (recipient, last_message_at) == (SENDER_ID, LAST_MESSAGE_AT)
    assert message.text.endswith(SIGNUP_URL)


async def test_the_confirmation_names_the_email_and_keeps_the_senders_handle(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    request_id = await claimed_request(session_factory)
    messenger = RecordingMessenger()

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.CONFIRM_LINK, request_id, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.SENT
    ((_, message, _),) = messenger.sent
    assert MASKED_EMAIL in message.text
    taps = [read_signup_tap(button.payload) for button in message.quick_replies]
    assert [(tap.answer, tap.request_id) for tap in taps if tap is not None] == [
        (SignupAnswer.YES, request_id),
        (SignupAnswer.NO, request_id),
    ]
    assert (await stored_request(session_factory, request_id)).claimed_handle == "savely.fan"


async def test_a_failed_handle_lookup_still_sends_the_confirmation(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    request_id = await claimed_request(session_factory)
    messenger = RecordingMessenger()

    await sender_with(session_factory, messenger, FakeProfiles(fails=True)).send(
        PLATFORM, SENDER_ID, SignupReply.CONFIRM_LINK, request_id, LAST_MESSAGE_AT
    )

    ((_, message, _),) = messenger.sent
    assert MASKED_EMAIL in message.text
    assert (await stored_request(session_factory, request_id)).claimed_handle is None


async def test_a_request_that_expired_before_sending_gets_not_open_instead(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    request_id = await claimed_request(session_factory, expires_at=NOW)
    messenger = RecordingMessenger()

    await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.CONFIRM_LINK, request_id, LAST_MESSAGE_AT
    )

    ((_, message, _),) = messenger.sent
    assert MASKED_EMAIL not in message.text
    assert message.quick_replies == ()
    assert (await stored_request(session_factory, request_id)).status == PairingStatus.EXPIRED


async def test_the_confirmation_needs_a_request(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    with pytest.raises(ValueError, match="request id"):
        await sender_with(session_factory, RecordingMessenger()).send(
            PLATFORM, SENDER_ID, SignupReply.CONFIRM_LINK, None, LAST_MESSAGE_AT
        )


async def test_a_message_meta_may_have_received_is_not_retried(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    error = MessengerDeliveryUnknownError(
        "synthetic timeout", status=None, error_code=None, error_subcode=None, attempts=1
    )
    messenger = RecordingMessenger(error=error)

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.INVITE, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.NOT_SENT


async def test_a_reply_after_the_window_closed_is_reported_as_skipped(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    messenger = RecordingMessenger(status=SendStatus.OUTSIDE_REPLY_WINDOW)

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.INVITE, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.OUTSIDE_REPLY_WINDOW


@pytest.mark.parametrize(
    "reply", [SignupReply.INVITE, SignupReply.INVITE_AFTER_SHARE, SignupReply.FINISH_ON_WEBSITE]
)
async def test_an_invitation_is_not_sent_to_a_sender_linked_since_it_was_queued(
    session_factory: async_sessionmaker[AsyncSession], reply: SignupReply
) -> None:
    messenger = RecordingMessenger()
    async with session_factory.begin() as session:
        await add_linked_account(session, SENDER_ID)

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, reply, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.NO_LONGER_FITS
    assert messenger.sent == []


async def test_linked_is_not_sent_to_a_sender_whose_account_was_deleted_since(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    messenger = RecordingMessenger()

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.LINKED, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.NO_LONGER_FITS
    assert messenger.sent == []


async def test_linked_is_sent_to_a_linked_sender(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    messenger = RecordingMessenger()
    async with session_factory.begin() as session:
        await add_linked_account(session, SENDER_ID)

    outcome = await sender_with(session_factory, messenger).send(
        PLATFORM, SENDER_ID, SignupReply.LINKED, None, LAST_MESSAGE_AT
    )

    assert outcome is DeliveryOutcome.SENT
