"""The `send_signup_reply` job reads its text arguments back into typed values."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime

import pytest
from pydantic import ValidationError

from app.agent.worker import send_signup_reply
from app.signup.delivery import DeliveryOutcome
from app.signup.replies import SignupReply
from tests.signup.support import NOW, PLATFORM

SENDER_ID = "1000000000000301"
# The worker keeps the sender in arq's context under this name.
SIGNUP_SENDER_KEY = "signup_reply_sender"


@dataclass
class RecordingSender:
    calls: list[tuple[str, str, SignupReply, uuid.UUID | None, datetime]] = field(
        default_factory=list
    )

    async def send(
        self,
        platform: str,
        sender_id: str,
        reply: SignupReply,
        request_id: uuid.UUID | None,
        last_message_at: datetime,
    ) -> DeliveryOutcome:
        self.calls.append((platform, sender_id, reply, request_id, last_message_at))
        return DeliveryOutcome.SENT


async def test_the_job_passes_typed_arguments_and_returns_the_outcomes_name() -> None:
    sender = RecordingSender()
    request_id = uuid.uuid4()

    result = await send_signup_reply(
        {SIGNUP_SENDER_KEY: sender},
        platform=PLATFORM,
        sender_id=SENDER_ID,
        reply=SignupReply.CONFIRM_LINK.value,
        request_id=str(request_id),
        last_message_at=NOW.isoformat(),
    )

    assert result == "sent"
    assert sender.calls == [(PLATFORM, SENDER_ID, SignupReply.CONFIRM_LINK, request_id, NOW)]


async def test_the_job_refuses_a_reply_the_gate_never_queues() -> None:
    with pytest.raises(ValueError, match="surprise"):
        await send_signup_reply(
            {SIGNUP_SENDER_KEY: RecordingSender()},
            platform=PLATFORM,
            sender_id=SENDER_ID,
            reply="surprise",
            request_id=None,
            last_message_at=NOW.isoformat(),
        )


async def test_the_job_refuses_an_unknown_platform() -> None:
    with pytest.raises(ValidationError):
        await send_signup_reply(
            {SIGNUP_SENDER_KEY: RecordingSender()},
            platform="myspace",
            sender_id=SENDER_ID,
            reply=SignupReply.INVITE.value,
            request_id=None,
            last_message_at=NOW.isoformat(),
        )
