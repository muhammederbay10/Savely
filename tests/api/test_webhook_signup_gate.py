"""From a signed webhook through the signup gate, with the real endpoint, database and Redis.

Only the job queue is an in-memory stand-in. Each test uses senders of its own,
because the gate's Redis keys outlive a test.

These tests need Postgres with PostGIS and pgvector, and Redis. See `tests/database.py`.
"""

import logging
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from arq.connections import ArqRedis
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.base import SenderMessage
from app.api.webhooks import create_instagram_webhook_router
from app.config.base import Settings
from app.db.deletion import UserDataEraser
from app.db.models import PairingRequest, PairingStatus, PlatformAccount, SavedItem, User
from app.ingestion.jobs import ANSWER_CHAT_MESSAGE_JOB, INDEX_SAVED_ITEM_JOB, SEND_SIGNUP_REPLY_JOB
from app.ingestion.service import IngestionService
from app.ingestion.session_state import RedisIngestionState
from app.signup.erasure import SignupDataEraser
from app.signup.gate import GateDecision, SignupGate
from app.signup.replies import SignupAnswer, SignupReply, signup_payload
from app.signup.state import SignupState
from tests.conftest import (
    TEST_PAIRING_CODE_TTL_SECONDS,
    TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR,
    TEST_SIGNUP_REMINDER_INTERVAL_SECONDS,
    make_auth_settings,
)
from tests.db_factories import count_rows
from tests.signup.support import (
    NOW,
    PLATFORM,
    PROVIDER,
    add_linked_account,
    add_pairing_request,
    new_code,
)
from tests.webhooks import (
    REEL_SHARE,
    TEXT_QUESTION,
    QueuedJob,
    RecordingJobQueue,
    body_of,
    fixture_json,
    signed_headers,
)

WEBHOOK_PATH = "/webhooks/instagram"
SENT_AT_MILLISECONDS = int(NOW.timestamp() * 1000)


class FailingJobQueue(RecordingJobQueue):
    """A queue whose Redis is down."""

    async def enqueue(self, job_name: str, job_id: str, arguments: Mapping[str, Any]) -> bool:
        raise RedisConnectionError("synthetic outage")


@pytest.fixture
def job_queue() -> RecordingJobQueue:
    return RecordingJobQueue()


@pytest.fixture
def signup_state(ingestion_redis: ArqRedis) -> SignupState:
    return SignupState(ingestion_redis)


def build_gate(
    session_factory: async_sessionmaker[AsyncSession],
    signup_state: SignupState,
    job_queue: RecordingJobQueue,
    *,
    enabled: bool,
) -> SignupGate:
    return SignupGate(
        session_factory,
        signup_state,
        job_queue,
        make_auth_settings(),
        PROVIDER,
        required=enabled,
        clock=lambda: NOW,
    )


WebhookClientFactory = Callable[[bool], AsyncClient]


@pytest.fixture
async def webhooks_with_gate(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
    ingestion_state: RedisIngestionState,
    signup_state: SignupState,
) -> AsyncIterator[WebhookClientFactory]:
    clients: list[AsyncClient] = []

    def open_client(enabled: bool) -> AsyncClient:
        ingestion = IngestionService(
            session_factory,
            job_queue,
            ingestion_state,
            timedelta(seconds=settings.collection_hint_window_seconds),
        )
        gate = build_gate(session_factory, signup_state, job_queue, enabled=enabled)
        app = FastAPI()
        app.include_router(create_instagram_webhook_router(settings, ingestion, gate))
        client = AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")
        clients.append(client)
        return client

    yield open_client
    for client in clients:
        await client.aclose()


def new_sender() -> str:
    return str(uuid.uuid4().int)[:16]


def new_message_id() -> str:
    return f"aWdfZAGFAKEMID{uuid.uuid4().hex}"


def text_webhook(
    sender_id: str, text: str, *, message_id: str | None = None, payload: str | None = None
) -> bytes:
    body = fixture_json(TEXT_QUESTION)
    event = body["entry"][0]["messaging"][0]
    event["sender"]["id"] = sender_id
    event["timestamp"] = SENT_AT_MILLISECONDS
    event["message"] = {"mid": message_id or new_message_id(), "text": text}
    if payload is not None:
        event["message"]["quick_reply"] = {"payload": payload}
    return body_of(body)


def share_webhook(sender_id: str) -> bytes:
    body = fixture_json(REEL_SHARE)
    event = body["entry"][0]["messaging"][0]
    event["sender"]["id"] = sender_id
    event["timestamp"] = SENT_AT_MILLISECONDS
    event["message"]["mid"] = new_message_id()
    return body_of(body)


async def deliver(client: AsyncClient, body: bytes) -> None:
    response = await client.post(WEBHOOK_PATH, content=body, headers=signed_headers(body))
    assert response.status_code == 200


def signup_replies(job_queue: RecordingJobQueue) -> list[QueuedJob]:
    return job_queue.named(SEND_SIGNUP_REPLY_JOB)


def replies_sent(job_queue: RecordingJobQueue) -> list[str]:
    return [job.arguments["reply"] for job in signup_replies(job_queue)]


async def user_rows(session_factory: async_sessionmaker[AsyncSession]) -> int:
    async with session_factory() as session:
        return await count_rows(session, User)


async def stored_request(
    session_factory: async_sessionmaker[AsyncSession], request_id: uuid.UUID
) -> PairingRequest:
    async with session_factory() as session:
        statement = select(PairingRequest).where(PairingRequest.id == request_id)
        return (await session.execute(statement)).scalar_one()


async def open_request(session_factory: async_sessionmaker[AsyncSession], code: str) -> uuid.UUID:
    async with session_factory.begin() as session:
        return (await add_pairing_request(session, code)).id


async def linked_sender(session_factory: async_sessionmaker[AsyncSession]) -> str:
    sender_id = new_sender()
    async with session_factory.begin() as session:
        await add_linked_account(session, sender_id)
    return sender_id


# --- Senders without an account ----------------------------------------------


async def test_an_unlinked_sender_gets_the_invitation_and_nothing_is_stored(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    users_before = await user_rows(session_factory)
    sender_id = new_sender()

    await deliver(webhooks_with_gate(True), text_webhook(sender_id, "restaurants in Moda"))

    (job,) = job_queue.jobs
    assert job.name == SEND_SIGNUP_REPLY_JOB
    assert job.arguments == {
        "platform": PLATFORM,
        "sender_id": sender_id,
        "reply": SignupReply.INVITE.value,
        "request_id": None,
        "last_message_at": NOW.isoformat(),
    }
    assert await user_rows(session_factory) == users_before


async def test_an_unlinked_senders_share_is_not_saved_and_they_are_asked_to_send_it_again(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    users_before = await user_rows(session_factory)

    await deliver(webhooks_with_gate(True), share_webhook(new_sender()))

    assert replies_sent(job_queue) == [SignupReply.INVITE_AFTER_SHARE]
    assert job_queue.named(INDEX_SAVED_ITEM_JOB) == []
    async with session_factory() as session:
        assert await count_rows(session, SavedItem) == 0
    assert await user_rows(session_factory) == users_before


async def test_an_unlinked_sender_is_invited_only_once_per_interval(
    webhooks_with_gate: WebhookClientFactory, job_queue: RecordingJobQueue
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()

    await deliver(client, text_webhook(sender_id, "hello"))
    await deliver(client, text_webhook(sender_id, "hello again"))
    await deliver(client, share_webhook(sender_id))

    assert replies_sent(job_queue) == [SignupReply.INVITE]


async def test_with_the_gate_off_an_unlinked_sender_is_ingested_as_before(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    sender_id = new_sender()

    await deliver(webhooks_with_gate(False), text_webhook(sender_id, "restaurants in Moda"))

    assert signup_replies(job_queue) == []
    assert len(job_queue.named(ANSWER_CHAT_MESSAGE_JOB)) == 1
    async with session_factory() as session:
        assert (
            await count_rows(
                session, PlatformAccount, PlatformAccount.platform_user_id == sender_id
            )
            == 1
        )


# --- Linked senders ------------------------------------------------------------


async def test_a_linked_senders_messages_reach_ingestion(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    sender_id = await linked_sender(session_factory)
    client = webhooks_with_gate(True)

    await deliver(client, text_webhook(sender_id, "restaurants in Moda"))
    await deliver(client, share_webhook(sender_id))

    assert signup_replies(job_queue) == []
    assert len(job_queue.named(ANSWER_CHAT_MESSAGE_JOB)) == 1
    assert len(job_queue.named(INDEX_SAVED_ITEM_JOB)) == 1


# --- LINK codes ------------------------------------------------------------------


async def test_an_unlinked_sender_claims_a_code_and_is_asked_to_confirm(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    code = new_code()
    request_id = await open_request(session_factory, code)
    sender_id = new_sender()

    await deliver(webhooks_with_gate(True), text_webhook(sender_id, f"LINK {code[:4]}-{code[4:]}"))

    (job,) = signup_replies(job_queue)
    assert job.arguments["reply"] == SignupReply.CONFIRM_LINK
    assert job.arguments["request_id"] == str(request_id)
    request = await stored_request(session_factory, request_id)
    assert (request.status, request.claimed_platform_user_id) == (PairingStatus.CLAIMED, sender_id)
    async with session_factory() as session:
        assert (
            await count_rows(
                session, PlatformAccount, PlatformAccount.platform_user_id == sender_id
            )
            == 0
        )


@pytest.mark.parametrize("enabled", [True, False])
async def test_a_code_from_a_linked_sender_never_reaches_chat(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
    enabled: bool,
) -> None:
    code = new_code()
    await open_request(session_factory, code)
    sender_id = await linked_sender(session_factory)

    await deliver(webhooks_with_gate(enabled), text_webhook(sender_id, f"link {code}"))

    assert replies_sent(job_queue) == [SignupReply.CONFIRM_LINK]
    assert job_queue.named(ANSWER_CHAT_MESSAGE_JOB) == []


async def test_a_code_delivered_twice_is_claimed_and_answered_once(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    code = new_code()
    await open_request(session_factory, code)
    body = text_webhook(new_sender(), f"LINK {code}")
    client = webhooks_with_gate(True)

    await deliver(client, body)
    await deliver(client, body)

    assert replies_sent(job_queue) == [SignupReply.CONFIRM_LINK]


async def test_a_code_someone_else_claimed_is_reported_as_used(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    code = new_code()
    request_id = await open_request(session_factory, code)
    first_sender = new_sender()
    client = webhooks_with_gate(True)

    await deliver(client, text_webhook(first_sender, f"LINK {code}"))
    await deliver(client, text_webhook(new_sender(), f"LINK {code}"))

    assert replies_sent(job_queue) == [SignupReply.CONFIRM_LINK, SignupReply.CODE_USED]
    request = await stored_request(session_factory, request_id)
    assert request.claimed_platform_user_id == first_sender


async def test_after_too_many_wrong_codes_even_a_right_one_is_refused_unread(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    code = new_code()
    request_id = await open_request(session_factory, code)
    sender_id = new_sender()
    client = webhooks_with_gate(True)

    for _ in range(TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR):
        await deliver(client, text_webhook(sender_id, f"LINK {new_code()}"))
    await deliver(client, text_webhook(sender_id, f"LINK {code}"))

    assert replies_sent(job_queue) == [
        *[SignupReply.CODE_NOT_WORKING] * TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR,
        SignupReply.TOO_MANY_ATTEMPTS,
    ]
    assert (await stored_request(session_factory, request_id)).status == PairingStatus.OPEN


async def test_a_wrong_code_delivered_twice_counts_once(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    sender_id = new_sender()
    wrong = text_webhook(sender_id, f"LINK {new_code()}")
    client = webhooks_with_gate(True)

    for _ in range(TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR):
        await deliver(client, wrong)
    code = new_code()
    await open_request(session_factory, code)
    await deliver(client, text_webhook(sender_id, f"LINK {code}"))

    assert replies_sent(job_queue) == [SignupReply.CODE_NOT_WORKING, SignupReply.CONFIRM_LINK]


async def test_neither_the_code_nor_the_sender_is_logged(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    code = new_code()
    await open_request(session_factory, code)
    sender_id = new_sender()
    client = webhooks_with_gate(True)

    with caplog.at_level(logging.DEBUG):
        await deliver(client, text_webhook(sender_id, f"LINK {code}"))
        await deliver(client, text_webhook(sender_id, f"LINK {new_code()}"))
        await deliver(client, text_webhook(new_sender(), "hello"))

    events = {record.getMessage() for record in caplog.records}
    assert {"signup_code_claimed", "signup_invitation_queued"} <= events
    logged = " ".join(f"{record.getMessage()} {record.__dict__}" for record in caplog.records)
    assert code not in logged
    assert sender_id not in logged


# --- Taps on the Instagram confirmation -----------------------------------------


async def claimed_request(
    client: AsyncClient, session_factory: async_sessionmaker[AsyncSession], sender_id: str
) -> uuid.UUID:
    code = new_code()
    request_id = await open_request(session_factory, code)
    await deliver(client, text_webhook(sender_id, f"LINK {code}"))
    return request_id


async def test_yes_confirms_the_request_on_instagram(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    request_id = await claimed_request(client, session_factory, sender_id)

    payload = signup_payload(SignupAnswer.YES, request_id)
    await deliver(client, text_webhook(sender_id, "Yes, link", payload=payload))

    assert replies_sent(job_queue)[-1] == SignupReply.CONFIRMED_ON_INSTAGRAM
    request = await stored_request(session_factory, request_id)
    assert request.instagram_confirmed_at == NOW


async def test_no_cancels_the_request(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    request_id = await claimed_request(client, session_factory, sender_id)

    payload = signup_payload(SignupAnswer.NO, request_id)
    await deliver(client, text_webhook(sender_id, "No", payload=payload))

    assert replies_sent(job_queue)[-1] == SignupReply.CANCELLED
    assert (await stored_request(session_factory, request_id)).status == PairingStatus.CANCELLED


async def test_someone_elses_tap_payload_changes_nothing(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    request_id = await claimed_request(client, session_factory, new_sender())

    payload = signup_payload(SignupAnswer.YES, request_id)
    await deliver(client, text_webhook(new_sender(), "Yes, link", payload=payload))

    assert replies_sent(job_queue)[-1] == SignupReply.NOT_OPEN
    assert (await stored_request(session_factory, request_id)).instagram_confirmed_at is None


# --- Failures --------------------------------------------------------------------


async def test_an_invitation_that_could_not_be_queued_is_sent_on_the_redelivery(
    session_factory: async_sessionmaker[AsyncSession],
    signup_state: SignupState,
    job_queue: RecordingJobQueue,
) -> None:
    message = SenderMessage(
        platform=PLATFORM,
        sender_id=new_sender(),
        message_id=new_message_id(),
        received_at=datetime(2026, 12, 2, 11, 59, tzinfo=UTC),
        is_share=False,
        text="hello",
    )
    failing = build_gate(session_factory, signup_state, FailingJobQueue(), enabled=True)
    working = build_gate(session_factory, signup_state, job_queue, enabled=True)

    with pytest.raises(RedisError):
        await failing.admit(message)
    decision = await working.admit(message)

    assert decision is GateDecision.HANDLED
    assert replies_sent(job_queue) == [SignupReply.INVITE]


# --- Recovery messages for a sender stuck in signup -------------------------------


async def test_a_sender_who_claimed_but_did_not_tap_gets_the_confirmation_again(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    request_id = await claimed_request(client, session_factory, sender_id)

    await deliver(client, text_webhook(sender_id, "hello? what now"))

    reminder = signup_replies(job_queue)[-1]
    assert reminder.arguments["reply"] == SignupReply.CONFIRM_LINK
    assert reminder.arguments["request_id"] == str(request_id)


async def test_a_sender_who_tapped_yes_is_told_to_finish_on_the_website(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    request_id = await claimed_request(client, session_factory, sender_id)
    payload = signup_payload(SignupAnswer.YES, request_id)
    await deliver(client, text_webhook(sender_id, "Yes, link", payload=payload))

    await deliver(client, share_webhook(sender_id))

    assert replies_sent(job_queue)[-1] == SignupReply.FINISH_ON_WEBSITE
    assert not job_queue.named(INDEX_SAVED_ITEM_JOB)


async def test_a_sender_whose_claim_expired_gets_the_signup_link_again(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    async with session_factory.begin() as session:
        await add_pairing_request(
            session,
            new_code(),
            status=PairingStatus.CLAIMED,
            claimed_by=sender_id,
            expires_at=NOW - timedelta(seconds=1),
        )

    await deliver(client, text_webhook(sender_id, "hi"))

    assert replies_sent(job_queue) == [SignupReply.INVITE]


async def test_a_sender_who_deleted_their_data_is_invited_to_sign_up_again(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
    signup_state: SignupState,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = await linked_sender(session_factory)
    async with session_factory() as session:
        statement = select(PlatformAccount.user_id).where(
            PlatformAccount.platform_user_id == sender_id
        )
        user_id = (await session.execute(statement)).scalar_one()
    await UserDataEraser(
        session_factory, [SignupDataEraser(session_factory, signup_state, job_queue)]
    ).erase(user_id)

    await deliver(client, text_webhook(sender_id, "are my saves still there?"))

    assert replies_sent(job_queue) == [SignupReply.INVITE]


async def test_a_reminder_after_a_claim_is_not_muted_by_the_first_invitation(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    await deliver(client, text_webhook(sender_id, "hi"))
    await claimed_request(client, session_factory, sender_id)

    await deliver(client, text_webhook(sender_id, "did it work?"))

    assert replies_sent(job_queue) == [
        SignupReply.INVITE,
        SignupReply.CONFIRM_LINK,
        SignupReply.CONFIRM_LINK,
    ]


async def test_finish_on_the_website_is_not_muted_by_an_earlier_reminder(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    request_id = await claimed_request(client, session_factory, sender_id)
    await deliver(client, text_webhook(sender_id, "what now?"))
    payload = signup_payload(SignupAnswer.YES, request_id)
    await deliver(client, text_webhook(sender_id, "Yes, link", payload=payload))

    await deliver(client, text_webhook(sender_id, "and now?"))

    assert replies_sent(job_queue)[-2:] == [
        SignupReply.CONFIRMED_ON_INSTAGRAM,
        SignupReply.FINISH_ON_WEBSITE,
    ]


async def test_a_reminder_about_a_claim_waits_no_longer_than_the_code_lives(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    ingestion_redis: ArqRedis,
) -> None:
    client = webhooks_with_gate(True)
    sender_id = new_sender()
    await claimed_request(client, session_factory, sender_id)

    await deliver(client, text_webhook(sender_id, "hello?"))

    ttl = await ingestion_redis.ttl(f"savely:signup:{PLATFORM}:{sender_id}:reminder")
    assert 0 < ttl <= TEST_PAIRING_CODE_TTL_SECONDS < TEST_SIGNUP_REMINDER_INTERVAL_SECONDS


# --- "Delete my data" while a message is on its way ------------------------------


class EraseAfterAdmitting(SignupGate):
    """Deletes the sender's user right after the gate lets their message through."""

    def __init__(self, eraser: UserDataEraser, user_id: uuid.UUID, gate: SignupGate) -> None:
        self.__dict__.update(gate.__dict__)
        self._eraser = eraser
        self._user_id = user_id

    async def admit(self, message: SenderMessage) -> GateDecision:
        decision = await super().admit(message)
        await self._eraser.erase(self._user_id)
        return decision


async def test_a_message_arriving_during_delete_my_data_does_not_create_a_new_account(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
    ingestion_state: RedisIngestionState,
    signup_state: SignupState,
) -> None:
    sender_id = new_sender()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, sender_id)
    eraser = UserDataEraser(
        session_factory, [SignupDataEraser(session_factory, signup_state, job_queue)]
    )
    gate = EraseAfterAdmitting(
        eraser, user_id, build_gate(session_factory, signup_state, job_queue, enabled=True)
    )
    ingestion = IngestionService(
        session_factory,
        job_queue,
        ingestion_state,
        timedelta(seconds=settings.collection_hint_window_seconds),
    )
    app = FastAPI()
    app.include_router(create_instagram_webhook_router(settings, ingestion, gate))
    users_before = await user_rows(session_factory)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        await deliver(client, text_webhook(sender_id, "what did I save?"))

    assert await user_rows(session_factory) == users_before - 1
    assert not job_queue.named(ANSWER_CHAT_MESSAGE_JOB)
    assert replies_sent(job_queue) == [SignupReply.INVITE]


async def test_a_right_code_does_not_count_as_a_wrong_one(
    webhooks_with_gate: WebhookClientFactory,
    session_factory: async_sessionmaker[AsyncSession],
    job_queue: RecordingJobQueue,
) -> None:
    sender_id = new_sender()
    client = webhooks_with_gate(True)
    code = new_code()
    await open_request(session_factory, code)

    await deliver(client, text_webhook(sender_id, f"LINK {code}"))
    for _ in range(TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR):
        await deliver(client, text_webhook(sender_id, f"LINK {new_code()}"))

    assert replies_sent(job_queue) == [
        SignupReply.CONFIRM_LINK,
        *[SignupReply.CODE_NOT_WORKING] * TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR,
    ]
