"""The signup gate's Redis state: the reminder limit and the wrong-code count."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from arq.connections import ArqRedis

from app.signup.state import FAILED_CLAIMS_WINDOW, REPLY_JOBS_WINDOW, SignupState

PLATFORM = "instagram"
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
INTERVAL = timedelta(hours=1)


@pytest.fixture
def state(ingestion_redis: ArqRedis) -> SignupState:
    return SignupState(ingestion_redis)


@pytest.fixture
def sender_id() -> str:
    return f"synthetic-sender-{uuid.uuid4()}"


async def signup_keys(redis: ArqRedis, sender_id: str) -> list[bytes]:
    return [key async for key in redis.scan_iter(match=f"savely:signup:*{sender_id}*")]


async def test_only_the_first_invitation_within_the_interval_gets_a_slot(
    state: SignupState, sender_id: str
) -> None:
    assert await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)
    assert not await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)


async def test_the_reminder_slot_expires_after_the_interval(
    state: SignupState, ingestion_redis: ArqRedis, sender_id: str
) -> None:
    await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)

    (key,) = await signup_keys(ingestion_redis, sender_id)
    assert 0 < await ingestion_redis.ttl(key) <= INTERVAL.total_seconds()


async def test_a_released_slot_can_be_taken_again(state: SignupState, sender_id: str) -> None:
    await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)
    await state.release_reminder_slot(PLATFORM, sender_id)

    assert await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)


async def test_senders_have_separate_slots(state: SignupState, sender_id: str) -> None:
    await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)

    assert await state.take_reminder_slot(PLATFORM, f"{sender_id}-other", INTERVAL)


async def test_a_repeated_delivery_of_a_code_counts_once(
    state: SignupState, sender_id: str
) -> None:
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-1", NOW)
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-1", NOW)

    assert await state.take_claim_attempt(PLATFORM, sender_id, "mid-2", NOW) == 2


async def test_attempts_older_than_the_window_no_longer_count(
    state: SignupState, sender_id: str
) -> None:
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-old", NOW - FAILED_CLAIMS_WINDOW)
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-new", NOW - timedelta(minutes=1))

    assert await state.take_claim_attempt(PLATFORM, sender_id, "mid-now", NOW) == 2


async def test_a_forgotten_attempt_no_longer_counts(state: SignupState, sender_id: str) -> None:
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-1", NOW)
    await state.forget_claim_attempt(PLATFORM, sender_id, "mid-1")

    assert await state.take_claim_attempt(PLATFORM, sender_id, "mid-2", NOW) == 1


async def test_the_wrong_code_count_expires_by_itself(
    state: SignupState, ingestion_redis: ArqRedis, sender_id: str
) -> None:
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-1", NOW)

    (key,) = await signup_keys(ingestion_redis, sender_id)
    assert 0 < await ingestion_redis.ttl(key) <= FAILED_CLAIMS_WINDOW.total_seconds()


async def test_erasing_a_sender_removes_every_signup_key(
    state: SignupState, ingestion_redis: ArqRedis, sender_id: str
) -> None:
    await state.take_reminder_slot(PLATFORM, sender_id, INTERVAL)
    await state.take_claim_attempt(PLATFORM, sender_id, "mid-1", NOW)
    await state.remember_reply_job(PLATFORM, sender_id, "synthetic-job")
    assert len(await signup_keys(ingestion_redis, sender_id)) == 3

    await state.erase_sender(PLATFORM, sender_id)

    assert await signup_keys(ingestion_redis, sender_id) == []


async def test_the_queued_replies_of_a_sender_are_remembered_until_arq_would_drop_them(
    state: SignupState, ingestion_redis: ArqRedis, sender_id: str
) -> None:
    await state.remember_reply_job(PLATFORM, sender_id, "synthetic-job-2")
    await state.remember_reply_job(PLATFORM, sender_id, "synthetic-job-1")

    assert await state.reply_jobs(PLATFORM, sender_id) == ["synthetic-job-1", "synthetic-job-2"]
    (key,) = await signup_keys(ingestion_redis, sender_id)
    assert 0 < await ingestion_redis.ttl(key) <= REPLY_JOBS_WINDOW.total_seconds()


@pytest.fixture
def provider_user_id() -> str:
    return f"synthetic-provider-user-{uuid.uuid4()}"


async def take_code_slot(state: SignupState, provider_user_id: str, now: datetime) -> bool:
    return await state.take_code_slot(provider_user_id, uuid.uuid4().hex, now, limit=2)


async def test_an_email_gets_codes_up_to_the_hourly_limit(
    state: SignupState, provider_user_id: str
) -> None:
    taken = [await take_code_slot(state, provider_user_id, NOW) for _ in range(3)]

    assert taken == [True, True, False]


async def test_codes_older_than_an_hour_no_longer_count(
    state: SignupState, provider_user_id: str
) -> None:
    await take_code_slot(state, provider_user_id, NOW)
    await take_code_slot(state, provider_user_id, NOW)

    assert await take_code_slot(state, provider_user_id, NOW + timedelta(hours=1, seconds=1))


async def test_emails_are_counted_separately(state: SignupState, provider_user_id: str) -> None:
    await take_code_slot(state, provider_user_id, NOW)
    await take_code_slot(state, provider_user_id, NOW)

    assert await take_code_slot(state, f"{provider_user_id}-other", NOW)


async def test_the_code_count_expires_by_itself_and_erasing_removes_it(
    state: SignupState, ingestion_redis: ArqRedis, provider_user_id: str
) -> None:
    await take_code_slot(state, provider_user_id, NOW)
    (key,) = await signup_keys(ingestion_redis, provider_user_id)
    assert 0 < await ingestion_redis.ttl(key) <= 3600

    await state.erase_web_account(provider_user_id)

    assert await signup_keys(ingestion_redis, provider_user_id) == []


async def test_attempts_sent_at_once_are_each_counted_once(
    state: SignupState, sender_id: str
) -> None:
    limit = 5

    counts = await asyncio.gather(
        *(state.take_claim_attempt(PLATFORM, sender_id, f"mid-{n}", NOW) for n in range(limit + 3))
    )

    # Every attempt sees a different count, so exactly `limit` of them are within it.
    assert sorted(counts) == list(range(1, limit + 4))
    assert sum(count <= limit for count in counts) == limit
