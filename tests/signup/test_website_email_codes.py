"""Emailing sign-in codes: every new provider account is recorded, within hourly limits.

These tests need Postgres and Redis. See `tests/database.py`.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
from arq.connections import ArqRedis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.fakes import FakeAuthProvider
from app.config.auth import AuthSettings
from app.db.models import ProviderAccountDeletion, ProviderDeletionReason
from app.signup.cleanup import ProviderAccountDeletions
from app.signup.state import ALL_EMAIL_CODES_KEY, SignupState
from app.signup.website import SignupWebsite, TooManyEmailCodesError
from tests.conftest import TEST_UNLINKED_WEB_ACCOUNT_TTL_SECONDS, make_auth_settings
from tests.redis_inspection import all_stored_bytes
from tests.signup.support import NOW, add_linked_account, add_web_identity, new_sender
from tests.webhooks import RecordingJobQueue

UNLINKED_TTL = timedelta(seconds=TEST_UNLINKED_WEB_ACCOUNT_TTL_SECONDS)


def new_email() -> str:
    return f"Synthetic.{uuid.uuid4().hex[:8]}@Example.test"


class Website:
    """The website's service with a clock the test moves."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        redis: ArqRedis,
        settings: AuthSettings,
    ) -> None:
        self.now = NOW
        self.provider = FakeAuthProvider()
        self.session_factory = session_factory
        deletions = ProviderAccountDeletions(
            session_factory, self.provider, request_retention=timedelta(minutes=30)
        )
        self.service = SignupWebsite(
            session_factory,
            SignupState(redis),
            RecordingJobQueue(),
            self.provider,
            deletions,
            settings,
            clock=lambda: self.now,
        )

    async def recorded(self, provider_user_id: str) -> ProviderAccountDeletion | None:
        async with self.session_factory() as session:
            statement = select(ProviderAccountDeletion).where(
                ProviderAccountDeletion.provider == self.provider.name,
                ProviderAccountDeletion.provider_user_id == provider_user_id,
            )
            return (await session.execute(statement)).scalar_one_or_none()


@pytest.fixture
async def website_total_count_cleared(ingestion_redis: ArqRedis) -> AsyncIterator[None]:
    # The website-wide count is one key for everyone; this test starts and ends without it.
    await ingestion_redis.delete(ALL_EMAIL_CODES_KEY)
    yield
    await ingestion_redis.delete(ALL_EMAIL_CODES_KEY)


@pytest.fixture
def website(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> Website:
    return Website(session_factory, ingestion_redis, make_auth_settings())


async def test_emailing_a_code_records_the_new_account_for_deletion_if_it_never_links(
    website: Website,
) -> None:
    sent = await website.service.send_email_code(new_email())

    row = await website.recorded(sent.provider_user_id)
    assert row is not None
    assert row.reason == ProviderDeletionReason.NEVER_LINKED
    assert row.delete_after == NOW + UNLINKED_TTL


async def test_a_later_code_moves_the_deletion_later(website: Website) -> None:
    email = new_email()
    sent = await website.service.send_email_code(email)
    website.now = NOW + timedelta(hours=2)

    await website.service.send_email_code(email)

    row = await website.recorded(sent.provider_user_id)
    assert row is not None and row.delete_after == NOW + timedelta(hours=2) + UNLINKED_TTL


async def test_a_linked_account_is_not_recorded(website: Website) -> None:
    email = new_email()
    provider_user_id = (await website.provider.send_email_code(email)).provider_user_id
    async with website.session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id, provider=website.provider.name)

    await website.service.send_email_code(email)

    assert await website.recorded(provider_user_id) is None


async def test_codes_past_the_hourly_limit_for_an_address_are_refused_without_calling_the_provider(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> None:
    settings = make_auth_settings().model_copy(update={"signup_max_email_codes_per_hour": 2})
    website = Website(session_factory, ingestion_redis, settings)
    email = new_email()
    await website.service.send_email_code(email)
    # Another spelling of the same address shares its count.
    await website.service.send_email_code(email.upper())

    with pytest.raises(TooManyEmailCodesError):
        await website.service.send_email_code(email)

    assert len(website.provider.sent_emails) == 2
    await website.service.send_email_code(new_email())
    website.now = NOW + timedelta(hours=1, seconds=1)
    await website.service.send_email_code(email)


@pytest.mark.usefixtures("website_total_count_cleared")
async def test_codes_past_the_websites_hourly_total_are_refused_without_calling_the_provider(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> None:
    settings = make_auth_settings().model_copy(update={"signup_max_email_codes_total_per_hour": 2})
    website = Website(session_factory, ingestion_redis, settings)
    await website.service.send_email_code(new_email())
    await website.service.send_email_code(new_email())

    for _ in range(3):
        with pytest.raises(TooManyEmailCodesError):
            await website.service.send_email_code(new_email())

    assert len(website.provider.sent_emails) == 2
    # Refused attempts don't count, so the website opens an hour after the last real code.
    website.now = NOW + timedelta(hours=1, seconds=1)
    await website.service.send_email_code(new_email())


async def test_the_counts_in_redis_hold_no_email(website: Website, redis_url: str) -> None:
    email = new_email()

    await website.service.send_email_code(email)

    stored = await all_stored_bytes(redis_url)
    assert email.encode() not in stored
    assert email.lower().encode() not in stored
