"""The signup cleanup: old pairing requests, and auth provider accounts to delete.

These tests need Postgres with PostGIS and pgvector. See `tests/database.py`.
"""

import logging
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.base import AuthProviderError, RateLimitedError
from app.auth.fakes import FakeAuthProvider
from app.db.deletion import ProviderAccount
from app.db.models import (
    PairingRequest,
    PairingStatus,
    ProviderAccountDeletion,
    ProviderDeletionReason,
    WebIdentity,
)
from app.signup.cleanup import ErasureState, ProviderAccountDeletions, SignupCleanup
from tests.signup.support import (
    NOW,
    add_linked_account,
    add_pairing_request,
    add_web_identity,
    new_code,
    new_provider_user_id,
    new_sender,
)

REQUEST_RETENTION = timedelta(minutes=30)
UNLINKED_TTL = timedelta(days=7)
BATCH_SIZE = 10
LONG_AGO = NOW - timedelta(hours=2)


def build_deletions(
    session_factory: async_sessionmaker[AsyncSession],
    provider: FakeAuthProvider,
    now: datetime = NOW,
) -> ProviderAccountDeletions:
    return ProviderAccountDeletions(
        session_factory, provider, request_retention=REQUEST_RETENTION, clock=lambda: now
    )


def build_cleanup(
    session_factory: async_sessionmaker[AsyncSession],
    provider: FakeAuthProvider,
    now: datetime = NOW,
    batch_size: int = BATCH_SIZE,
) -> SignupCleanup:
    return SignupCleanup(
        session_factory,
        build_deletions(session_factory, provider, now),
        batch_size=batch_size,
        request_retention=REQUEST_RETENTION,
        unlinked_account_ttl=UNLINKED_TTL,
        clock=lambda: now,
    )


async def add_old_request(
    session: AsyncSession, provider_user_id: str, status: PairingStatus = PairingStatus.EXPIRED
) -> PairingRequest:
    request = await add_pairing_request(
        session,
        new_code(),
        status=status,
        provider_user_id=provider_user_id,
        expires_at=NOW - REQUEST_RETENTION - timedelta(seconds=1),
    )
    request.created_at = LONG_AGO
    await session.flush()
    return request


async def record_deletion(
    session: AsyncSession,
    provider: FakeAuthProvider,
    provider_user_id: str,
    reason: ProviderDeletionReason = ProviderDeletionReason.NEVER_LINKED,
    delete_after: datetime = NOW,
) -> None:
    session.add(
        ProviderAccountDeletion(
            provider=provider.name,
            provider_user_id=provider_user_id,
            reason=reason,
            delete_after=delete_after,
        )
    )
    await session.flush()


async def recorded(
    session_factory: async_sessionmaker[AsyncSession], provider_user_id: str
) -> ProviderAccountDeletion | None:
    async with session_factory() as session:
        statement = select(ProviderAccountDeletion).where(
            ProviderAccountDeletion.provider_user_id == provider_user_id
        )
        return (await session.execute(statement)).scalar_one_or_none()


async def request_ids(session_factory: async_sessionmaker[AsyncSession]) -> set[object]:
    async with session_factory() as session:
        return set((await session.execute(select(PairingRequest.id))).scalars())


# --- Old pairing requests ----------------------------------------------------------


@pytest.mark.parametrize("status", list(PairingStatus))
async def test_a_request_is_removed_once_it_expired_longer_ago_than_a_web_session(
    session_factory: async_sessionmaker[AsyncSession], status: PairingStatus
) -> None:
    async with session_factory.begin() as session:
        old = await add_old_request(session, new_provider_user_id(), status)
        recent = await add_pairing_request(
            session, new_code(), status=status, expires_at=NOW - REQUEST_RETENTION
        )

    report = await build_cleanup(session_factory, FakeAuthProvider()).sweep()

    assert report.requests_removed == 1
    remaining = await request_ids(session_factory)
    assert old.id not in remaining
    assert recent.id in remaining


async def test_an_account_whose_requests_are_removed_unlinked_is_due_a_week_after_the_last_one(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        first = await add_old_request(session, provider_user_id)
        later = await add_old_request(session, provider_user_id)
        later.created_at = LONG_AGO + timedelta(hours=1)

    await build_cleanup(session_factory, provider).sweep()

    row = await recorded(session_factory, provider_user_id)
    assert row is not None
    assert row.reason == ProviderDeletionReason.NEVER_LINKED
    assert row.delete_after == later.created_at + UNLINKED_TTL
    assert first.created_at < later.created_at
    assert provider.deleted_users == []


async def test_an_unlinked_account_already_overdue_is_deleted_in_the_same_run(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        request = await add_old_request(session, provider_user_id)
        request.created_at = NOW - UNLINKED_TTL

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.accounts_deleted == 1
    assert provider.deleted_users == [provider_user_id]
    assert await recorded(session_factory, provider_user_id) is None


async def test_a_linked_accounts_old_requests_go_but_the_account_stays(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id, provider=provider.name)
        await add_old_request(session, provider_user_id, PairingStatus.LINKED)

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.requests_removed == 1
    assert await recorded(session_factory, provider_user_id) is None


async def test_one_run_removes_at_most_a_batch_of_requests(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory.begin() as session:
        for _ in range(3):
            await add_old_request(session, new_provider_user_id())

    first = await build_cleanup(session_factory, FakeAuthProvider(), batch_size=2).sweep()
    second = await build_cleanup(session_factory, FakeAuthProvider(), batch_size=2).sweep()

    assert (first.requests_removed, second.requests_removed) == (2, 1)


# --- Deleting accounts at the provider --------------------------------------------


async def test_a_due_account_is_deleted_at_the_provider_and_forgotten(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    due, not_yet = new_provider_user_id(), new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(session, provider, due, delete_after=NOW)
        await record_deletion(session, provider, not_yet, delete_after=NOW + timedelta(seconds=1))

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.accounts_deleted == 1
    assert provider.deleted_users == [due]
    assert await recorded(session_factory, due) is None
    assert await recorded(session_factory, not_yet) is not None


async def test_an_unlinked_account_linked_in_the_meantime_is_kept(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id, provider=provider.name)
        await record_deletion(session, provider, provider_user_id)

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.accounts_kept == 1
    assert provider.deleted_users == []
    assert await recorded(session_factory, provider_user_id) is None


async def test_an_account_with_a_signup_in_progress_is_postponed(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        request = await add_pairing_request(
            session, new_code(), provider_user_id=provider_user_id, expires_at=NOW
        )
        await record_deletion(session, provider, provider_user_id)

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.accounts_postponed == 1
    assert provider.deleted_users == []
    row = await recorded(session_factory, provider_user_id)
    assert row is not None
    assert row.delete_after == request.expires_at + REQUEST_RETENTION


async def test_a_provider_failure_keeps_the_row_and_stops_the_run(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": RateLimitedError("too_many_requests")})
    first, second = new_provider_user_id(), new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(session, provider, first, delete_after=NOW - timedelta(minutes=1))
        await record_deletion(session, provider, second, delete_after=NOW)

    report = await build_cleanup(session_factory, provider).sweep()
    retried = await build_cleanup(session_factory, provider).sweep()

    assert (report.accounts_failed, report.accounts_deleted) == (1, 0)
    assert provider.deleted_users == [first, second]
    assert retried.accounts_deleted == 2
    assert await recorded(session_factory, first) is None


async def test_a_failed_attempt_is_counted(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(session, provider, provider_user_id)

    await build_cleanup(session_factory, provider).sweep()

    row = await recorded(session_factory, provider_user_id)
    assert row is not None and row.failed_attempts == 1


async def test_an_erased_account_stays_due_when_its_old_requests_are_cleaned_up(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(
            session, provider, provider_user_id, reason=ProviderDeletionReason.ERASED
        )
        await add_old_request(session, provider_user_id)

    await build_cleanup(session_factory, provider).sweep()

    row = await recorded(session_factory, provider_user_id)
    assert row is not None
    assert (row.reason, row.delete_after) == (ProviderDeletionReason.ERASED, NOW)


async def test_accounts_can_be_deleted_right_away(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(
            session,
            provider,
            provider_user_id,
            reason=ProviderDeletionReason.ERASED,
            delete_after=NOW + timedelta(days=1),
        )

    deleted = await build_deletions(session_factory, provider).delete_accounts_now(
        [ProviderAccount(provider.name, provider_user_id)]
    )

    assert deleted
    assert provider.deleted_users == [provider_user_id]
    assert await recorded(session_factory, provider_user_id) is None


async def test_deleting_right_away_reports_a_provider_failure(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(
            session, provider, provider_user_id, reason=ProviderDeletionReason.ERASED
        )

    deleted = await build_deletions(session_factory, provider).delete_accounts_now(
        [ProviderAccount(provider.name, provider_user_id)]
    )

    assert not deleted
    assert await recorded(session_factory, provider_user_id) is not None


async def test_an_erased_account_is_deleted_even_if_its_email_signed_up_again(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id, provider=provider.name)
        await record_deletion(
            session, provider, provider_user_id, reason=ProviderDeletionReason.ERASED
        )

    report = await build_cleanup(session_factory, provider).sweep()

    assert report.accounts_deleted == 1
    assert provider.deleted_users == [provider_user_id]
    async with session_factory() as session:
        identities = select(WebIdentity).where(WebIdentity.provider_user_id == provider_user_id)
        assert (await session.execute(identities)).first() is None


@pytest.mark.parametrize("reason", [None, ProviderDeletionReason.NEVER_LINKED])
async def test_finishing_an_erasure_leaves_an_account_that_was_not_erased(
    session_factory: async_sessionmaker[AsyncSession], reason: ProviderDeletionReason | None
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    if reason is not None:
        async with session_factory.begin() as session:
            await record_deletion(session, provider, provider_user_id, reason=reason)

    state = await build_deletions(session_factory, provider).finish_erasure(provider_user_id)

    assert state is ErasureState.NONE
    assert provider.deleted_users == []


async def test_finishing_an_erasure_deletes_the_account_now(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(
            session, provider, provider_user_id, reason=ProviderDeletionReason.ERASED
        )

    state = await build_deletions(session_factory, provider).finish_erasure(provider_user_id)

    assert state is ErasureState.DELETED_NOW
    assert provider.deleted_users == [provider_user_id]
    assert await recorded(session_factory, provider_user_id) is None


async def test_an_erasure_the_provider_cannot_finish_stays_pending(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        await record_deletion(
            session, provider, provider_user_id, reason=ProviderDeletionReason.ERASED
        )

    state = await build_deletions(session_factory, provider).finish_erasure(provider_user_id)

    assert state is ErasureState.PENDING
    assert await recorded(session_factory, provider_user_id) is not None


async def test_no_account_id_is_logged(
    session_factory: async_sessionmaker[AsyncSession], caplog: pytest.LogCaptureFixture
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    ids = [new_provider_user_id() for _ in range(2)]
    async with session_factory.begin() as session:
        await record_deletion(session, provider, ids[0])
        await add_old_request(session, ids[1])

    with caplog.at_level(logging.DEBUG):
        await build_cleanup(session_factory, provider).sweep()

    logged = "\n".join(f"{record.getMessage()} {record.__dict__}" for record in caplog.records)
    assert not [provider_user_id for provider_user_id in ids if provider_user_id in logged]
