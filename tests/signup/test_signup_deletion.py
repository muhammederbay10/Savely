""" "Delete my data" reaches what signup keeps: pairing requests, the web identity, counters."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from arq.connections import ArqRedis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.base import AuthProviderError
from app.auth.fakes import FakeAuthProvider
from app.db.deletion import UserDataEraser, delete_user_data
from app.db.models import (
    PairingRequest,
    PairingStatus,
    PlatformAccount,
    ProviderAccountDeletion,
    ProviderDeletionReason,
    User,
    WebIdentity,
)
from app.ingestion.jobs import (
    SEND_SIGNUP_REPLY_JOB,
    ArqJobQueue,
    queue_of,
    signup_reply_job_id,
)
from app.signup.cleanup import ProviderAccountDeletions, SignupCleanup
from app.signup.erasure import SignupDataEraser
from app.signup.state import SignupState
from tests.signup.support import (
    NOW,
    PLATFORM,
    PROVIDER,
    add_linked_account,
    add_pairing_request,
    add_web_identity,
    new_code,
    new_provider_user_id,
)


class NothingOutsidePostgres:
    async def erase_user(self, user_id: uuid.UUID, saved_item_ids: Sequence[uuid.UUID]) -> None:
        return None


def new_sender() -> str:
    return str(uuid.uuid4().int)[:16]


async def remaining_request_ids(session: AsyncSession) -> set[uuid.UUID]:
    return set((await session.execute(select(PairingRequest.id))).scalars())


async def test_delete_my_data_removes_the_requests_the_users_account_claimed(
    db_session: AsyncSession,
) -> None:
    sender_id = new_sender()
    user_id = await add_linked_account(db_session, sender_id)
    claimed = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=sender_id
    )
    someone_elses = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.CLAIMED, claimed_by=new_sender()
    )
    unclaimed = await add_pairing_request(db_session, new_code())

    await delete_user_data(db_session, user_id, NothingOutsidePostgres())

    remaining = await remaining_request_ids(db_session)
    assert claimed.id not in remaining
    assert {someone_elses.id, unclaimed.id} <= remaining


async def test_the_signup_eraser_clears_the_counters_of_each_of_the_users_accounts(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> None:
    state = SignupState(ingestion_redis)
    sender_id = new_sender()
    stranger_id = new_sender()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, sender_id)
    for sender in (sender_id, stranger_id):
        await state.take_claim_attempt(PLATFORM, sender, "synthetic-mid", NOW)

    await UserDataEraser(
        session_factory, [SignupDataEraser(session_factory, state, ArqJobQueue(ingestion_redis))]
    ).erase(user_id)

    assert await state.take_claim_attempt(PLATFORM, sender_id, "synthetic-mid-2", NOW) == 1
    assert await state.take_claim_attempt(PLATFORM, stranger_id, "synthetic-mid-2", NOW) == 2


async def test_delete_my_data_removes_the_web_identity_and_the_requests_its_email_opened(
    db_session: AsyncSession,
) -> None:
    provider_user_id = new_provider_user_id()
    user_id = await add_linked_account(db_session, new_sender())
    await add_web_identity(db_session, user_id, provider_user_id)
    opened = await add_pairing_request(db_session, new_code(), provider_user_id=provider_user_id)
    someone_elses = await add_pairing_request(db_session, new_code())

    await delete_user_data(db_session, user_id, NothingOutsidePostgres())

    remaining = await remaining_request_ids(db_session)
    assert opened.id not in remaining
    assert someone_elses.id in remaining
    identities = select(WebIdentity).where(WebIdentity.provider_user_id == provider_user_id)
    assert (await db_session.execute(identities)).first() is None


async def test_the_signup_eraser_clears_the_code_count_of_the_users_email(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> None:
    state = SignupState(ingestion_redis)
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id)
    await state.take_code_slot(provider_user_id, "synthetic-code-id", NOW, limit=1)

    await UserDataEraser(
        session_factory, [SignupDataEraser(session_factory, state, ArqJobQueue(ingestion_redis))]
    ).erase(user_id)

    assert await state.take_code_slot(provider_user_id, "synthetic-code-id-2", NOW, limit=1)


async def test_the_signup_eraser_takes_the_users_queued_signup_replies_off_the_queue(
    session_factory: async_sessionmaker[AsyncSession], ingestion_redis: ArqRedis
) -> None:
    state = SignupState(ingestion_redis)
    job_queue = ArqJobQueue(ingestion_redis)
    sender_id = new_sender()
    stranger_id = new_sender()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, sender_id)
    for sender in (sender_id, stranger_id):
        job_id = signup_reply_job_id(PLATFORM, f"synthetic-mid-{sender}")
        await state.remember_reply_job(PLATFORM, sender, job_id)
        await job_queue.enqueue(SEND_SIGNUP_REPLY_JOB, job_id, {"sender_id": sender})

    await UserDataEraser(
        session_factory, [SignupDataEraser(session_factory, state, job_queue)]
    ).erase(user_id)

    queued = set(await ingestion_redis.zrange(queue_of(SEND_SIGNUP_REPLY_JOB), 0, -1))
    users_job = signup_reply_job_id(PLATFORM, f"synthetic-mid-{sender_id}")
    strangers_job = signup_reply_job_id(PLATFORM, f"synthetic-mid-{stranger_id}")
    await job_queue.discard([strangers_job])
    assert users_job.encode() not in queued
    assert strangers_job.encode() in queued
    assert await state.reply_jobs(PLATFORM, sender_id) == []


# --- The user's account at the auth provider ---------------------------------------


def signup_cleanup(
    session_factory: async_sessionmaker[AsyncSession], provider: FakeAuthProvider
) -> ProviderAccountDeletions:
    return ProviderAccountDeletions(
        session_factory, provider, request_retention=timedelta(minutes=30)
    )


async def linked_user_with_email(
    session_factory: async_sessionmaker[AsyncSession], provider: FakeAuthProvider
) -> tuple[uuid.UUID, str]:
    provider_user_id = new_provider_user_id()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(session, user_id, provider_user_id, provider=provider.name)
    return user_id, provider_user_id


async def deletions_recorded(
    session_factory: async_sessionmaker[AsyncSession], provider_user_id: str
) -> list[ProviderAccountDeletion]:
    async with session_factory() as session:
        statement = select(ProviderAccountDeletion).where(
            ProviderAccountDeletion.provider_user_id == provider_user_id
        )
        return list((await session.execute(statement)).scalars())


async def test_delete_my_data_deletes_the_users_provider_account_after_the_commit(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    user_id, provider_user_id = await linked_user_with_email(session_factory, provider)
    eraser = UserDataEraser(
        session_factory, [NothingOutsidePostgres()], signup_cleanup(session_factory, provider)
    )

    erasure = await eraser.erase(user_id)

    assert erasure is not None
    assert (erasure.saved_items, erasure.provider_deletion_pending) == (0, False)
    assert provider.deleted_users == [provider_user_id]
    assert await deletions_recorded(session_factory, provider_user_id) == []


async def test_a_provider_failure_still_deletes_the_data_and_keeps_only_the_account_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider(fail_next={"delete_user": AuthProviderError("synthetic outage")})
    user_id, provider_user_id = await linked_user_with_email(session_factory, provider)
    eraser = UserDataEraser(
        session_factory, [NothingOutsidePostgres()], signup_cleanup(session_factory, provider)
    )

    erasure = await eraser.erase(user_id)

    assert erasure is not None and erasure.provider_deletion_pending
    async with session_factory() as session:
        assert await session.get(User, user_id) is None
    (row,) = await deletions_recorded(session_factory, provider_user_id)
    assert (row.provider, row.reason, row.failed_attempts) == (
        provider.name,
        ProviderDeletionReason.ERASED,
        1,
    )


async def test_delete_my_data_makes_a_pending_unlinked_deletion_due_now(
    db_session: AsyncSession,
) -> None:
    provider_user_id = new_provider_user_id()
    user_id = await add_linked_account(db_session, new_sender())
    await add_web_identity(db_session, user_id, provider_user_id)
    db_session.add(
        ProviderAccountDeletion(
            provider=PROVIDER,
            provider_user_id=provider_user_id,
            reason=ProviderDeletionReason.NEVER_LINKED,
            delete_after=NOW + timedelta(days=7),
        )
    )
    await db_session.flush()

    await delete_user_data(db_session, user_id, NothingOutsidePostgres())

    statement = select(ProviderAccountDeletion).where(
        ProviderAccountDeletion.provider_user_id == provider_user_id
    )
    row = (await db_session.execute(statement)).scalar_one()
    await db_session.refresh(row)
    assert row.reason == ProviderDeletionReason.ERASED
    assert row.delete_after < NOW + timedelta(days=7)


async def test_a_user_without_an_email_leaves_nothing_to_delete_at_the_provider(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    async with session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
    eraser = UserDataEraser(
        session_factory, [NothingOutsidePostgres()], signup_cleanup(session_factory, provider)
    )

    await eraser.erase(user_id)

    assert provider.deleted_users == []
    async with session_factory() as session:
        assert (await session.execute(select(ProviderAccountDeletion))).first() is None


async def test_an_unlinked_email_whose_request_the_user_claimed_is_still_deleted_later(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    provider = FakeAuthProvider()
    user_id, _ = await linked_user_with_email(session_factory, provider)
    unlinked_email = new_provider_user_id()
    linked_email = new_provider_user_id()
    async with session_factory.begin() as session:
        (sender_id,) = (
            await session.execute(
                select(PlatformAccount.platform_user_id).where(PlatformAccount.user_id == user_id)
            )
        ).scalars()
        other_user = await add_linked_account(session, new_sender())
        await add_web_identity(session, other_user, linked_email, provider=provider.name)
        for opened_by in (unlinked_email, linked_email):
            await add_pairing_request(
                session, new_code(), claimed_by=sender_id, provider_user_id=opened_by
            )
    deletions = signup_cleanup(session_factory, provider)

    await UserDataEraser(session_factory, [NothingOutsidePostgres()], deletions).erase(user_id)

    (row,) = await deletions_recorded(session_factory, unlinked_email)
    assert row.reason == ProviderDeletionReason.NEVER_LINKED
    assert await deletions_recorded(session_factory, linked_email) == []
    cleanup = SignupCleanup(
        session_factory,
        deletions,
        batch_size=100,
        request_retention=timedelta(minutes=30),
        unlinked_account_ttl=timedelta(days=7),
        clock=lambda: datetime.now(UTC) + timedelta(minutes=1),
    )
    await cleanup.sweep()
    assert unlinked_email in provider.deleted_users
    assert linked_email not in provider.deleted_users
