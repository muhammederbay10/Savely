"""Delete my data: remove one user's rows and lower the vocabulary's item counts.

The foreign keys delete a user's rows when the `user` row goes. The vocabulary
has no reference to a user, so its `item_count` has to be lowered here, before
the user's items are gone.

The user row is locked first. A second request for the same user then waits for
the first one to finish and finds no user, so the counts are lowered only once.
Ingestion locks the same row while it handles a message, so no message of the
user is half-stored while the user is deleted.

Pairing requests (decision record 0023) have no `user_id`, so the foreign keys
don't reach them: the ones claimed by the user's platform accounts are deleted
here, before the accounts go. A claimed request may have been opened by
someone else's email that never linked; its provider account is recorded as
`never_linked` first, so the signup cleanup still finds it once the request
is gone.

What the user left outside Postgres (ingestion's job payloads and receipts in
Redis, a pending deletion request, short-term memory, the signup gate's
counters, stored media files) is erased through `UserDataOutsidePostgres`,
while the lock is held.

The user's account at the auth provider (their web identity) can't be deleted
in the same transaction, so its id is written to `provider_account_deletion`
with the rows' deletion. Once that is committed, `UserDataEraser` asks
`ProviderAccountDeleter` to delete it at the provider right away; if that
fails, the signup cleanup retries it (decision record 0023, point 10).

`UserDataEraser` is the one place that erases a user everywhere: every store
outside Postgres, in order, then the rows. The chat worker builds it with
every such store (`app.agent.worker.build_toolbox`); a new store of user data
joins that list.
"""

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import delete, func, literal, select, text, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.dml import Delete, Insert

from app.db.models import (
    CATEGORY_VOCABULARY_FIELD,
    SUBTYPE_VOCABULARY_FIELD,
    TAG_VOCABULARY_FIELD,
    PairingRequest,
    PlatformAccount,
    ProviderAccountDeletion,
    ProviderDeletionReason,
    SavedItem,
    User,
    WebIdentity,
)

logger = logging.getLogger(__name__)

# One row per (item, field, value) the user's items use: the category, the
# subtype, each tag, and each open value in `fields` (a string, or the strings
# in a list). Wording that never entered the vocabulary matches no row there,
# so it changes nothing. A count never goes below zero.
_LOWER_ITEM_COUNTS = text(
    """
    WITH item_values AS (
        SELECT id AS item_id, CAST(:category_field AS text) AS field, category AS value
        FROM saved_item
        WHERE user_id = :user_id AND category IS NOT NULL
        UNION
        SELECT id, CAST(:subtype_field AS text), subtype
        FROM saved_item
        WHERE user_id = :user_id AND subtype IS NOT NULL
        UNION
        SELECT id, CAST(:tag_field AS text), unnest(tags)
        FROM saved_item
        WHERE user_id = :user_id
        UNION
        SELECT saved_item.id, open_field.key, open_value.value
        FROM saved_item
        CROSS JOIN LATERAL jsonb_each(saved_item.fields) AS open_field
        CROSS JOIN LATERAL (
            SELECT open_field.value #>> '{}' AS value
            WHERE jsonb_typeof(open_field.value) = 'string'
            UNION ALL
            SELECT jsonb_array_elements_text(open_field.value)
            WHERE jsonb_typeof(open_field.value) = 'array'
        ) AS open_value
        WHERE saved_item.user_id = :user_id
    ),
    uses AS (
        SELECT field, value, count(*) AS item_count
        FROM item_values
        GROUP BY field, value
    )
    UPDATE vocabulary
    SET item_count = greatest(vocabulary.item_count - uses.item_count, 0)
    FROM uses
    WHERE vocabulary.field = uses.field AND vocabulary.value = uses.value
    """
)


@dataclass(frozen=True)
class ProviderAccount:
    """An account at an auth provider, such as a Stytch user.

    Attributes:
        provider: The provider's name, e.g. `stytch`.
        provider_user_id: The provider's id of the account; never logged.
    """

    provider: str
    provider_user_id: str = field(repr=False)


class ProviderAccountDeleter(Protocol):
    """Deletes accounts at the auth provider whose deletion is recorded and committed."""

    @property
    def provider_name(self) -> str:
        """The name of the provider whose accounts this deletes."""
        ...

    async def delete_accounts_now(self, accounts: Sequence[ProviderAccount]) -> bool:
        """Try to delete the accounts now; what fails stays recorded for a later retry.

        Args:
            accounts: Accounts with a committed `provider_account_deletion` row.

        Returns:
            Whether the provider confirmed every deletion.
        """
        ...


@dataclass(frozen=True)
class Erasure:
    """What "delete my data" did.

    Attributes:
        saved_items: How many saved items were deleted.
        provider_deletion_pending: The user's account at the auth provider is
            not deleted there yet; the signup cleanup retries it. Their data
            in Savely is gone either way.
    """

    saved_items: int
    provider_deletion_pending: bool = False


class UserDataOutsidePostgres(Protocol):
    """Erases what a user left in stores other than Postgres."""

    async def erase_user(self, user_id: uuid.UUID, saved_item_ids: Sequence[uuid.UUID]) -> None:
        """Erase everything one user left outside Postgres.

        Args:
            user_id: The user.
            saved_item_ids: The ids of the user's saved items.
        """
        ...


async def delete_user_data(
    session: AsyncSession, user_id: uuid.UUID, outside_postgres: UserDataOutsidePostgres
) -> int | None:
    """Delete a user and every database row that belongs to them.

    The user's saved items go with their raw wording, entity links and
    enrichment runs, as do platform accounts, entity statuses, conversation
    messages, the web identity, and the pairing requests their platform
    accounts claimed or their verified email opened. The web identity's
    account is recorded in `provider_account_deletion`, due at once, so it is
    deleted at the provider after the commit or by the signup cleanup. Each
    vocabulary value loses one from its `item_count` for every deleted item
    that used it. The shared tables keep their rows: entities,
    streaming availability, vocabulary values and aliases.

    What the user left outside Postgres is erased first, through
    `outside_postgres`. If that fails, nothing is deleted from Postgres either,
    and the request can be repeated.

    The caller commits the session. The user row stays locked until then, so a
    second request for the same user waits and then changes nothing. Nothing
    happens for an unknown user id either. Stored media files are not touched.

    Args:
        session: The database session to run the statements on.
        user_id: The id of the user to delete.
        outside_postgres: Erases the user's data in the other stores, such as
            the job payloads and receipts ingestion keeps in Redis.

    Returns:
        How many saved items the user had; `None` if there is no such user.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database rejects a statement.
    """
    # Without this lock, a second request that starts before the first one
    # commits still sees the user's items and lowers the counts a second time.
    if not await _lock_user_row(session, user_id):
        return None
    saved_item_ids = list(
        (await session.execute(select(SavedItem.id).where(SavedItem.user_id == user_id))).scalars()
    )
    await outside_postgres.erase_user(user_id, saved_item_ids)
    await session.execute(
        _LOWER_ITEM_COUNTS,
        {
            "user_id": user_id,
            "category_field": CATEGORY_VOCABULARY_FIELD,
            "subtype_field": SUBTYPE_VOCABULARY_FIELD,
            "tag_field": TAG_VOCABULARY_FIELD,
        },
    )
    await session.execute(_delete_claimed_pairing_requests(user_id))
    await session.execute(_delete_opened_pairing_requests(user_id))
    await session.execute(_record_provider_accounts_to_delete(user_id))
    await session.execute(delete(User).where(User.id == user_id))
    return len(saved_item_ids)


def _record_provider_accounts_to_delete(user_id: uuid.UUID) -> Insert:
    identities = select(
        WebIdentity.provider,
        WebIdentity.provider_user_id,
        literal(ProviderDeletionReason.ERASED.value),
        func.now(),
    ).where(WebIdentity.user_id == user_id)
    statement = insert(ProviderAccountDeletion).from_select(
        ["provider", "provider_user_id", "reason", "delete_after"], identities
    )
    # A row for a never-linked account may be there already; the user's own
    # request to be deleted makes it due now.
    return statement.on_conflict_do_update(
        index_elements=[ProviderAccountDeletion.provider, ProviderAccountDeletion.provider_user_id],
        set_={"reason": statement.excluded.reason, "delete_after": statement.excluded.delete_after},
    )


async def _provider_accounts_of(session: AsyncSession, user_id: uuid.UUID) -> list[ProviderAccount]:
    statement = select(WebIdentity.provider, WebIdentity.provider_user_id).where(
        WebIdentity.user_id == user_id
    )
    return [ProviderAccount(*row) for row in (await session.execute(statement)).all()]


def _record_claimed_requests_accounts(user_id: uuid.UUID, provider: str) -> Insert:
    """Record the unlinked provider accounts behind requests the user claimed.

    They are due at once; the signup cleanup still keeps one that is linked by
    then and waits while it has other requests. An existing row keeps its own
    deadline and reason.
    """
    claimant = tuple_(PairingRequest.claimed_platform, PairingRequest.claimed_platform_user_id)
    user_accounts = select(PlatformAccount.platform, PlatformAccount.platform_user_id).where(
        PlatformAccount.user_id == user_id
    )
    linked = select(WebIdentity.provider_user_id).where(WebIdentity.provider == provider)
    unlinked = (
        select(
            literal(provider),
            PairingRequest.provider_user_id,
            literal(ProviderDeletionReason.NEVER_LINKED.value),
            func.now(),
        )
        .where(claimant.in_(user_accounts), PairingRequest.provider_user_id.not_in(linked))
        .distinct()
    )
    statement = insert(ProviderAccountDeletion).from_select(
        ["provider", "provider_user_id", "reason", "delete_after"], unlinked
    )
    return statement.on_conflict_do_nothing(
        index_elements=[ProviderAccountDeletion.provider, ProviderAccountDeletion.provider_user_id]
    )


def _delete_claimed_pairing_requests(user_id: uuid.UUID) -> Delete:
    user_accounts = select(PlatformAccount.platform, PlatformAccount.platform_user_id).where(
        PlatformAccount.user_id == user_id
    )
    claimant = tuple_(PairingRequest.claimed_platform, PairingRequest.claimed_platform_user_id)
    return delete(PairingRequest).where(claimant.in_(user_accounts))


def _delete_opened_pairing_requests(user_id: uuid.UUID) -> Delete:
    user_identities = select(WebIdentity.provider_user_id).where(WebIdentity.user_id == user_id)
    return delete(PairingRequest).where(PairingRequest.provider_user_id.in_(user_identities))


class ErasureDeadlinePassedError(Exception):
    """The deadline passed while the erasure waited for the user's row lock; nothing was erased."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


async def _lock_user_row(session: AsyncSession, user_id: uuid.UUID) -> bool:
    """Lock the user's row for deletion; return whether the user exists.

    Ingestion and indexing hold the same row while they work, so this can wait.
    """
    locked_user = await session.execute(select(User.id).where(User.id == user_id).with_for_update())
    return locked_user.scalar_one_or_none() is not None


class UserDataEraser:
    """Erases one user everywhere: every store outside Postgres, then their rows.

    The stores outside Postgres are erased first, in the given order, while
    the user's row is locked. If one fails, the transaction is rolled back, so
    Postgres is unchanged and the whole erasure can be repeated: every step
    removes what is still there and nothing else.
    """

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        outside_postgres: Sequence[UserDataOutsidePostgres],
        provider_accounts: ProviderAccountDeleter | None = None,
    ) -> None:
        """Create the eraser.

        Args:
            sessions: Opens a database session.
            outside_postgres: Every store outside Postgres that keeps user
                data, e.g. ingestion's Redis state and jobs, and the media store.
            provider_accounts: Deletes the user's auth provider account once
                the erasure is committed. Without it, the deletion stays
                recorded for the signup cleanup.
        """
        self._sessions = sessions
        self._outside_postgres = tuple(outside_postgres)
        self._provider_accounts = provider_accounts

    async def erase(
        self,
        user_id: uuid.UUID,
        *,
        deadline: datetime | None = None,
        now: Callable[[], datetime] = _utc_now,
    ) -> Erasure | None:
        """Erase one user and everything they left anywhere.

        Args:
            user_id: The user.
            deadline: When set, the erasure runs only if it is still before this
                moment once the user's row is locked, checked before any store
                is erased. Taking the lock can wait for ingestion or indexing.
            now: The clock for the deadline.

        Returns:
            How many saved items were deleted, and whether the user's auth
            provider account still waits to be deleted there; `None` if there
            is no such user.

        Raises:
            ErasureDeadlinePassedError: If the deadline passed while waiting for
                the lock; nothing was erased anywhere.
            redis.exceptions.RedisError: If Redis failed; nothing in Postgres changed.
            OSError: If the media store failed; nothing in Postgres changed.
            sqlalchemy.exc.SQLAlchemyError: If the database failed.
        """
        async with self._sessions() as session, session.begin():
            # `delete_user_data` takes the same lock again in this transaction,
            # so nothing can change between these checks and the erasure.
            if not await _lock_user_row(session, user_id):
                return None
            if deadline is not None and now() >= deadline:
                raise ErasureDeadlinePassedError("the deletion deadline passed")
            provider_accounts = await _provider_accounts_of(session, user_id)
            if self._provider_accounts is not None:
                await session.execute(
                    _record_claimed_requests_accounts(
                        user_id, self._provider_accounts.provider_name
                    )
                )
            deleted_items = await delete_user_data(session, user_id, self)
        if deleted_items is None:
            return None
        # Counts only: the user is gone, and nothing about them is logged.
        logger.info("user_data_deleted", extra={"saved_items": deleted_items})
        all_deleted = await self._delete_provider_accounts(provider_accounts)
        return Erasure(saved_items=deleted_items, provider_deletion_pending=not all_deleted)

    async def _delete_provider_accounts(self, accounts: Sequence[ProviderAccount]) -> bool:
        if not accounts:
            return True
        if self._provider_accounts is None:
            return False
        try:
            return await self._provider_accounts.delete_accounts_now(accounts)
        except SQLAlchemyError as error:
            # The user's data is gone and the deletions are recorded, so the
            # signup cleanup finishes them; the user is told it is still running.
            logger.warning(
                "provider_account_deletion_deferred", extra={"error": type(error).__name__}
            )
            return False

    async def erase_user(self, user_id: uuid.UUID, saved_item_ids: Sequence[uuid.UUID]) -> None:
        """Erase the user from every store outside Postgres, in order.

        Args:
            user_id: The user.
            saved_item_ids: The user's saved items.
        """
        for store in self._outside_postgres:
            await store.erase_user(user_id, saved_item_ids)
