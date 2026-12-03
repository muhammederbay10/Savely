"""The signup cleanup: old pairing requests and auth provider accounts (decision record 0023).

The chat worker runs `SignupCleanup.sweep` as an arq cron every
`SIGNUP_CLEANUP_INTERVAL_SECONDS`. Each run does two things, each at most
`SIGNUP_CLEANUP_BATCH_SIZE` times; the next run takes the rest.

1. **Old pairing requests are deleted**, whatever their status, once they
   expired more than `WEB_SESSION_MINUTES` ago. By then nothing can change
   them: a code or a tap is refused after `expires_at`, and the browser session
   that opened the request has ended, so no page shows it any more. When a
   deleted request's provider account has no web identity, the account never
   linked: it is recorded for deletion at the provider, due
   `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` after its latest request was opened.
   The website records every account already when it emails a sign-in code
   (`ProviderAccountDeletions.remember_unlinked`), so an account that only
   asked for a code is deleted too; this step only moves a deadline later.
2. **Due provider accounts are deleted at the provider** (Stytch), and then
   their `provider_account_deletion` row (`ProviderAccountDeletions`).
   - An `erased` account ("delete my data") is always deleted: its row stays
     until the provider confirmed the deletion. The website refuses to use such
     an account meanwhile, so it can't be linked again; if a race linked it
     anyway, that web identity goes with the account it points to.
   - A `never_linked` account is kept, and its row dropped, when it is linked
     by then (the person came back with the same email and finished signup),
     and waits while it still has a pairing request, so a signup in progress
     is never broken.
   If the provider fails, the row stays with one more failed attempt, and the
   run stops deleting until the next one, so an outage isn't hammered.

"Delete my data" uses step 2 for one user's accounts right after its commit
(`ProviderAccountDeletions.delete_accounts_now`), so the provider account
usually goes at once, and the bot says when it didn't.

Nothing here logs an account id, an email or a code: only counts.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum, StrEnum

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.sql.dml import Insert

from app.auth.base import AuthProvider, AuthProviderError
from app.db.deletion import ProviderAccount
from app.db.models import (
    PairingRequest,
    ProviderAccountDeletion,
    ProviderDeletionReason,
    WebIdentity,
)
from app.signup.linking import email_is_linked

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass
class CleanupReport:
    """What one run of the cleanup did.

    Attributes:
        requests_removed: Pairing requests deleted.
        accounts_deleted: Provider accounts deleted at the provider.
        accounts_kept: Never-linked accounts not deleted because they are linked by now.
        accounts_postponed: Accounts left for later because a signup is in progress.
        accounts_failed: Accounts the provider failed to delete; retried later.
    """

    requests_removed: int = 0
    accounts_deleted: int = 0
    accounts_kept: int = 0
    accounts_postponed: int = 0
    accounts_failed: int = 0

    def as_log(self) -> dict[str, int]:
        """Return the counts for a log line or a job result."""
        return {
            "requests_removed": self.requests_removed,
            "accounts_deleted": self.accounts_deleted,
            "accounts_kept": self.accounts_kept,
            "accounts_postponed": self.accounts_postponed,
            "accounts_failed": self.accounts_failed,
        }

    def count(self, outcome: "Deletion") -> None:
        """Add one account's outcome to the counts.

        Args:
            outcome: What happened to the account.
        """
        if outcome is Deletion.DELETED:
            self.accounts_deleted += 1
        elif outcome is Deletion.KEPT:
            self.accounts_kept += 1
        elif outcome is Deletion.POSTPONED:
            self.accounts_postponed += 1
        elif outcome is Deletion.FAILED:
            self.accounts_failed += 1


class Deletion(Enum):
    """What happened to one account recorded for deletion."""

    DELETED = "deleted"  # Deleted at the provider; the row is gone.
    KEPT = "kept"  # A never-linked account that is linked now; the row is gone.
    POSTPONED = "postponed"  # A signup with it is in progress; tried again later.
    FAILED = "failed"  # The provider failed; the row stays for a retry.
    BUSY = "busy"  # Another run holds the row, or it is already gone.


class ErasureState(StrEnum):
    """Whether a provider account still waits for its "delete my data" deletion."""

    NONE = "none"  # Nothing waits for it.
    DELETED_NOW = "deleted_now"  # It waited and was deleted at the provider just now.
    PENDING = "pending"  # It still waits: the provider failed, or a run is on it.


class ProviderAccountDeletions:
    """Deletes accounts recorded in `provider_account_deletion` at the provider, one at a time."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        provider: AuthProvider,
        *,
        request_retention: timedelta,
        clock: Clock = _utc_now,
    ) -> None:
        """Create the deleter.

        Args:
            sessions: Opens a database session.
            provider: The auth provider, whose accounts are deleted.
            request_retention: How long a pairing request is kept after it
                expired (`WEB_SESSION_MINUTES`), for a never-linked account
                that has to wait for its requests.
            clock: Returns the current time in UTC; tests pass a fixed one.
        """
        self._sessions = sessions
        self._provider = provider
        self._request_retention = request_retention
        self._clock = clock

    @property
    def provider_name(self) -> str:
        """The name of the provider whose accounts this deletes."""
        return self._provider.name

    async def delete_accounts_now(self, accounts: Sequence[ProviderAccount]) -> bool:
        """Delete recorded accounts at the provider now; what fails is retried later.

        Args:
            accounts: Accounts with a committed `provider_account_deletion` row.

        Returns:
            Whether the provider confirmed every deletion; `False` when one
            still waits for the signup cleanup.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        report = CleanupReport()
        await self.delete_accounts(accounts, report)
        logger.info("provider_accounts_deleted", extra=report.as_log())
        return report.accounts_deleted == len(accounts)

    async def remember_unlinked(self, provider_user_id: str, delete_after: datetime) -> None:
        """Record an account the website just emailed a code for, unless it is linked.

        It is deleted at the provider once due, unless it is linked by then. A
        later code moves the deadline later; a "delete my data" row is never
        changed.

        Args:
            provider_user_id: The provider's id of the account.
            delete_after: When it may be deleted if it never links.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        async with self._sessions.begin() as session:
            if await email_is_linked(session, self._provider.name, provider_user_id):
                return
            await session.execute(
                record_never_linked(self._provider.name, provider_user_id, delete_after)
            )

    async def finish_erasure(self, provider_user_id: str) -> ErasureState:
        """Make sure an account the website is about to use isn't waiting for "delete my data".

        If it waits, its deletion is tried now.

        Args:
            provider_user_id: The provider's id of the account.

        Returns:
            Whether a deletion waited, and whether it is done now.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        if not await self.waits_for_erasure(provider_user_id):
            return ErasureState.NONE
        outcome = await self.delete_account(ProviderAccount(self._provider.name, provider_user_id))
        return ErasureState.DELETED_NOW if outcome is Deletion.DELETED else ErasureState.PENDING

    async def waits_for_erasure(self, provider_user_id: str) -> bool:
        """Check, without changing anything, whether an account waits for "delete my data".

        Args:
            provider_user_id: The provider's id of the account.

        Returns:
            Whether its `erased` row is still there.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        async with self._sessions() as session:
            waiting = await session.execute(
                select(ProviderAccountDeletion.reason).where(
                    ProviderAccountDeletion.provider == self._provider.name,
                    ProviderAccountDeletion.provider_user_id == provider_user_id,
                )
            )
            return waiting.scalar_one_or_none() == ProviderDeletionReason.ERASED

    async def delete_accounts(
        self, accounts: Sequence[ProviderAccount], report: CleanupReport
    ) -> None:
        """Delete accounts in order, and stop at the first provider failure.

        Args:
            accounts: Accounts with a `provider_account_deletion` row.
            report: Counts what happened.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        for account in accounts:
            outcome = await self.delete_account(account)
            report.count(outcome)
            if outcome is Deletion.FAILED:
                return

    async def delete_account(self, account: ProviderAccount) -> Deletion:
        """Delete one recorded account at the provider, then its row.

        Args:
            account: An account with a `provider_account_deletion` row.

        Returns:
            What happened.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        async with self._sessions.begin() as session:
            # The row stays locked during the provider's call, so two runs never
            # delete the same account, and it is dropped only once that succeeded.
            locked = await session.execute(
                select(ProviderAccountDeletion)
                .where(
                    ProviderAccountDeletion.provider == account.provider,
                    ProviderAccountDeletion.provider_user_id == account.provider_user_id,
                )
                .with_for_update(skip_locked=True)
            )
            row = locked.scalar_one_or_none()
            if row is None:
                return Deletion.BUSY
            if row.reason == ProviderDeletionReason.NEVER_LINKED:
                waiting = await self._never_linked_must_wait(session, row)
                if waiting is not None:
                    return waiting
            try:
                await self._provider.delete_user(account.provider_user_id)
            except AuthProviderError as error:
                row.failed_attempts += 1
                logger.warning(
                    "provider_account_deletion_failed", extra={"error": type(error).__name__}
                )
                return Deletion.FAILED
            await session.delete(row)
            # Only a race links an account that waits for "delete my data"; the
            # identity would point at an account that no longer exists.
            await session.execute(
                delete(WebIdentity).where(
                    WebIdentity.provider == account.provider,
                    WebIdentity.provider_user_id == account.provider_user_id,
                )
            )
            return Deletion.DELETED

    async def _never_linked_must_wait(
        self, session: AsyncSession, row: ProviderAccountDeletion
    ) -> Deletion | None:
        if await email_is_linked(session, row.provider, row.provider_user_id):
            await session.delete(row)
            return Deletion.KEPT
        latest_expiry = await _latest_request_expiry(session, row.provider_user_id)
        if latest_expiry is not None:
            row.delete_after = max(row.delete_after, latest_expiry + self._request_retention)
            return Deletion.POSTPONED
        return None


class SignupCleanup:
    """Deletes old pairing requests, and provider accounts that are due."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        deletions: ProviderAccountDeletions,
        *,
        batch_size: int,
        request_retention: timedelta,
        unlinked_account_ttl: timedelta,
        clock: Clock = _utc_now,
    ) -> None:
        """Create the cleanup.

        Args:
            sessions: Opens a database session.
            deletions: Deletes recorded accounts at the provider.
            batch_size: `SIGNUP_CLEANUP_BATCH_SIZE`.
            request_retention: How long a pairing request is kept after it
                expired: `WEB_SESSION_MINUTES`.
            unlinked_account_ttl: `UNLINKED_WEB_ACCOUNT_TTL_SECONDS`.
            clock: Returns the current time in UTC; tests pass a fixed one.
        """
        self._sessions = sessions
        self._deletions = deletions
        self._provider_name = deletions.provider_name
        self._batch_size = batch_size
        self._request_retention = request_retention
        self._unlinked_account_ttl = unlinked_account_ttl
        self._clock = clock

    async def sweep(self) -> CleanupReport:
        """Run the cleanup once.

        Returns:
            What it did.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        now = self._clock()
        report = CleanupReport(requests_removed=await self._remove_old_requests(now))
        async with self._sessions() as session:
            due = await session.execute(
                select(ProviderAccountDeletion.provider, ProviderAccountDeletion.provider_user_id)
                .where(
                    ProviderAccountDeletion.provider == self._provider_name,
                    ProviderAccountDeletion.delete_after <= now,
                )
                .order_by(ProviderAccountDeletion.delete_after)
                .limit(self._batch_size)
            )
            accounts = [ProviderAccount(*row) for row in due.all()]
        await self._deletions.delete_accounts(accounts, report)
        logger.info("signup_cleanup_finished", extra=report.as_log())
        return report

    async def _remove_old_requests(self, now: datetime) -> int:
        async with self._sessions.begin() as session:
            old = await session.execute(
                select(
                    PairingRequest.id, PairingRequest.provider_user_id, PairingRequest.created_at
                )
                .where(PairingRequest.expires_at < now - self._request_retention)
                .order_by(PairingRequest.expires_at)
                .limit(self._batch_size)
                .with_for_update(skip_locked=True)
            )
            rows = old.all()
            latest_request: dict[str, datetime] = {}
            for _, provider_user_id, created_at in rows:
                known = latest_request.get(provider_user_id, created_at)
                latest_request[provider_user_id] = max(known, created_at)
            for provider_user_id, created_at in latest_request.items():
                if not await email_is_linked(session, self._provider_name, provider_user_id):
                    delete_after = created_at + self._unlinked_account_ttl
                    await session.execute(
                        record_never_linked(self._provider_name, provider_user_id, delete_after)
                    )
            removed = [request_id for request_id, _, _ in rows]
            await session.execute(delete(PairingRequest).where(PairingRequest.id.in_(removed)))
        return len(removed)


def record_never_linked(provider: str, provider_user_id: str, delete_after: datetime) -> Insert:
    """Build the statement that records a never-linked account for deletion.

    Args:
        provider: The auth provider's name.
        provider_user_id: The provider's id of the account.
        delete_after: When it may be deleted.

    Returns:
        An insert that moves an existing `never_linked` deadline later, and
        leaves an `erased` row as it is.
    """
    statement = insert(ProviderAccountDeletion).values(
        provider=provider,
        provider_user_id=provider_user_id,
        reason=ProviderDeletionReason.NEVER_LINKED.value,
        delete_after=delete_after,
    )
    # A later code or request moves the deadline later; a "delete my data" row stays due.
    return statement.on_conflict_do_update(
        index_elements=[ProviderAccountDeletion.provider, ProviderAccountDeletion.provider_user_id],
        set_={
            "delete_after": func.greatest(
                ProviderAccountDeletion.delete_after, statement.excluded.delete_after
            )
        },
        where=ProviderAccountDeletion.reason == ProviderDeletionReason.NEVER_LINKED.value,
    )


async def _latest_request_expiry(session: AsyncSession, provider_user_id: str) -> datetime | None:
    statement = select(func.max(PairingRequest.expires_at)).where(
        PairingRequest.provider_user_id == provider_user_id
    )
    return (await session.execute(statement)).scalar_one_or_none()
