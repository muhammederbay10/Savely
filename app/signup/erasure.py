"""Erases what the signup gate keeps in Redis about a user, for "delete my data".

That includes the signup replies still queued for the user's accounts: their
arguments hold the sender's platform id.
"""

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import PlatformAccount, WebIdentity
from app.ingestion.jobs import JobQueue
from app.signup.state import SignupState


class SignupDataEraser:
    """The signup gate's store, in `UserDataEraser`'s list of stores outside Postgres.

    Signup keeps its counters per platform account and per verified email, not
    per user, so this looks up the user's accounts and web identity first. It
    runs while "delete my data" holds the user's row lock, before the accounts
    are deleted.
    """

    def __init__(
        self, sessions: async_sessionmaker[AsyncSession], state: SignupState, job_queue: JobQueue
    ) -> None:
        """Create the eraser.

        Args:
            sessions: Opens a database session, to read the user's accounts.
            state: The signup gate's Redis state.
            job_queue: The queue the signup replies wait in.
        """
        self._sessions = sessions
        self._state = state
        self._job_queue = job_queue

    async def erase_user(self, user_id: uuid.UUID, saved_item_ids: Sequence[uuid.UUID]) -> None:
        """Delete the queued replies and counters of the user's accounts and verified email.

        Args:
            user_id: The user.
            saved_item_ids: Not used; the gate keeps nothing per item.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        statement = select(PlatformAccount.platform, PlatformAccount.platform_user_id).where(
            PlatformAccount.user_id == user_id
        )
        identities = select(WebIdentity.provider_user_id).where(WebIdentity.user_id == user_id)
        async with self._sessions() as session:
            accounts = (await session.execute(statement)).all()
            provider_user_ids = (await session.execute(identities)).scalars().all()
        for platform, sender_id in accounts:
            await self._job_queue.discard(await self._state.reply_jobs(platform, sender_id))
            await self._state.erase_sender(platform, sender_id)
        for provider_user_id in provider_user_ids:
            await self._state.erase_web_account(provider_user_id)
