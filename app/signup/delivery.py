"""Sends the signup gate's replies; the work behind the `send_signup_reply` job.

Most replies are fixed text. The Instagram confirmation also needs the pairing
request: its masked email goes into the text, and the sender's username is
looked up and kept on the request first, for the website's confirmation. A
failed lookup leaves the username empty and does not stop the reply; the
website asks the user to try again (decision record 0023, point 9).

A message that cannot be sent is logged and not retried: Meta may have
received it, and a retry could send it twice.

Whether the sender is linked is checked again just before sending, since it
may have changed while the reply waited in the queue: "Your account is
linked" goes only to a linked sender, and the signup invitations only to an
unlinked one. "Delete my data" in between must not be followed by either.
"""

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.base import Platform
from app.adapters.instagram_profiles import ProfileLookupError
from app.agent.replies.messenger import MessengerError, OutgoingMessage, SendResult, SendStatus
from app.signup.replies import SignupReplies, SignupReply
from app.signup.repository import find_masked_email, is_linked, record_claimed_handle

logger = logging.getLogger(__name__)


class DeliveryOutcome(StrEnum):
    """What happened to one signup reply."""

    SENT = "sent"
    OUTSIDE_REPLY_WINDOW = "outside_reply_window"
    NOT_SENT = "not_sent"
    NO_LONGER_FITS = "no_longer_fits"


_ONLY_FOR_LINKED = frozenset({SignupReply.LINKED})
_ONLY_FOR_UNLINKED = frozenset(
    {SignupReply.INVITE, SignupReply.INVITE_AFTER_SHARE, SignupReply.FINISH_ON_WEBSITE}
)


class Messenger(Protocol):
    """Sends one DM; `app.agent.replies.messenger.InstagramMessenger` in production."""

    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        """Send one message, unless the reply window has closed.

        Args:
            recipient_id: The sender's platform id.
            message: The message.
            last_user_message_at: When the sender last wrote to the bot.

        Returns:
            Whether it was sent or skipped.

        Raises:
            MessengerError: If it could not be sent.
        """
        ...


class Profiles(Protocol):
    """Looks up usernames; `app.adapters.instagram_profiles.InstagramProfiles` in production."""

    async def username(self, sender_id: str) -> str | None:
        """Return a sender's username, or `None` when there is none.

        Args:
            sender_id: The sender's platform id.

        Returns:
            The username.

        Raises:
            ProfileLookupError: If it could not be looked up.
        """
        ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


class SignupReplySender:
    """Builds and sends one signup reply."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        replies: SignupReplies,
        messenger: Messenger,
        profiles: Profiles,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        """Create the sender.

        Args:
            session_factory: Opens the database sessions.
            replies: Builds the messages.
            messenger: Sends them.
            profiles: Looks up the sender's username for the confirmation.
            clock: Returns the current time in UTC; tests pass a fixed one.
        """
        self._session_factory = session_factory
        self._replies = replies
        self._messenger = messenger
        self._profiles = profiles
        self._clock = clock

    async def send(
        self,
        platform: Platform,
        sender_id: str,
        reply: SignupReply,
        request_id: uuid.UUID | None,
        last_message_at: datetime,
    ) -> DeliveryOutcome:
        """Send one reply to a sender.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.
            reply: Which reply.
            request_id: The claimed pairing request, for `CONFIRM_LINK`.
            last_message_at: When the sender sent the message being answered.

        Returns:
            Whether it was sent, or `NO_LONGER_FITS` when the sender was
            linked or unlinked since it was queued.

        Raises:
            ValueError: If `CONFIRM_LINK` comes without a request.
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        if not await self._still_fits(platform, sender_id, reply):
            logger.info("signup_reply_skipped", extra={"reply": reply.value})
            return DeliveryOutcome.NO_LONGER_FITS
        if reply is SignupReply.CONFIRM_LINK:
            if request_id is None:
                raise ValueError("the link confirmation needs a request id")
            message = await self._confirmation(platform, sender_id, request_id)
        else:
            message = self._replies.fixed(reply)
        try:
            result = await self._messenger.send(sender_id, message, last_message_at)
        except MessengerError as error:
            logger.warning(
                "signup_reply_not_sent",
                extra={"reply": reply.value, "error": type(error).__name__},
            )
            return DeliveryOutcome.NOT_SENT
        if result.status is SendStatus.OUTSIDE_REPLY_WINDOW:
            return DeliveryOutcome.OUTSIDE_REPLY_WINDOW
        return DeliveryOutcome.SENT

    async def _still_fits(self, platform: Platform, sender_id: str, reply: SignupReply) -> bool:
        if reply not in _ONLY_FOR_LINKED | _ONLY_FOR_UNLINKED:
            return True
        async with self._session_factory() as session:
            linked = await is_linked(session, platform, sender_id)
        return linked if reply in _ONLY_FOR_LINKED else not linked

    async def _confirmation(
        self, platform: Platform, sender_id: str, request_id: uuid.UUID
    ) -> OutgoingMessage:
        handle = await self._look_up_handle(sender_id)
        async with self._session_factory.begin() as session:
            now = self._clock()
            if handle is not None:
                await record_claimed_handle(session, request_id, platform, sender_id, handle, now)
            masked_email = await find_masked_email(session, request_id, platform, sender_id, now)
        if masked_email is None:
            return self._replies.fixed(SignupReply.NOT_OPEN)
        return self._replies.confirm_link(masked_email, request_id)

    async def _look_up_handle(self, sender_id: str) -> str | None:
        try:
            return await self._profiles.username(sender_id)
        except ProfileLookupError as error:
            logger.warning("signup_handle_lookup_failed", extra={"reason": str(error)})
            return None
