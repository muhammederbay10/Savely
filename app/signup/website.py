"""What the signup website does, behind its pages (decision record 0023, points 1 and 7).

The pages in `app/web/` handle HTTP, cookies and forms; this service does the
work. A browser signs in with an emailed code, gets a pairing code to send from
Instagram, and then confirms the handle of the sender who claimed it. Every
step after sign-in starts from a session the auth provider has just verified,
and finds the browser's request by the digest of that session's id.

When the website's confirmation completes a link, the bot tells the sender,
under a job id made from the request, so a repeated press sends one message.
"""

import logging
import secrets
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.base import (
    AuthProvider,
    AuthProviderError,
    EmailCodeSent,
    RateLimitedError,
    SessionInvalidError,
    SignedIn,
    VerifiedSession,
)
from app.config.auth import AuthSettings
from app.db.models import PairingStatus
from app.ingestion.jobs import SEND_SIGNUP_REPLY_JOB, JobQueue, signup_reply_job_id
from app.signup.cleanup import ErasureState, ProviderAccountDeletions
from app.signup.codes import (
    browser_session_digest,
    email_digest,
    format_pairing_code,
    generate_pairing_code,
    pairing_code_digest,
)
from app.signup.linking import email_is_linked
from app.signup.masking import mask_email
from app.signup.replies import SignupReply
from app.signup.state import SignupState
from app.signup.web_repository import (
    LinkedSender,
    NewPairingRequest,
    SessionRequest,
    WebAnswer,
    cancel_on_web,
    confirm_on_web,
    find_session_request,
    open_pairing_request,
)

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


class PageState(StrEnum):
    """Where a signed-in browser is in the pairing, which decides the page it sees."""

    NEEDS_CODE = "needs_code"  # No request yet.
    WAITING_FOR_CLAIM = "waiting_for_claim"  # The code was not sent from Instagram yet.
    NEEDS_HANDLE = "needs_handle"  # Claimed, but the sender's username is unknown.
    CONFIRM = "confirm"  # Claimed; the browser should confirm the handle.
    WAITING_FOR_INSTAGRAM = "waiting_for_instagram"  # Confirmed here, not on Instagram.
    LINKED = "linked"
    CLOSED = "closed"  # The latest request was cancelled or expired.
    EMAIL_LINKED = "email_linked"  # The email was linked before, by another browser.


@dataclass(frozen=True)
class PageStatus:
    """What the browser's page shows.

    Attributes:
        state: Where the browser is.
        request_id: The latest request, for the confirmation's form.
        handle: The username of the sender who claimed it.
    """

    state: PageState
    request_id: uuid.UUID | None = None
    handle: str | None = None


class CodeRefusal(StrEnum):
    """Why no pairing code was handed out."""

    EMAIL_LINKED = "email_linked"
    TOO_MANY_CODES = "too_many_codes"


@dataclass(frozen=True)
class IssuedCode:
    """A new pairing code, shown once and never stored.

    Attributes:
        code: The code as shown, e.g. `7KQ2-M9XD`.
        lifetime: How long it can be used.
    """

    code: str
    lifetime: timedelta


_STATE_OF_STATUS = {
    PairingStatus.OPEN: PageState.WAITING_FOR_CLAIM,
    PairingStatus.LINKED: PageState.LINKED,
    PairingStatus.CANCELLED: PageState.CLOSED,
    PairingStatus.EXPIRED: PageState.CLOSED,
}


def _utc_now() -> datetime:
    return datetime.now(UTC)


class AccountDeletionPendingError(AuthProviderError):
    """The account was erased by "delete my data", and the provider hasn't deleted it yet."""


class TooManyEmailCodesError(RateLimitedError):
    """Savely's own hourly limit on emailed codes was reached; the provider was not called."""


class SignupWebsite:
    """Signs browsers in, hands out pairing codes and takes the website's confirmation."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        state: SignupState,
        job_queue: JobQueue,
        provider: AuthProvider,
        deletions: ProviderAccountDeletions,
        settings: AuthSettings,
        clock: Clock = _utc_now,
    ) -> None:
        """Create the service.

        Args:
            session_factory: Opens the database sessions.
            state: Counts the codes emailed and handed out, in Redis.
            job_queue: Where the bot's "linked" message is queued.
            provider: Sends email codes and verifies sessions.
            deletions: Records new provider accounts for deletion, and
                finishes a "delete my data" that is still waiting on the
                provider before the website uses that account again.
            settings: Code length, lifetimes and limits.
            clock: Returns the current time in UTC; tests pass a fixed one.
        """
        self._session_factory = session_factory
        self._state = state
        self._job_queue = job_queue
        self._provider = provider
        self._deletions = deletions
        self._settings = settings
        self._clock = clock

    async def send_email_code(self, email: str) -> EmailCodeSent:
        """Email a sign-in code, within the hourly limits.

        Args:
            email: The address the user typed.

        Sending a code creates the account at the provider, so the account
        is recorded for deletion `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` from now,
        unless it is linked by then. If the email's account was erased by
        "delete my data" and is still waiting to be deleted at the provider,
        it is deleted first, so the code signs in to a new account.

        Returns:
            What is needed to check the code.

        Raises:
            TooManyEmailCodesError: If the address, or the website in all, got
                too many codes within the last hour; nothing was sent.
            AccountDeletionPendingError: If the erased account could not be
                deleted at the provider yet.
            app.auth.base.AuthProviderError: If the provider refused or failed.
            redis.exceptions.RedisError: If Redis cannot be reached.
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        await self._take_email_code_slots(email)
        sent = await self._provider.send_email_code(email)
        erasure = await self._deletions.finish_erasure(sent.provider_user_id)
        if erasure is ErasureState.PENDING:
            raise AccountDeletionPendingError
        if erasure is ErasureState.DELETED_NOW:
            # The first code belongs to the account just deleted; this one creates a new account.
            sent = await self._provider.send_email_code(email)
        delete_after = self._clock() + timedelta(
            seconds=self._settings.unlinked_web_account_ttl_seconds
        )
        await self._deletions.remember_unlinked(sent.provider_user_id, delete_after)
        return sent

    async def _take_email_code_slots(self, email: str) -> None:
        now = self._clock()
        attempt_id = secrets.token_hex(16)
        if not await self._state.take_email_code_slot(
            email_digest(email), attempt_id, now, self._settings.signup_max_email_codes_per_hour
        ):
            logger.info("signup_email_code_limited", extra={"limit": "per_email"})
            raise TooManyEmailCodesError
        if not await self._state.take_total_email_code_slot(
            attempt_id, now, self._settings.signup_max_email_codes_total_per_hour
        ):
            logger.warning("signup_email_code_limited", extra={"limit": "total"})
            raise TooManyEmailCodesError

    async def sign_in(self, method_id: str, code: str) -> SignedIn:
        """Check the emailed code and open a session for `WEB_SESSION_MINUTES`.

        Args:
            method_id: From `send_email_code`.
            code: The code the user typed.

        Returns:
            The new session.

        Raises:
            app.auth.base.AuthProviderError: If the code is wrong, or the
                provider refused or failed.
        """
        return await self._provider.sign_in_with_code(
            method_id, code, self._settings.web_session_minutes
        )

    async def verify(self, session_token: str) -> VerifiedSession:
        """Check the browser's session with the provider, changing nothing, for showing a page.

        Args:
            session_token: The token from the cookie.

        A session of an account erased by "delete my data" is never accepted;
        its deletion at the provider is left to a form or the signup cleanup.

        Returns:
            The session.

        Raises:
            app.auth.base.SessionInvalidError: If it is not valid, or its
                account was erased.
            app.auth.base.AuthProviderError: If the provider failed.
        """
        verified = await self._provider.verify_session(session_token)
        if await self._deletions.waits_for_erasure(verified.provider_user_id):
            raise SessionInvalidError
        return verified

    async def verify_for_change(self, session_token: str) -> VerifiedSession:
        """Check the browser's session with the provider before a form changes something.

        Args:
            session_token: The token from the cookie.

        A session of an account erased by "delete my data" is never accepted;
        if that account still waits to be deleted at the provider, it is
        deleted now.

        Returns:
            The session.

        Raises:
            AccountDeletionPendingError: If the account was erased and could
                not be deleted at the provider yet.
            app.auth.base.SessionInvalidError: If it is not valid, or its
                account was erased.
            app.auth.base.AuthProviderError: If the provider failed.
        """
        verified = await self._provider.verify_session(session_token)
        erasure = await self._deletions.finish_erasure(verified.provider_user_id)
        if erasure is ErasureState.PENDING:
            raise AccountDeletionPendingError
        if erasure is ErasureState.DELETED_NOW:
            raise SessionInvalidError
        return verified

    async def sign_out(self, session_token: str) -> None:
        """End the browser's session.

        Args:
            session_token: The token from the cookie.

        Raises:
            app.auth.base.AuthProviderError: If the provider failed.
        """
        await self._provider.revoke_session(session_token)

    async def issue_code(self, verified: VerifiedSession) -> IssuedCode | CodeRefusal:
        """Open a pairing request with a new code, cancelling the browser's older one.

        Args:
            verified: The browser's session, just verified.

        Returns:
            The code; or why there is none: the email is linked already, or it
            got `PAIRING_MAX_CODES_PER_HOUR` codes within the last hour.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        async with self._session_factory() as session:
            if await email_is_linked(session, self._provider.name, verified.provider_user_id):
                return CodeRefusal.EMAIL_LINKED
        now = self._clock()
        allowed = await self._state.take_code_slot(
            verified.provider_user_id,
            uuid.uuid4().hex,
            now,
            self._settings.pairing_max_codes_per_hour,
        )
        if not allowed:
            logger.info("signup_code_refused", extra={"reason": "too_many_codes"})
            return CodeRefusal.TOO_MANY_CODES
        code = generate_pairing_code(self._settings.pairing_code_length)
        lifetime = timedelta(seconds=self._settings.pairing_code_ttl_seconds)
        async with self._session_factory.begin() as session:
            await open_pairing_request(
                session,
                NewPairingRequest(
                    provider_user_id=verified.provider_user_id,
                    session_digest=browser_session_digest(verified.session_id),
                    email_masked=mask_email(verified.email),
                    code_digest=pairing_code_digest(code),
                    expires_at=now + lifetime,
                ),
            )
        logger.info("signup_code_issued")
        return IssuedCode(code=format_pairing_code(code), lifetime=lifetime)

    async def status(self, verified: VerifiedSession) -> PageStatus:
        """Return where the browser is in the pairing. Changes nothing.

        Args:
            verified: The browser's session, just verified.

        Returns:
            The page to show.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        digest = browser_session_digest(verified.session_id)
        async with self._session_factory() as session:
            request = await find_session_request(session, digest, self._clock())
            if request is not None and request.status == PairingStatus.LINKED:
                return PageStatus(PageState.LINKED, request.request_id, request.handle)
            if await email_is_linked(session, self._provider.name, verified.provider_user_id):
                return PageStatus(PageState.EMAIL_LINKED)
        if request is None:
            return PageStatus(PageState.NEEDS_CODE)
        return PageStatus(_page_state(request), request.request_id, request.handle)

    async def confirm(self, verified: VerifiedSession, request_id: uuid.UUID) -> WebAnswer:
        """Record the browser's "Link this account", and link if Instagram confirmed too.

        Args:
            verified: The browser's session, just verified.
            request_id: The request named by the form.

        Returns:
            What the press did.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
            redis.exceptions.RedisError: If the bot's message cannot be queued.
        """
        digest = browser_session_digest(verified.session_id)
        async with self._session_factory.begin() as session:
            confirmation = await confirm_on_web(
                session, request_id, digest, self._clock(), self._provider.name
            )
        logger.info("signup_confirmed_on_web", extra={"outcome": confirmation.answer.value})
        if confirmation.linked_sender is not None:
            await self._tell_sender_linked(request_id, confirmation.linked_sender)
        return confirmation.answer

    async def cancel(self, verified: VerifiedSession, request_id: uuid.UUID) -> WebAnswer:
        """Cancel the browser's request.

        Args:
            verified: The browser's session, just verified.
            request_id: The request named by the form.

        Returns:
            `CANCELLED`, or `NOT_OPEN` when there was nothing to cancel.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
        """
        digest = browser_session_digest(verified.session_id)
        async with self._session_factory.begin() as session:
            answer = await cancel_on_web(session, request_id, digest, self._clock())
        logger.info("signup_cancelled_on_web", extra={"outcome": answer.value})
        return answer

    async def _tell_sender_linked(self, request_id: uuid.UUID, sender: LinkedSender) -> None:
        job_id = signup_reply_job_id(sender.platform, f"linked-{request_id}")
        await self._state.remember_reply_job(sender.platform, sender.sender_id, job_id)
        await self._job_queue.enqueue(
            SEND_SIGNUP_REPLY_JOB,
            job_id,
            {
                "platform": sender.platform,
                "sender_id": sender.sender_id,
                "reply": SignupReply.LINKED.value,
                "request_id": None,
                "last_message_at": sender.last_message_at.isoformat(),
            },
        )


def _page_state(request: SessionRequest) -> PageState:
    if request.status != PairingStatus.CLAIMED:
        return _STATE_OF_STATUS[request.status]
    if request.handle is None:
        return PageState.NEEDS_HANDLE
    return PageState.WAITING_FOR_INSTAGRAM if request.web_confirmed else PageState.CONFIRM
