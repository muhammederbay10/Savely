"""The signup gate: the first stop of every message, before ingestion (decision record 0023).

It reads each message in this order:

1. **A tap on the Instagram confirmation** (`savely:signup:yes|no:<request id>`)
   confirms or cancels that pairing request. A "Yes, link" after the website's
   confirmation links the account (`app.signup.linking`).
2. **`LINK <code>`** claims the pairing request with that code, unless the
   sender's account already has an email. A sender may
   send `PAIRING_MAX_FAILED_CLAIMS_PER_HOUR` codes that match no request in an
   hour; after that every code gets "too many attempts" until the hour passes.
3. **Anything else** passes on to ingestion when the sender is linked (has a
   platform account), or signup isn't required (`SIGNUP_MODE=open`). An
   unlinked sender gets a reminder, at most once per
   `SIGNUP_REMINDER_INTERVAL_SECONDS` (at most once per
   `PAIRING_CODE_TTL_SECONDS` while they hold a claim, which expires sooner),
   and nothing they sent is kept. Claiming a code and tapping "Yes, link" free
   the reminder slot, so the next reminder is for the new step. The
   reminder names the step they are stuck on: a sender who claimed a code but
   didn't tap yet gets the Instagram confirmation again; one who tapped "Yes,
   link" is told to finish on the website; anyone else, including someone who
   deleted their data, gets the signup link.

Steps 1 and 2 apply to linked and unlinked senders alike, and also while
signup isn't required, so a code or a tap never reaches chat routing, the
conversation history or the logs. With `SIGNUP_MODE=off` there is no gate.

The gate only decides and queues: each reply is a `send_signup_reply` job,
queued under an id made from the message's id, so a webhook delivered twice
gets one reply.
"""

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.adapters.base import SenderMessage
from app.config.auth import AuthSettings
from app.ingestion.jobs import SEND_SIGNUP_REPLY_JOB, JobQueue, signup_reply_job_id
from app.signup.codes import pairing_code_digest, read_link_message
from app.signup.replies import SignupAnswer, SignupReply, SignupTap, read_signup_tap
from app.signup.repository import (
    AnswerOutcome,
    ClaimOutcome,
    PendingClaim,
    cancel_on_instagram,
    claim_pairing_request,
    confirm_on_instagram,
    find_pending_claim,
    is_linked,
)
from app.signup.state import SignupState

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]

_REPLY_TO_CLAIM = {
    ClaimOutcome.CLAIMED: SignupReply.CONFIRM_LINK,
    ClaimOutcome.NOT_FOUND: SignupReply.CODE_NOT_WORKING,
    ClaimOutcome.EXPIRED: SignupReply.CODE_NOT_WORKING,
    ClaimOutcome.USED: SignupReply.CODE_USED,
    ClaimOutcome.ALREADY_LINKED: SignupReply.ALREADY_LINKED,
}
_REPLY_TO_ANSWER = {
    AnswerOutcome.CONFIRMED: SignupReply.CONFIRMED_ON_INSTAGRAM,
    AnswerOutcome.LINKED: SignupReply.LINKED,
    AnswerOutcome.ALREADY_LINKED: SignupReply.ALREADY_LINKED,
    AnswerOutcome.CANCELLED: SignupReply.CANCELLED,
    AnswerOutcome.NOT_OPEN: SignupReply.NOT_OPEN,
}


class GateDecision(StrEnum):
    """What the gate did with a message."""

    PASS = "pass"  # Ingestion handles it as before.
    HANDLED = "handled"  # The gate answered it, or dropped it; ingestion never sees it.


def _utc_now() -> datetime:
    return datetime.now(UTC)


class SignupGate:
    """Decides, for each incoming message, whether it reaches ingestion."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        state: SignupState,
        job_queue: JobQueue,
        settings: AuthSettings,
        provider: str,
        *,
        required: bool,
        clock: Clock = _utc_now,
    ) -> None:
        """Create the gate.

        Args:
            session_factory: Opens the database sessions.
            state: The reminder limit and wrong-code counts, in Redis.
            job_queue: Where reply jobs are queued.
            settings: The gate's limits and reply wording.
            provider: The auth provider's name, stored with a new link.
            required: Whether a sender without an account is stopped
                (`SIGNUP_MODE=required`) or ingested (`open`).
            clock: Returns the current time in UTC; tests pass a fixed one.
        """
        self._session_factory = session_factory
        self._state = state
        self._job_queue = job_queue
        self._settings = settings
        self._provider = provider
        self._required = required
        self._clock = clock

    async def admit(self, message: SenderMessage) -> GateDecision:
        """Handle a signup message, or let the message through to ingestion.

        Args:
            message: The message, as the adapter read it.

        Returns:
            `PASS` when ingestion should handle the message; `HANDLED` when it
            must not.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        tap = read_signup_tap(message.quick_reply_payload)
        if tap is not None:
            await self._answer_tap(message, tap)
            return GateDecision.HANDLED
        code = None if message.text is None else self._read_code(message.text)
        if code is not None:
            await self._claim(message, code)
            return GateDecision.HANDLED
        if not self._required:
            return GateDecision.PASS
        async with self._session_factory() as session:
            if await is_linked(session, message.platform, message.sender_id):
                return GateDecision.PASS
        await self.turn_away(message)
        return GateDecision.HANDLED

    @property
    def requires_signup(self) -> bool:
        """Whether only a finished signup may create a sender's account (`SIGNUP_MODE=required`)."""
        return self._required

    async def turn_away(self, message: SenderMessage) -> None:
        """Keep nothing of an unlinked sender's message and remind them of signup.

        The reminder names the step they are on, at most once per reminder
        interval. The webhook also calls this when a sender's account was
        deleted after `admit` let the message through.

        Args:
            message: The message, as the adapter read it.

        Raises:
            sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached.
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        async with self._session_factory() as session:
            claim = await find_pending_claim(
                session, message.platform, message.sender_id, self._clock()
            )
        await self._remind(message, claim)

    def _read_code(self, text: str) -> str | None:
        return read_link_message(text, self._settings.pairing_code_length)

    async def _answer_tap(self, message: SenderMessage, tap: SignupTap) -> None:
        platform, sender_id, now = message.platform, message.sender_id, self._clock()
        async with self._session_factory.begin() as session:
            if tap.answer is SignupAnswer.YES:
                outcome = await confirm_on_instagram(
                    session, tap.request_id, platform, sender_id, now, self._provider
                )
            else:
                outcome = await cancel_on_instagram(
                    session, tap.request_id, platform, sender_id, now
                )
        logger.info("signup_confirmation_answered", extra={"outcome": outcome.value})
        await self._queue_reply(message, _REPLY_TO_ANSWER[outcome])
        if outcome is AnswerOutcome.CONFIRMED:
            await self._state.release_reminder_slot(platform, sender_id)

    async def _claim(self, message: SenderMessage, code: str) -> None:
        now = self._clock()
        # Counted before the lookup, so codes sent together can't all pass the limit.
        attempts = await self._state.take_claim_attempt(
            message.platform, message.sender_id, message.message_id, now
        )
        if attempts > self._settings.pairing_max_failed_claims_per_hour:
            logger.info("signup_code_refused", extra={"reason": "too_many_attempts"})
            await self._queue_reply(message, SignupReply.TOO_MANY_ATTEMPTS)
            return
        async with self._session_factory.begin() as session:
            claim = await claim_pairing_request(
                session, pairing_code_digest(code), message.platform, message.sender_id, now
            )
        if claim.outcome is not ClaimOutcome.NOT_FOUND:
            await self._state.forget_claim_attempt(
                message.platform, message.sender_id, message.message_id
            )
        logger.info("signup_code_claimed", extra={"outcome": claim.outcome.value})
        await self._queue_reply(message, _REPLY_TO_CLAIM[claim.outcome], claim.request_id)
        if claim.outcome is ClaimOutcome.CLAIMED:
            await self._state.release_reminder_slot(message.platform, message.sender_id)

    async def _remind(self, message: SenderMessage, claim: PendingClaim | None) -> None:
        interval = timedelta(seconds=self._settings.signup_reminder_interval_seconds)
        if claim is not None:
            # A claim expires after the code's lifetime; its reminder mustn't outlast it.
            interval = min(interval, timedelta(seconds=self._settings.pairing_code_ttl_seconds))
        if not await self._state.take_reminder_slot(message.platform, message.sender_id, interval):
            logger.info("signup_invitation_skipped", extra={"reason": "sent_recently"})
            return
        reply, request_id = _reminder(message, claim)
        try:
            await self._queue_reply(message, reply, request_id)
        except RedisError:
            # Meta delivers the message again after an error; it must find the slot free.
            await self._state.release_reminder_slot(message.platform, message.sender_id)
            raise
        logger.info("signup_invitation_queued", extra={"reply": reply.value})

    async def _queue_reply(
        self, message: SenderMessage, reply: SignupReply, request_id: uuid.UUID | None = None
    ) -> None:
        job_id = signup_reply_job_id(message.platform, message.message_id)
        await self._state.remember_reply_job(message.platform, message.sender_id, job_id)
        await self._job_queue.enqueue(
            SEND_SIGNUP_REPLY_JOB,
            job_id,
            {
                "platform": message.platform,
                "sender_id": message.sender_id,
                "reply": reply.value,
                "request_id": None if request_id is None else str(request_id),
                "last_message_at": message.received_at.isoformat(),
            },
        )


def _reminder(
    message: SenderMessage, claim: PendingClaim | None
) -> tuple[SignupReply, uuid.UUID | None]:
    if claim is None:
        return (SignupReply.INVITE_AFTER_SHARE if message.is_share else SignupReply.INVITE), None
    if claim.confirmed_on_instagram:
        return SignupReply.FINISH_ON_WEBSITE, None
    return SignupReply.CONFIRM_LINK, claim.request_id
