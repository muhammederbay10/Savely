"""Database work for the signup gate: who is linked, and the Instagram side of a pairing.

Every function runs inside the caller's transaction and never commits.

A pairing request is locked (`SELECT … FOR UPDATE`) before it is read and
changed, so two deliveries of the same message, or a claim and a tap at the
same moment, are handled one after the other and see each other's result.
Each step can be repeated: claiming a request the same sender already claimed,
or confirming it twice, gives the same outcome again.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from sqlalchemy import ColumnElement, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.base import Platform
from app.db.models import PairingRequest, PairingStatus, PlatformAccount
from app.signup.linking import LinkOutcome, account_has_email, link_when_confirmed


class ClaimOutcome(StrEnum):
    """What sending a pairing code did."""

    CLAIMED = "claimed"
    NOT_FOUND = "not_found"
    EXPIRED = "expired"
    USED = "used"
    ALREADY_LINKED = "already_linked"


class AnswerOutcome(StrEnum):
    """What a tap on the Instagram confirmation's buttons did."""

    CONFIRMED = "confirmed"  # Waiting for the website's confirmation.
    LINKED = "linked"
    ALREADY_LINKED = "already_linked"
    CANCELLED = "cancelled"
    NOT_OPEN = "not_open"


@dataclass(frozen=True)
class Claim:
    """The result of sending a pairing code.

    Attributes:
        outcome: What happened.
        request_id: The request this sender now holds; `None` unless `CLAIMED`.
    """

    outcome: ClaimOutcome
    request_id: uuid.UUID | None = None


@dataclass(frozen=True)
class PendingClaim:
    """A sender's claim that still waits for a confirmation, for a recovery message.

    Attributes:
        request_id: The claimed request.
        confirmed_on_instagram: Whether the sender tapped "Yes, link"; then
            only the website's confirmation is missing.
    """

    request_id: uuid.UUID
    confirmed_on_instagram: bool


async def is_linked(session: AsyncSession, platform: Platform, sender_id: str) -> bool:
    """Check whether a sender has a Savely account.

    Every account that had one before the gate keeps it, so existing users pass.

    Args:
        session: The session to work in.
        platform: The sender's platform.
        sender_id: The sender's platform id.

    Returns:
        Whether a platform account exists for the sender.
    """
    statement = select(PlatformAccount.id).where(
        PlatformAccount.platform == platform, PlatformAccount.platform_user_id == sender_id
    )
    return (await session.execute(statement.limit(1))).first() is not None


async def find_pending_claim(
    session: AsyncSession, platform: Platform, sender_id: str, now: datetime
) -> PendingClaim | None:
    """Find the sender's latest claim that is neither finished nor expired.

    Args:
        session: The session to work in.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        now: The current time.

    Returns:
        The claim; `None` when the sender holds no request that can still be linked.
    """
    statement = (
        select(PairingRequest.id, PairingRequest.instagram_confirmed_at)
        .where(
            PairingRequest.claimed_platform == platform,
            PairingRequest.claimed_platform_user_id == sender_id,
            PairingRequest.status == PairingStatus.CLAIMED,
            PairingRequest.expires_at > now,
        )
        .order_by(PairingRequest.created_at.desc())
        .limit(1)
    )
    row = (await session.execute(statement)).first()
    if row is None:
        return None
    request_id, instagram_confirmed_at = row
    return PendingClaim(request_id, confirmed_on_instagram=instagram_confirmed_at is not None)


async def claim_pairing_request(
    session: AsyncSession, code_digest: str, platform: Platform, sender_id: str, now: datetime
) -> Claim:
    """Let a sender claim the request whose code they sent.

    The first sender to send an open code claims it. The same sender sending it
    again gets the same claim back, so a repeated delivery changes nothing. A
    sender whose account already has an email claims nothing, whatever the
    code, so the answer reveals nothing about which codes exist.

    Args:
        session: The session to work in.
        code_digest: The digest of the code the sender sent.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        now: The current time.

    Returns:
        `CLAIMED` with the request's id; `ALREADY_LINKED` when the sender's
        account already has an email; `NOT_FOUND` when no request has the
        code; `EXPIRED` when its time is up; `USED` when another sender
        claimed it, or it was linked or cancelled.
    """
    if await account_has_email(session, platform, sender_id):
        return Claim(ClaimOutcome.ALREADY_LINKED)
    request = await _lock_request(session, PairingRequest.code_digest == code_digest)
    if request is None:
        return Claim(ClaimOutcome.NOT_FOUND)
    if _is_expired(request, now):
        _expire(request)
        return Claim(ClaimOutcome.EXPIRED)
    if request.status == PairingStatus.OPEN:
        request.status = PairingStatus.CLAIMED
        request.claimed_platform = platform
        request.claimed_platform_user_id = sender_id
        return Claim(ClaimOutcome.CLAIMED, request.id)
    if request.status == PairingStatus.CLAIMED and _is_claimed_by(request, platform, sender_id):
        return Claim(ClaimOutcome.CLAIMED, request.id)
    return Claim(ClaimOutcome.USED)


_ANSWER_TO_LINK = {
    LinkOutcome.WAITING: AnswerOutcome.CONFIRMED,
    LinkOutcome.LINKED: AnswerOutcome.LINKED,
    LinkOutcome.ALREADY_LINKED: AnswerOutcome.ALREADY_LINKED,
}


async def confirm_on_instagram(
    session: AsyncSession,
    request_id: uuid.UUID,
    platform: Platform,
    sender_id: str,
    now: datetime,
    provider: str,
) -> AnswerOutcome:
    """Record that the sender tapped "Yes, link" under the masked email, and link if it can.

    Args:
        session: The session to work in.
        request_id: The request named by the button's payload.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        now: The current time.
        provider: The auth provider's name, for the web identity.

    Returns:
        `CONFIRMED`, also when it was confirmed before, while the website has
        not confirmed; `LINKED` when the website had confirmed, or it was
        linked before; `ALREADY_LINKED` when the email or the account was
        linked through another request; `NOT_OPEN` when the request is not
        claimed by this sender, has expired, or was cancelled.
    """
    request = await _lock_request(session, PairingRequest.id == request_id)
    if request is None or not _is_claimed_by(request, platform, sender_id):
        return AnswerOutcome.NOT_OPEN
    if request.status == PairingStatus.LINKED:
        return AnswerOutcome.LINKED
    if not _is_still_claimed(request, now):
        return AnswerOutcome.NOT_OPEN
    if request.instagram_confirmed_at is None:
        request.instagram_confirmed_at = now
    return _ANSWER_TO_LINK[await link_when_confirmed(session, request, provider)]


async def cancel_on_instagram(
    session: AsyncSession, request_id: uuid.UUID, platform: Platform, sender_id: str, now: datetime
) -> AnswerOutcome:
    """Cancel a request because the sender tapped "No" under the masked email.

    Args:
        session: The session to work in.
        request_id: The request named by the button's payload.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        now: The current time.

    Returns:
        `CANCELLED`, also when this sender cancelled it before; `NOT_OPEN`
        when the request is not this sender's, has expired, or was linked.
    """
    request = await _lock_request(session, PairingRequest.id == request_id)
    if request is None or not _is_claimed_by(request, platform, sender_id):
        return AnswerOutcome.NOT_OPEN
    if request.status == PairingStatus.CANCELLED:
        return AnswerOutcome.CANCELLED
    if request.status != PairingStatus.CLAIMED or _is_expired(request, now):
        return AnswerOutcome.NOT_OPEN
    request.status = PairingStatus.CANCELLED
    return AnswerOutcome.CANCELLED


async def find_masked_email(
    session: AsyncSession, request_id: uuid.UUID, platform: Platform, sender_id: str, now: datetime
) -> str | None:
    """Return the masked email to show in the Instagram confirmation.

    Args:
        session: The session to work in.
        request_id: The request the sender claimed.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        now: The current time.

    Returns:
        The masked email, e.g. `j***@g***.com`; `None` when the request is no
        longer claimed by this sender or has expired.
    """
    request = await _lock_claimed_request(session, request_id, platform, sender_id, now)
    return None if request is None else request.email_masked


async def record_claimed_handle(
    session: AsyncSession,
    request_id: uuid.UUID,
    platform: Platform,
    sender_id: str,
    handle: str,
    now: datetime,
) -> bool:
    """Keep the claiming sender's handle, for the website's confirmation.

    Args:
        session: The session to work in.
        request_id: The request the sender claimed.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        handle: The sender's username, as the platform reported it.
        now: The current time.

    Returns:
        Whether it was kept. `False` means the request is no longer claimed
        by this sender, or has expired.
    """
    request = await _lock_claimed_request(session, request_id, platform, sender_id, now)
    if request is None:
        return False
    request.claimed_handle = handle
    return True


async def _lock_request(
    session: AsyncSession, condition: ColumnElement[bool]
) -> PairingRequest | None:
    statement = select(PairingRequest).where(condition).with_for_update()
    return (await session.execute(statement)).scalar_one_or_none()


async def _lock_claimed_request(
    session: AsyncSession, request_id: uuid.UUID, platform: Platform, sender_id: str, now: datetime
) -> PairingRequest | None:
    request = await _lock_request(session, PairingRequest.id == request_id)
    if request is None or not _is_claimed_by(request, platform, sender_id):
        return None
    return request if _is_still_claimed(request, now) else None


def _is_still_claimed(request: PairingRequest, now: datetime) -> bool:
    if request.status != PairingStatus.CLAIMED:
        return False
    if _is_expired(request, now):
        _expire(request)
        return False
    return True


def _is_claimed_by(request: PairingRequest, platform: Platform, sender_id: str) -> bool:
    return request.claimed_platform == platform and request.claimed_platform_user_id == sender_id


def _is_expired(request: PairingRequest, now: datetime) -> bool:
    return request.status != PairingStatus.LINKED and request.expires_at <= now


def _expire(request: PairingRequest) -> None:
    if request.status in (PairingStatus.OPEN, PairingStatus.CLAIMED):
        request.status = PairingStatus.EXPIRED
