"""Database work for the website's side of a pairing (decision record 0023).

A request belongs to the browser session that opened it: every function here
finds it by the digest of the provider's session id, so one browser can never
see or answer another's request. Every function runs inside the caller's
transaction and never commits; a request is locked before it is changed.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PairingRequest, PairingStatus
from app.signup.linking import LinkOutcome, link_when_confirmed

_UNFINISHED = (PairingStatus.OPEN, PairingStatus.CLAIMED)


@dataclass(frozen=True)
class NewPairingRequest:
    """What the website knows when it opens a request.

    Attributes:
        provider_user_id: The provider's id of the verified email's account.
        session_digest: The digest of the browser's session id.
        email_masked: The email, masked, for the Instagram confirmation.
        code_digest: The digest of the new pairing code.
        expires_at: When the code and the request stop working.
    """

    provider_user_id: str
    session_digest: str
    email_masked: str
    code_digest: str
    expires_at: datetime


@dataclass(frozen=True)
class SessionRequest:
    """The latest request of a browser session, as the website shows it.

    Attributes:
        request_id: The request.
        status: Its status. An unfinished request past its time reads `EXPIRED`.
        handle: The username of the sender who claimed it, once looked up.
        web_confirmed: Whether the website's button was pressed.
    """

    request_id: uuid.UUID
    status: PairingStatus
    handle: str | None
    web_confirmed: bool


class WebAnswer(StrEnum):
    """What pressing a button on the website did."""

    WAITING_FOR_INSTAGRAM = "waiting_for_instagram"
    LINKED = "linked"
    ALREADY_LINKED = "already_linked"
    CANCELLED = "cancelled"
    NOT_OPEN = "not_open"
    NO_HANDLE = "no_handle"  # The claim's username is not known yet.


@dataclass(frozen=True)
class LinkedSender:
    """The sender of a request that was just linked, so the bot can tell them.

    Attributes:
        platform: The sender's platform.
        sender_id: The sender's platform id.
        last_message_at: When they tapped "Yes, link", their last message.
    """

    platform: str
    sender_id: str
    last_message_at: datetime


@dataclass(frozen=True)
class WebConfirmation:
    """The result of the website's confirmation.

    Attributes:
        answer: What happened.
        linked_sender: Who to tell, when this confirmation made the link.
    """

    answer: WebAnswer
    linked_sender: LinkedSender | None = None


_ANSWER_TO_LINK = {
    LinkOutcome.WAITING: WebAnswer.WAITING_FOR_INSTAGRAM,
    LinkOutcome.LINKED: WebAnswer.LINKED,
    LinkOutcome.ALREADY_LINKED: WebAnswer.ALREADY_LINKED,
}


async def open_pairing_request(session: AsyncSession, new: NewPairingRequest) -> uuid.UUID:
    """Open a request for a new code, cancelling the browser session's unfinished one.

    Args:
        session: The session to work in.
        new: The request's details.

    Returns:
        The new request's id.
    """
    await session.execute(
        update(PairingRequest)
        .where(
            PairingRequest.browser_session_digest == new.session_digest,
            PairingRequest.status.in_(_UNFINISHED),
        )
        .values(status=PairingStatus.CANCELLED)
    )
    request = PairingRequest(
        provider_user_id=new.provider_user_id,
        browser_session_digest=new.session_digest,
        code_digest=new.code_digest,
        email_masked=new.email_masked,
        expires_at=new.expires_at,
    )
    session.add(request)
    await session.flush()
    return request.id


async def find_session_request(
    session: AsyncSession, session_digest: str, now: datetime
) -> SessionRequest | None:
    """Return the browser session's latest request, without changing it.

    Args:
        session: The session to work in.
        session_digest: The digest of the browser's session id.
        now: The current time.

    Returns:
        The request; `None` when the session opened none.
    """
    statement = (
        select(PairingRequest)
        .where(PairingRequest.browser_session_digest == session_digest)
        .order_by(PairingRequest.created_at.desc(), PairingRequest.id)
        .limit(1)
    )
    request = (await session.execute(statement)).scalar_one_or_none()
    if request is None:
        return None
    status = PairingStatus(request.status)
    if status in _UNFINISHED and request.expires_at <= now:
        status = PairingStatus.EXPIRED
    return SessionRequest(
        request_id=request.id,
        status=status,
        handle=request.claimed_handle,
        web_confirmed=request.web_confirmed_at is not None,
    )


async def confirm_on_web(
    session: AsyncSession, request_id: uuid.UUID, session_digest: str, now: datetime, provider: str
) -> WebConfirmation:
    """Record that the browser confirmed the claimed handle, and link if it can.

    Args:
        session: The session to work in.
        request_id: The request named by the form.
        session_digest: The digest of the browser's session id.
        now: The current time.
        provider: The auth provider's name, for the web identity.

    Returns:
        `WAITING_FOR_INSTAGRAM` while the sender has not tapped "Yes, link";
        `LINKED`, also when it was linked before; `ALREADY_LINKED` when the
        email or the Instagram account was linked through another request;
        `NO_HANDLE` while the claimer's username is unknown; `NOT_OPEN` when
        the request is not this browser's, not claimed, cancelled or expired.
    """
    request = await _lock_session_request(session, request_id, session_digest)
    if request is None:
        return WebConfirmation(WebAnswer.NOT_OPEN)
    if request.status == PairingStatus.LINKED:
        return WebConfirmation(WebAnswer.LINKED)
    if request.status != PairingStatus.CLAIMED or _expire_if_due(request, now):
        return WebConfirmation(WebAnswer.NOT_OPEN)
    if request.claimed_handle is None:
        return WebConfirmation(WebAnswer.NO_HANDLE)
    if request.web_confirmed_at is None:
        request.web_confirmed_at = now
    answer = _ANSWER_TO_LINK[await link_when_confirmed(session, request, provider)]
    if answer is not WebAnswer.LINKED:
        return WebConfirmation(answer)
    return WebConfirmation(answer, _linked_sender(request))


async def cancel_on_web(
    session: AsyncSession, request_id: uuid.UUID, session_digest: str, now: datetime
) -> WebAnswer:
    """Cancel the browser's request, because the user pressed Cancel.

    Args:
        session: The session to work in.
        request_id: The request named by the form.
        session_digest: The digest of the browser's session id.
        now: The current time.

    Returns:
        `CANCELLED`, also when it was cancelled before; `NOT_OPEN` when it is
        not this browser's, was linked or has expired.
    """
    request = await _lock_session_request(session, request_id, session_digest)
    if request is None:
        return WebAnswer.NOT_OPEN
    if request.status == PairingStatus.CANCELLED:
        return WebAnswer.CANCELLED
    if request.status not in _UNFINISHED or _expire_if_due(request, now):
        return WebAnswer.NOT_OPEN
    request.status = PairingStatus.CANCELLED
    return WebAnswer.CANCELLED


async def _lock_session_request(
    session: AsyncSession, request_id: uuid.UUID, session_digest: str
) -> PairingRequest | None:
    statement = (
        select(PairingRequest)
        .where(
            PairingRequest.id == request_id,
            PairingRequest.browser_session_digest == session_digest,
        )
        .with_for_update()
    )
    return (await session.execute(statement)).scalar_one_or_none()


def _linked_sender(request: PairingRequest) -> LinkedSender:
    # A linked request was claimed and confirmed on Instagram, so none of these is empty.
    if (
        request.claimed_platform is None
        or request.claimed_platform_user_id is None
        or request.instagram_confirmed_at is None
    ):
        raise ValueError("a linked request must be claimed and confirmed on Instagram")
    return LinkedSender(
        request.claimed_platform, request.claimed_platform_user_id, request.instagram_confirmed_at
    )


def _expire_if_due(request: PairingRequest, now: datetime) -> bool:
    if request.expires_at > now:
        return False
    request.status = PairingStatus.EXPIRED
    return True
