"""The website's side of a pairing, with the real database."""

import uuid
from datetime import timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PairingRequest, PairingStatus
from app.signup.codes import pairing_code_digest
from app.signup.web_repository import (
    NewPairingRequest,
    WebAnswer,
    cancel_on_web,
    confirm_on_web,
    find_session_request,
    open_pairing_request,
)
from tests.signup.support import (
    CODE_LIFETIME,
    MASKED_EMAIL,
    NOW,
    PLATFORM,
    PROVIDER,
    add_pairing_request,
    new_code,
    new_provider_user_id,
    new_sender,
)

HANDLE = "synthetic.handle"
AFTER_EXPIRY = NOW + CODE_LIFETIME + timedelta(seconds=1)


def new_digest() -> str:
    return f"synthetic-session-digest-{uuid.uuid4()}"


async def claimed_request(
    session: AsyncSession,
    session_digest: str,
    *,
    handle: str | None = HANDLE,
    instagram_confirmed: bool = False,
) -> PairingRequest:
    return await add_pairing_request(
        session,
        new_code(),
        status=PairingStatus.CLAIMED,
        claimed_by=new_sender(),
        session_digest=session_digest,
        handle=handle,
        instagram_confirmed_at=NOW if instagram_confirmed else None,
    )


async def test_a_new_code_cancels_the_sessions_unfinished_requests_only(
    db_session: AsyncSession,
) -> None:
    digest = new_digest()
    older = await add_pairing_request(db_session, new_code(), session_digest=digest)
    claimed = await claimed_request(db_session, digest)
    other_browsers = await add_pairing_request(db_session, new_code())

    request_id = await open_pairing_request(
        db_session,
        NewPairingRequest(
            provider_user_id=new_provider_user_id(),
            session_digest=digest,
            email_masked=MASKED_EMAIL,
            code_digest=pairing_code_digest(new_code()),
            expires_at=NOW + CODE_LIFETIME,
        ),
    )

    await db_session.refresh(older)
    await db_session.refresh(claimed)
    await db_session.refresh(other_browsers)
    assert older.status == claimed.status == PairingStatus.CANCELLED
    assert other_browsers.status == PairingStatus.OPEN
    new = await db_session.get_one(PairingRequest, request_id)
    assert new.status == PairingStatus.OPEN
    assert new.email_masked == MASKED_EMAIL


async def test_the_session_sees_its_latest_request_and_an_overdue_one_reads_expired(
    db_session: AsyncSession,
) -> None:
    digest = new_digest()
    request = await claimed_request(db_session, digest)

    now_view = await find_session_request(db_session, digest, NOW)
    later_view = await find_session_request(db_session, digest, AFTER_EXPIRY)

    assert now_view is not None and later_view is not None
    assert (now_view.request_id, now_view.status, now_view.handle) == (
        request.id,
        PairingStatus.CLAIMED,
        HANDLE,
    )
    assert later_view.status == PairingStatus.EXPIRED
    assert request.status == PairingStatus.CLAIMED
    assert await find_session_request(db_session, new_digest(), NOW) is None


async def test_confirming_before_instagram_waits(db_session: AsyncSession) -> None:
    digest = new_digest()
    request = await claimed_request(db_session, digest)

    confirmation = await confirm_on_web(db_session, request.id, digest, NOW, PROVIDER)

    assert confirmation.answer is WebAnswer.WAITING_FOR_INSTAGRAM
    assert confirmation.linked_sender is None
    assert request.web_confirmed_at == NOW


async def test_confirming_after_instagram_links_and_names_the_sender_to_tell(
    db_session: AsyncSession,
) -> None:
    digest = new_digest()
    request = await claimed_request(db_session, digest, instagram_confirmed=True)

    confirmation = await confirm_on_web(db_session, request.id, digest, NOW, PROVIDER)
    again = await confirm_on_web(db_session, request.id, digest, NOW, PROVIDER)

    assert confirmation.answer is WebAnswer.LINKED
    assert confirmation.linked_sender is not None
    assert confirmation.linked_sender.platform == PLATFORM
    assert confirmation.linked_sender.sender_id == request.claimed_platform_user_id
    assert confirmation.linked_sender.last_message_at == NOW
    assert request.status == PairingStatus.LINKED
    assert (again.answer, again.linked_sender) == (WebAnswer.LINKED, None)


async def test_another_browser_cannot_confirm_or_cancel(db_session: AsyncSession) -> None:
    request = await claimed_request(db_session, new_digest(), instagram_confirmed=True)

    confirmation = await confirm_on_web(db_session, request.id, new_digest(), NOW, PROVIDER)
    cancellation = await cancel_on_web(db_session, request.id, new_digest(), NOW)

    assert confirmation.answer is cancellation is WebAnswer.NOT_OPEN
    assert request.status == PairingStatus.CLAIMED
    assert request.web_confirmed_at is None


async def test_a_claim_without_a_handle_cannot_be_confirmed(db_session: AsyncSession) -> None:
    digest = new_digest()
    request = await claimed_request(db_session, digest, handle=None)

    confirmation = await confirm_on_web(db_session, request.id, digest, NOW, PROVIDER)

    assert confirmation.answer is WebAnswer.NO_HANDLE
    assert request.web_confirmed_at is None


async def test_an_unclaimed_or_expired_request_cannot_be_confirmed(
    db_session: AsyncSession,
) -> None:
    digest = new_digest()
    unclaimed = await add_pairing_request(db_session, new_code(), session_digest=digest)
    overdue = await claimed_request(db_session, digest)

    first = await confirm_on_web(db_session, unclaimed.id, digest, NOW, PROVIDER)
    second = await confirm_on_web(db_session, overdue.id, digest, AFTER_EXPIRY, PROVIDER)

    assert first.answer is second.answer is WebAnswer.NOT_OPEN
    assert overdue.status == PairingStatus.EXPIRED


async def test_cancel_works_once_and_then_reports_cancelled(db_session: AsyncSession) -> None:
    digest = new_digest()
    request = await claimed_request(db_session, digest)

    first = await cancel_on_web(db_session, request.id, digest, NOW)
    second = await cancel_on_web(db_session, request.id, digest, NOW)
    after = await confirm_on_web(db_session, request.id, digest, NOW, PROVIDER)

    assert first is second is WebAnswer.CANCELLED
    assert after.answer is WebAnswer.NOT_OPEN
    assert request.status == PairingStatus.CANCELLED


async def test_a_linked_request_cannot_be_cancelled(db_session: AsyncSession) -> None:
    digest = new_digest()
    request = await add_pairing_request(
        db_session, new_code(), status=PairingStatus.LINKED, session_digest=digest
    )

    assert await cancel_on_web(db_session, request.id, digest, NOW) is WebAnswer.NOT_OPEN
    assert request.status == PairingStatus.LINKED
