"""The link transaction, with the real database."""

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    PairingRequest,
    PairingStatus,
    PlatformAccount,
    SavedItem,
    User,
    WebIdentity,
)
from app.signup.linking import LinkOutcome, link_when_confirmed
from tests.db_factories import reel_saved_by
from tests.signup.support import (
    NOW,
    PLATFORM,
    PROVIDER,
    add_linked_account,
    add_pairing_request,
    add_web_identity,
    new_code,
    new_provider_user_id,
    new_sender,
)

HANDLE = "synthetic.handle"


async def confirmed_request(
    session: AsyncSession, sender_id: str, provider_user_id: str | None = None
) -> PairingRequest:
    return await add_pairing_request(
        session,
        new_code(),
        status=PairingStatus.CLAIMED,
        claimed_by=sender_id,
        provider_user_id=provider_user_id,
        handle=HANDLE,
        instagram_confirmed_at=NOW,
        web_confirmed_at=NOW + timedelta(seconds=30),
    )


async def account_of(session: AsyncSession, sender_id: str) -> PlatformAccount | None:
    statement = select(PlatformAccount).where(
        PlatformAccount.platform == PLATFORM, PlatformAccount.platform_user_id == sender_id
    )
    return (await session.execute(statement)).scalar_one_or_none()


async def identity_of(session: AsyncSession, provider_user_id: str) -> WebIdentity | None:
    statement = select(WebIdentity).where(WebIdentity.provider_user_id == provider_user_id)
    return (await session.execute(statement)).scalar_one_or_none()


async def test_a_new_sender_gets_a_user_an_account_with_their_handle_and_a_web_identity(
    db_session: AsyncSession,
) -> None:
    sender_id = new_sender()
    request = await confirmed_request(db_session, sender_id)

    outcome = await link_when_confirmed(db_session, request, PROVIDER)

    assert outcome is LinkOutcome.LINKED
    assert request.status == PairingStatus.LINKED
    account = await account_of(db_session, sender_id)
    identity = await identity_of(db_session, request.provider_user_id)
    assert account is not None and identity is not None
    assert account.username == HANDLE
    assert identity.user_id == account.user_id
    assert identity.provider == PROVIDER


async def test_a_grandfathered_sender_keeps_their_user_and_saves(db_session: AsyncSession) -> None:
    sender_id = new_sender()
    user_id = await add_linked_account(db_session, sender_id)
    user = await db_session.get_one(User, user_id)
    item = reel_saved_by(user)
    db_session.add(item)
    await db_session.flush()
    request = await confirmed_request(db_session, sender_id)

    outcome = await link_when_confirmed(db_session, request, PROVIDER)

    assert outcome is LinkOutcome.LINKED
    identity = await identity_of(db_session, request.provider_user_id)
    assert identity is not None and identity.user_id == user_id
    assert (await db_session.get(SavedItem, item.id)) is not None


async def test_nothing_is_linked_until_both_sides_confirmed(db_session: AsyncSession) -> None:
    sender_id = new_sender()
    request = await add_pairing_request(
        db_session,
        new_code(),
        status=PairingStatus.CLAIMED,
        claimed_by=sender_id,
        handle=HANDLE,
        instagram_confirmed_at=NOW,
    )

    outcome = await link_when_confirmed(db_session, request, PROVIDER)

    assert outcome is LinkOutcome.WAITING
    assert request.status == PairingStatus.CLAIMED
    assert await account_of(db_session, sender_id) is None


async def test_linking_again_reports_linked_and_adds_nothing(db_session: AsyncSession) -> None:
    request = await confirmed_request(db_session, new_sender())

    first = await link_when_confirmed(db_session, request, PROVIDER)
    second = await link_when_confirmed(db_session, request, PROVIDER)

    assert (first, second) == (LinkOutcome.LINKED, LinkOutcome.LINKED)


async def test_an_email_linked_before_cancels_the_request_and_creates_no_user(
    db_session: AsyncSession,
) -> None:
    provider_user_id = new_provider_user_id()
    owner_id = await add_linked_account(db_session, new_sender())
    await add_web_identity(db_session, owner_id, provider_user_id)
    sender_id = new_sender()
    request = await confirmed_request(db_session, sender_id, provider_user_id)

    outcome = await link_when_confirmed(db_session, request, PROVIDER)

    assert outcome is LinkOutcome.ALREADY_LINKED
    assert request.status == PairingStatus.CANCELLED
    assert await account_of(db_session, sender_id) is None


async def test_an_account_whose_user_has_an_email_is_not_linked_to_a_second_one(
    db_session: AsyncSession,
) -> None:
    sender_id = new_sender()
    user_id = await add_linked_account(db_session, sender_id)
    first_email = new_provider_user_id()
    await add_web_identity(db_session, user_id, first_email)
    request = await confirmed_request(db_session, sender_id)

    outcome = await link_when_confirmed(db_session, request, PROVIDER)

    assert outcome is LinkOutcome.ALREADY_LINKED
    assert request.status == PairingStatus.CANCELLED
    assert await identity_of(db_session, request.provider_user_id) is None
