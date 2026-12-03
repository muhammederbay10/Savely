"""The link: one transaction that joins an Instagram account to a verified email.

It runs once both confirmations are recorded (decision record 0023, point 5),
on whichever side confirmed second: the Instagram tap or the website's button.
The caller has locked the pairing request and checked that it is claimed and
not expired. The link then:

1. refuses when the email, or the Instagram account's user, already has a web
   identity, and cancels the request;
2. reuses the Savely user of a grandfathered Instagram account, or creates the
   user and its platform account;
3. keeps the claimed handle as the account's username, writes the web identity
   and marks the request linked.

Unique keys allow one web identity per user and one per provider account, so a
second link that races this one fails there and is reported as already linked.
"""

from enum import StrEnum

from sqlalchemy import exists, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PairingRequest, PairingStatus, PlatformAccount, WebIdentity
from app.ingestion.repository import find_or_create_user


class LinkOutcome(StrEnum):
    """What trying to link did."""

    WAITING = "waiting"  # One side has not confirmed yet.
    LINKED = "linked"
    ALREADY_LINKED = "already_linked"


async def link_when_confirmed(
    session: AsyncSession, request: PairingRequest, provider: str
) -> LinkOutcome:
    """Link the request's Instagram account and email, if both sides confirmed.

    Args:
        session: The session to work in; the caller commits it.
        request: The pairing request, locked, claimed and not expired.
        provider: The auth provider's name, e.g. `stytch`.

    Returns:
        `WAITING` when a confirmation is missing; `LINKED`, also when it was
        linked before; `ALREADY_LINKED` when the email or the Instagram account
        was linked through another request, which cancels this one.

    Raises:
        ValueError: If the request was never claimed.
        sqlalchemy.exc.SQLAlchemyError: If the database fails.
    """
    if request.status == PairingStatus.LINKED:
        return LinkOutcome.LINKED
    if request.claimed_platform is None or request.claimed_platform_user_id is None:
        raise ValueError("only a claimed request can be linked")
    if request.instagram_confirmed_at is None or request.web_confirmed_at is None:
        return LinkOutcome.WAITING
    platform, sender_id = request.claimed_platform, request.claimed_platform_user_id
    if await email_is_linked(session, provider, request.provider_user_id) or (
        await account_has_email(session, platform, sender_id)
    ):
        request.status = PairingStatus.CANCELLED
        return LinkOutcome.ALREADY_LINKED
    try:
        async with session.begin_nested():
            user_id = await find_or_create_user(session, platform, sender_id)
            await session.execute(
                update(PlatformAccount)
                .where(
                    PlatformAccount.platform == platform,
                    PlatformAccount.platform_user_id == sender_id,
                )
                .values(username=request.claimed_handle)
            )
            session.add(
                WebIdentity(
                    user_id=user_id, provider=provider, provider_user_id=request.provider_user_id
                )
            )
    except IntegrityError:
        request.status = PairingStatus.CANCELLED
        return LinkOutcome.ALREADY_LINKED
    request.status = PairingStatus.LINKED
    return LinkOutcome.LINKED


async def email_is_linked(session: AsyncSession, provider: str, provider_user_id: str) -> bool:
    """Check whether a provider account already has a Savely user.

    Args:
        session: The session to work in.
        provider: The auth provider's name.
        provider_user_id: The provider's id of the account.

    Returns:
        Whether a web identity exists for it.
    """
    statement = select(
        exists().where(
            WebIdentity.provider == provider, WebIdentity.provider_user_id == provider_user_id
        )
    )
    return bool((await session.execute(statement)).scalar())


async def account_has_email(session: AsyncSession, platform: str, sender_id: str) -> bool:
    """Check whether a platform account's user already linked an email.

    Args:
        session: The session to work in.
        platform: The account's platform.
        sender_id: The account's platform id.

    Returns:
        Whether the account exists and its user has a web identity.
    """
    statement = select(
        exists()
        .where(PlatformAccount.user_id == WebIdentity.user_id)
        .where(PlatformAccount.platform == platform, PlatformAccount.platform_user_id == sender_id)
    )
    return bool((await session.execute(statement)).scalar())
