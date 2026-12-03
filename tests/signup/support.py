"""Helpers for the signup tests: pairing requests and linked accounts in the test database."""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import PairingRequest, PairingStatus, PlatformAccount, User, WebIdentity
from app.signup.codes import generate_pairing_code, pairing_code_digest

PLATFORM = "instagram"
NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
CODE_LIFETIME = timedelta(minutes=10)
MASKED_EMAIL = "j***@g***.com"
PROVIDER = "synthetic-provider"
CODE_LENGTH = 8


def new_code() -> str:
    """A fresh code as the website makes them, so tests never share a request."""
    return generate_pairing_code(CODE_LENGTH)


async def add_pairing_request(
    session: AsyncSession,
    code: str,
    *,
    expires_at: datetime = NOW + CODE_LIFETIME,
    status: PairingStatus = PairingStatus.OPEN,
    claimed_by: str | None = None,
    provider_user_id: str | None = None,
    session_digest: str | None = None,
    handle: str | None = None,
    instagram_confirmed_at: datetime | None = None,
    web_confirmed_at: datetime | None = None,
) -> PairingRequest:
    """Store a request as the website opens it, and as far along as a test needs."""
    request = PairingRequest(
        provider_user_id=provider_user_id or new_provider_user_id(),
        browser_session_digest=session_digest or f"synthetic-session-digest-{uuid.uuid4()}",
        code_digest=pairing_code_digest(code),
        email_masked=MASKED_EMAIL,
        status=status,
        claimed_platform=None if claimed_by is None else PLATFORM,
        claimed_platform_user_id=claimed_by,
        claimed_handle=handle,
        instagram_confirmed_at=instagram_confirmed_at,
        web_confirmed_at=web_confirmed_at,
        expires_at=expires_at,
    )
    session.add(request)
    await session.flush()
    return request


async def add_linked_account(session: AsyncSession, sender_id: str) -> uuid.UUID:
    """Store a user with an Instagram account, as every user before the gate has."""
    user = User()
    session.add(user)
    await session.flush()
    session.add(PlatformAccount(user_id=user.id, platform=PLATFORM, platform_user_id=sender_id))
    await session.flush()
    return user.id


def new_provider_user_id() -> str:
    """A fresh auth provider account id."""
    return f"synthetic-provider-user-{uuid.uuid4()}"


def new_sender() -> str:
    """A fresh Instagram-scoped id."""
    return str(uuid.uuid4().int)[:16]


async def add_web_identity(
    session: AsyncSession, user_id: uuid.UUID, provider_user_id: str, provider: str = PROVIDER
) -> None:
    """Link an email to a user, as a finished signup does."""
    session.add(WebIdentity(user_id=user_id, provider=provider, provider_user_id=provider_user_id))
    await session.flush()
