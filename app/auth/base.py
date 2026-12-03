"""The interface every auth provider implements, and the errors it raises.

The signup website (decision record 0023) needs four things from a provider:
send a one-time code to an email, accept the code and open a session, check a
session on every request that changes something, and end a session. Only
`app/auth/` talks to a provider; everything else uses this interface, and tests
use `app.auth.fakes.FakeAuthProvider`.

No error message holds an email, a code or a token.
"""

from dataclasses import dataclass
from typing import Protocol


class AuthProviderError(Exception):
    """The provider could not be reached, or answered in a way Savely does not expect."""


class InvalidEmailError(AuthProviderError):
    """The provider refused the email address as malformed."""


class InvalidCodeError(AuthProviderError):
    """The code is wrong, was already used or has expired."""


class SessionInvalidError(AuthProviderError):
    """The session has expired, was revoked or never existed."""


class RateLimitedError(AuthProviderError):
    """The provider refused the request because too many were sent."""


@dataclass(frozen=True)
class EmailCodeSent:
    """A code that was emailed.

    Attributes:
        method_id: The provider's id of the email address, needed to check the code.
        provider_user_id: The provider's id of the account the email belongs to.
    """

    method_id: str
    provider_user_id: str


@dataclass(frozen=True)
class VerifiedSession:
    """A session that the provider confirmed is valid now.

    Attributes:
        session_id: The provider's id of the session. Unlike the token, it is
            not a secret and never changes for the session.
        provider_user_id: The provider's id of the signed-in account.
        email: The account's verified email. Mask it before keeping or showing
            it, and never log it.
    """

    session_id: str
    provider_user_id: str
    email: str


@dataclass(frozen=True)
class SignedIn:
    """The result of a correct email code: a new session.

    Attributes:
        session_token: The secret that proves the session; it goes in a cookie.
        session: The session it proves.
    """

    session_token: str
    session: VerifiedSession


class AuthProvider(Protocol):
    """Email codes and sessions, from a hosted provider such as Stytch."""

    @property
    def name(self) -> str:
        """The provider's name, stored next to its account ids, e.g. `stytch`."""
        ...

    async def send_email_code(self, email: str) -> EmailCodeSent:
        """Email a one-time code, creating the provider's account if it is new.

        Args:
            email: The address to send it to.

        Returns:
            What is needed to check the code.

        Raises:
            InvalidEmailError: If the address is malformed.
            RateLimitedError: If too many codes were sent.
            AuthProviderError: If the provider failed.
        """
        ...

    async def sign_in_with_code(self, method_id: str, code: str, session_minutes: int) -> SignedIn:
        """Check an emailed code and open a session.

        Args:
            method_id: From `send_email_code`.
            code: The code the user typed.
            session_minutes: How long the session lasts.

        Returns:
            The new session.

        Raises:
            InvalidCodeError: If the code is wrong, used or expired.
            RateLimitedError: If too many attempts were made.
            AuthProviderError: If the provider failed.
        """
        ...

    async def verify_session(self, session_token: str) -> VerifiedSession:
        """Check that a session is still valid, without extending it.

        Args:
            session_token: The token from the cookie.

        Returns:
            The session.

        Raises:
            SessionInvalidError: If it expired, was revoked or never existed.
            AuthProviderError: If the provider failed.
        """
        ...

    async def revoke_session(self, session_token: str) -> None:
        """End a session. Ending one that already ended is not an error.

        Args:
            session_token: The token from the cookie.

        Raises:
            AuthProviderError: If the provider failed.
        """
        ...

    async def delete_user(self, provider_user_id: str) -> None:
        """Delete an account at the provider, which also ends its sessions.

        Deleting an account that no longer exists is not an error.

        Args:
            provider_user_id: The provider's id of the account.

        Raises:
            RateLimitedError: If too many requests were made.
            AuthProviderError: If the provider failed.
        """
        ...
