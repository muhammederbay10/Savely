"""A fake auth provider for tests and for running the website without Stytch.

It keeps everything in memory and makes no network call. Every email gets the
code `FAKE_EMAIL_CODE`, the same email always gets the same account, and a
session lasts until it is revoked. Tests can make the next call of a kind fail
with `fail_next`.

    provider = FakeAuthProvider()
    sent = await provider.send_email_code("someone@example.com")
    signed_in = await provider.sign_in_with_code(sent.method_id, FAKE_EMAIL_CODE, 30)
"""

import uuid
from dataclasses import dataclass, field
from typing import Final

from app.auth.base import (
    AuthProviderError,
    EmailCodeSent,
    InvalidCodeError,
    InvalidEmailError,
    SessionInvalidError,
    SignedIn,
    VerifiedSession,
)

FAKE_PROVIDER_NAME: Final = "fake"
FAKE_EMAIL_CODE: Final = "000000"


@dataclass
class FakeAuthProvider:
    """An in-memory `AuthProvider`.

    Attributes:
        sent_emails: Every address a code was sent to, in order.
        fail_next: Errors to raise instead of answering, keyed by method name
            (`send_email_code`, `sign_in_with_code`, `verify_session`,
            `revoke_session`, `delete_user`); each is raised once.
        deleted_users: Every account id `delete_user` was called with, in order.
    """

    sent_emails: list[str] = field(default_factory=list)
    deleted_users: list[str] = field(default_factory=list)
    fail_next: dict[str, AuthProviderError] = field(default_factory=dict)
    _accounts: dict[str, str] = field(default_factory=dict)
    _sessions: dict[str, VerifiedSession] = field(default_factory=dict)
    _sessions_opened: int = 0

    @property
    def name(self) -> str:
        """The provider's name, stored next to its account ids."""
        return FAKE_PROVIDER_NAME

    async def send_email_code(self, email: str) -> EmailCodeSent:
        """Record the email and return its account; see `AuthProvider`.

        Args:
            email: The address.

        Returns:
            The method id, which is the email itself, and its account.

        Raises:
            InvalidEmailError: If the address has no "@".
            AuthProviderError: If the test scripted a failure.
        """
        self._raise_scripted_failure("send_email_code")
        if "@" not in email:
            raise InvalidEmailError("invalid_email")
        self.sent_emails.append(email)
        return EmailCodeSent(method_id=email, provider_user_id=self._account_of(email))

    async def sign_in_with_code(self, method_id: str, code: str, session_minutes: int) -> SignedIn:
        """Open a session when the code is `FAKE_EMAIL_CODE`; see `AuthProvider`.

        Args:
            method_id: The email, from `send_email_code`.
            code: The code typed.
            session_minutes: Ignored; fake sessions last until revoked.

        Returns:
            The new session.

        Raises:
            InvalidCodeError: If the code is wrong or no code was sent.
            AuthProviderError: If the test scripted a failure.
        """
        self._raise_scripted_failure("sign_in_with_code")
        if code != FAKE_EMAIL_CODE or method_id not in self._accounts:
            raise InvalidCodeError("otp_code_not_found")
        number = self._sessions_opened
        self._sessions_opened += 1
        token = f"fake-session-token-{number}"
        self._sessions[token] = VerifiedSession(
            session_id=f"fake-session-{number}",
            provider_user_id=self._accounts[method_id],
            email=method_id,
        )
        return SignedIn(session_token=token, session=self._sessions[token])

    async def verify_session(self, session_token: str) -> VerifiedSession:
        """Return the session the token opened; see `AuthProvider`.

        Args:
            session_token: The token.

        Returns:
            The session.

        Raises:
            SessionInvalidError: If the token opened no session, or it was revoked.
            AuthProviderError: If the test scripted a failure.
        """
        self._raise_scripted_failure("verify_session")
        session = self._sessions.get(session_token)
        if session is None:
            raise SessionInvalidError("session_not_found")
        return session

    async def revoke_session(self, session_token: str) -> None:
        """End a session; see `AuthProvider`.

        Args:
            session_token: The token.

        Raises:
            AuthProviderError: If the test scripted a failure.
        """
        self._raise_scripted_failure("revoke_session")
        self._sessions.pop(session_token, None)

    async def delete_user(self, provider_user_id: str) -> None:
        """Forget an account and end its sessions; see `AuthProvider`.

        The same email then gets a new account, as at Stytch.

        Args:
            provider_user_id: The account.

        Raises:
            AuthProviderError: If the test scripted a failure.
        """
        self._raise_scripted_failure("delete_user")
        self.deleted_users.append(provider_user_id)
        emails = [email for email, account in self._accounts.items() if account == provider_user_id]
        for email in emails:
            del self._accounts[email]
        ended = [
            token
            for token, session in self._sessions.items()
            if session.provider_user_id == provider_user_id
        ]
        for token in ended:
            del self._sessions[token]

    def _account_of(self, email: str) -> str:
        if email not in self._accounts:
            # Unique across fakes, because Redis keys outlive a test.
            self._accounts[email] = f"fake-user-{uuid.uuid4()}"
        return self._accounts[email]

    def _raise_scripted_failure(self, method_name: str) -> None:
        error = self.fail_next.pop(method_name, None)
        if error is not None:
            raise error
