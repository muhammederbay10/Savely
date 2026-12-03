"""The Stytch client: email one-time codes and sessions over Stytch's REST API.

It calls five endpoints of Stytch's consumer API with HTTP Basic auth
(`project id : secret`):

- `POST /v1/otps/email/login_or_create` emails a code;
- `POST /v1/otps/authenticate` checks it and opens a session;
- `POST /v1/sessions/authenticate` checks a session, without extending it;
- `POST /v1/sessions/revoke` ends one;
- `DELETE /v1/users/{user_id}` deletes a user, with their sessions.

Stytch reports a failure as JSON with an `error_type`, e.g. `otp_code_not_found`,
which is mapped to the errors in `app.auth.base`. No email, code or token is
logged or put into an error message.
"""

import logging
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ValidationError

from app.auth.base import (
    AuthProviderError,
    EmailCodeSent,
    InvalidCodeError,
    InvalidEmailError,
    RateLimitedError,
    SessionInvalidError,
    SignedIn,
    VerifiedSession,
)
from app.config.auth_provider import AuthProviderSettings

logger = logging.getLogger(__name__)

PROVIDER_NAME: Final = "stytch"
_SEND_EMAIL_CODE_PATH: Final = "/v1/otps/email/login_or_create"
_AUTHENTICATE_CODE_PATH: Final = "/v1/otps/authenticate"
_AUTHENTICATE_SESSION_PATH: Final = "/v1/sessions/authenticate"
_REVOKE_SESSION_PATH: Final = "/v1/sessions/revoke"
_USERS_PATH: Final = "/v1/users/"
_HTTP_TOO_MANY_REQUESTS: Final = 429
_INVALID_EMAIL_ERRORS: Final = frozenset({"invalid_email", "invalid_email_sandbox"})
_INVALID_CODE_ERRORS: Final = frozenset({"otp_code_not_found", "unable_to_auth_otp_code"})
_INVALID_SESSION_ERRORS: Final = frozenset({"session_not_found"})
_UNKNOWN_USER_ERRORS: Final = frozenset({"user_not_found"})


class _ErrorBody(BaseModel):
    error_type: str = ""


class _CodeSent(BaseModel):
    email_id: str
    user_id: str


class _Email(BaseModel):
    email: str
    verified: bool


class _User(BaseModel):
    emails: list[_Email]


class _Session(BaseModel):
    session_id: str
    user_id: str


class _SessionAnswer(BaseModel):
    session_token: str
    session: _Session
    user: _User


class StytchAuthProvider:
    """Stytch's consumer API, as an `AuthProvider`."""

    def __init__(self, http_client: httpx.AsyncClient, settings: AuthProviderSettings) -> None:
        """Create the client.

        Args:
            http_client: The HTTP client to use. The caller owns and closes it;
                tests pass one with a mock transport.
            settings: Stytch's address, the project's credentials, the time
                limit of one request and the lifetime of an emailed code.
        """
        self._http_client = http_client
        self._settings = settings
        self._base_url = str(settings.auth_provider_api_url).rstrip("/")
        self._auth = httpx.BasicAuth(
            settings.auth_provider_project_id, settings.auth_provider_secret.get_secret_value()
        )

    @property
    def name(self) -> str:
        """The provider's name, stored next to its account ids."""
        return PROVIDER_NAME

    async def send_email_code(self, email: str) -> EmailCodeSent:
        """Email a one-time code, creating the Stytch user if the email is new.

        Args:
            email: The address to send it to.

        Returns:
            The email's id, needed to check the code, and the Stytch user's id.

        Raises:
            InvalidEmailError: If Stytch refused the address.
            RateLimitedError: If Stytch refused because of too many requests.
            AuthProviderError: If Stytch failed or could not be reached.
        """
        body: dict[str, str | int] = {
            "email": email,
            "expiration_minutes": self._settings.email_code_minutes,
        }
        response = await self._post(_SEND_EMAIL_CODE_PATH, body)
        self._raise_for_error(response, _INVALID_EMAIL_ERRORS, InvalidEmailError)
        sent = _parse(_CodeSent, response)
        return EmailCodeSent(method_id=sent.email_id, provider_user_id=sent.user_id)

    async def sign_in_with_code(self, method_id: str, code: str, session_minutes: int) -> SignedIn:
        """Check an emailed code and open a session.

        Args:
            method_id: The email's id from `send_email_code`.
            code: The code the user typed.
            session_minutes: How long the session lasts.

        Returns:
            The new session.

        Raises:
            InvalidCodeError: If the code is wrong, used or expired.
            RateLimitedError: If Stytch refused because of too many requests.
            AuthProviderError: If Stytch failed or could not be reached.
        """
        body: dict[str, str | int] = {
            "method_id": method_id,
            "code": code,
            "session_duration_minutes": session_minutes,
        }
        response = await self._post(_AUTHENTICATE_CODE_PATH, body)
        self._raise_for_error(response, _INVALID_CODE_ERRORS, InvalidCodeError)
        answer = _parse(_SessionAnswer, response)
        return SignedIn(session_token=answer.session_token, session=_verified(answer))

    async def verify_session(self, session_token: str) -> VerifiedSession:
        """Check that a session is still valid. Its lifetime is not extended.

        Args:
            session_token: The token from the cookie.

        Returns:
            The session.

        Raises:
            SessionInvalidError: If it expired, was revoked or never existed.
            RateLimitedError: If Stytch refused because of too many requests.
            AuthProviderError: If Stytch failed or could not be reached.
        """
        response = await self._post(_AUTHENTICATE_SESSION_PATH, {"session_token": session_token})
        self._raise_for_error(response, _INVALID_SESSION_ERRORS, SessionInvalidError)
        return _verified(_parse(_SessionAnswer, response))

    async def revoke_session(self, session_token: str) -> None:
        """End a session. A session that already ended counts as ended.

        Args:
            session_token: The token from the cookie.

        Raises:
            RateLimitedError: If Stytch refused because of too many requests.
            AuthProviderError: If Stytch failed or could not be reached.
        """
        response = await self._post(_REVOKE_SESSION_PATH, {"session_token": session_token})
        if _error_type(response) in _INVALID_SESSION_ERRORS:
            return
        self._raise_for_error(response, _INVALID_SESSION_ERRORS, SessionInvalidError)

    async def delete_user(self, provider_user_id: str) -> None:
        """Delete a Stytch user, which also revokes their sessions.

        A user Stytch doesn't know (already deleted) counts as deleted.

        Args:
            provider_user_id: The Stytch user's id.

        Raises:
            RateLimitedError: If Stytch refused because of too many requests.
            AuthProviderError: If Stytch failed or could not be reached.
        """
        path = _USERS_PATH + quote(provider_user_id, safe="")
        response = await self._send("DELETE", path, body=None)
        if _error_type(response) in _UNKNOWN_USER_ERRORS:
            return
        self._raise_for_error(response, frozenset(), AuthProviderError)

    async def _post(self, path: str, body: dict[str, str | int]) -> httpx.Response:
        return await self._send("POST", path, body)

    async def _send(
        self, method: str, path: str, body: dict[str, str | int] | None
    ) -> httpx.Response:
        try:
            return await self._http_client.request(
                method,
                f"{self._base_url}{path}",
                json=body,
                auth=self._auth,
                timeout=self._settings.auth_provider_timeout_seconds,
            )
        except httpx.HTTPError as error:
            raise AuthProviderError(f"no answer from Stytch: {type(error).__name__}") from error

    @staticmethod
    def _raise_for_error(
        response: httpx.Response,
        expected_errors: frozenset[str],
        expected_error_class: type[AuthProviderError],
    ) -> None:
        if response.is_success:
            return
        error_type = _error_type(response)
        if error_type in expected_errors:
            raise expected_error_class(error_type)
        if response.status_code == _HTTP_TOO_MANY_REQUESTS:
            raise RateLimitedError(error_type or "too_many_requests")
        logger.warning(
            "auth_provider_request_failed",
            extra={"status_code": response.status_code, "error_type": error_type},
        )
        raise AuthProviderError(
            f"Stytch refused the request with HTTP {response.status_code} {error_type}".rstrip()
        )


def _error_type(response: httpx.Response) -> str:
    if response.is_success:
        return ""
    try:
        return _ErrorBody.model_validate_json(response.content).error_type
    except ValidationError:
        return ""


def _parse[AnswerT: BaseModel](answer_type: type[AnswerT], response: httpx.Response) -> AnswerT:
    try:
        return answer_type.model_validate_json(response.content)
    except ValidationError as error:
        raise AuthProviderError("Stytch's answer has an unexpected shape") from error


def _verified(answer: _SessionAnswer) -> VerifiedSession:
    email = next((entry.email for entry in answer.user.emails if entry.verified), None)
    if email is None:
        raise AuthProviderError("the Stytch user has no verified email")
    return VerifiedSession(
        session_id=answer.session.session_id,
        provider_user_id=answer.session.user_id,
        email=email,
    )
