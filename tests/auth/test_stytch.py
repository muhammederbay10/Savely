"""The Stytch client: the requests it sends and how it reads Stytch's answers."""

import base64
import json
from pathlib import Path

import httpx
import pytest
from pydantic import HttpUrl, SecretStr

from app.auth.base import (
    AuthProviderError,
    InvalidCodeError,
    InvalidEmailError,
    RateLimitedError,
    SessionInvalidError,
)
from app.auth.stytch import StytchAuthProvider
from app.config.auth_provider import AuthProviderSettings

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "stytch"
API_URL = "https://test.stytch.example"
PROJECT_ID = "project-test-synthetic"
SECRET = "synthetic-stytch-secret-6b2e"
EMAIL = "synthetic.user@example.test"
EMAIL_ID = "email-test-22222222-2222-4222-8222-222222222222"
USER_ID = "user-test-11111111-1111-4111-8111-111111111111"
SESSION_ID = "session-test-33333333-3333-4333-8333-333333333333"
SESSION_TOKEN = "synthetic-session-token-mZ9kQ2"
CODE = "123456"
EMAIL_CODE_MINUTES = 7


def fixture(name: str) -> bytes:
    return (FIXTURE_DIR / name).read_bytes()


def answer(status_code: int, name: str) -> httpx.Response:
    return httpx.Response(status_code, content=fixture(name))


def provider_with(handler: httpx.MockTransport) -> StytchAuthProvider:
    settings = AuthProviderSettings(
        _env_file=None,
        auth_provider_api_url=HttpUrl(API_URL),
        auth_provider_project_id=PROJECT_ID,
        auth_provider_secret=SecretStr(SECRET),
        auth_provider_timeout_seconds=5,
        email_code_minutes=EMAIL_CODE_MINUTES,
    )
    return StytchAuthProvider(httpx.AsyncClient(transport=handler), settings)


def provider_answering(
    *responses: httpx.Response,
) -> tuple[StytchAuthProvider, list[httpx.Request]]:
    requests: list[httpx.Request] = []
    pending = list(responses)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return pending.pop(0)

    return provider_with(httpx.MockTransport(respond)), requests


def basic_auth() -> str:
    return "Basic " + base64.b64encode(f"{PROJECT_ID}:{SECRET}".encode()).decode()


async def test_an_email_code_is_requested_with_basic_auth_and_the_configured_lifetime() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_email_code_sent.json"))

    sent = await provider.send_email_code(EMAIL)

    assert (sent.method_id, sent.provider_user_id) == (EMAIL_ID, USER_ID)
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == f"{API_URL}/v1/otps/email/login_or_create"
    assert request.headers["Authorization"] == basic_auth()
    assert json.loads(request.content) == {
        "email": EMAIL,
        "expiration_minutes": EMAIL_CODE_MINUTES,
    }


async def test_a_right_code_opens_a_session_of_the_asked_length() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_signed_in.json"))

    signed_in = await provider.sign_in_with_code(EMAIL_ID, CODE, 30)

    assert signed_in.session_token == SESSION_TOKEN
    assert signed_in.session.session_id == SESSION_ID
    assert signed_in.session.provider_user_id == USER_ID
    assert signed_in.session.email == EMAIL
    (request,) = requests
    assert str(request.url) == f"{API_URL}/v1/otps/authenticate"
    assert json.loads(request.content) == {
        "method_id": EMAIL_ID,
        "code": CODE,
        "session_duration_minutes": 30,
    }


async def test_a_session_is_checked_without_extending_it() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_session.json"))

    session = await provider.verify_session(SESSION_TOKEN)

    assert (session.session_id, session.provider_user_id) == (SESSION_ID, USER_ID)
    (request,) = requests
    assert str(request.url) == f"{API_URL}/v1/sessions/authenticate"
    assert json.loads(request.content) == {"session_token": SESSION_TOKEN}


async def test_a_session_is_revoked_by_its_token() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_revoked.json"))

    await provider.revoke_session(SESSION_TOKEN)

    (request,) = requests
    assert str(request.url) == f"{API_URL}/v1/sessions/revoke"
    assert json.loads(request.content) == {"session_token": SESSION_TOKEN}


async def test_revoking_a_session_that_already_ended_is_not_an_error() -> None:
    provider, _ = provider_answering(answer(404, "synthetic_error_session_not_found.json"))

    await provider.revoke_session(SESSION_TOKEN)


async def test_a_user_is_deleted_by_id_with_basic_auth() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_user_deleted.json"))

    await provider.delete_user(USER_ID)

    (request,) = requests
    assert request.method == "DELETE"
    assert str(request.url) == f"{API_URL}/v1/users/{USER_ID}"
    assert request.headers["authorization"] == basic_auth()
    assert request.content == b""


async def test_an_id_is_kept_inside_its_path_segment() -> None:
    provider, requests = provider_answering(answer(200, "synthetic_user_deleted.json"))

    await provider.delete_user("user/../v1/sessions?x=1")

    (request,) = requests
    assert request.url.raw_path == b"/v1/users/user%2F..%2Fv1%2Fsessions%3Fx%3D1"


async def test_deleting_a_user_stytch_no_longer_knows_is_not_an_error() -> None:
    provider, _ = provider_answering(answer(404, "synthetic_error_user_not_found.json"))

    await provider.delete_user(USER_ID)


@pytest.mark.parametrize(
    ("status_code", "name", "error_class"),
    [
        (429, "synthetic_error_too_many_requests.json", RateLimitedError),
        (401, "synthetic_error_unauthorized_credentials.json", AuthProviderError),
    ],
)
async def test_a_refused_deletion_raises_the_matching_error(
    status_code: int, name: str, error_class: type[AuthProviderError]
) -> None:
    provider, _ = provider_answering(answer(status_code, name))

    with pytest.raises(error_class):
        await provider.delete_user(USER_ID)


@pytest.mark.parametrize(
    ("status_code", "name", "error_class"),
    [
        (400, "synthetic_error_invalid_email.json", InvalidEmailError),
        (429, "synthetic_error_too_many_requests.json", RateLimitedError),
        (401, "synthetic_error_unauthorized_credentials.json", AuthProviderError),
    ],
)
async def test_a_refused_email_code_raises_the_matching_error(
    status_code: int, name: str, error_class: type[AuthProviderError]
) -> None:
    provider, _ = provider_answering(answer(status_code, name))

    with pytest.raises(error_class) as raised:
        await provider.send_email_code(EMAIL)
    assert EMAIL not in str(raised.value)


@pytest.mark.parametrize(
    ("status_code", "name", "error_class"),
    [
        (404, "synthetic_error_otp_code_not_found.json", InvalidCodeError),
        (401, "synthetic_error_unable_to_auth_otp_code.json", InvalidCodeError),
        (429, "synthetic_error_too_many_requests.json", RateLimitedError),
        (401, "synthetic_error_unauthorized_credentials.json", AuthProviderError),
    ],
)
async def test_a_refused_code_raises_the_matching_error(
    status_code: int, name: str, error_class: type[AuthProviderError]
) -> None:
    provider, _ = provider_answering(answer(status_code, name))

    with pytest.raises(error_class) as raised:
        await provider.sign_in_with_code(EMAIL_ID, CODE, 30)
    assert CODE not in str(raised.value)


async def test_an_unknown_session_is_invalid() -> None:
    provider, _ = provider_answering(answer(404, "synthetic_error_session_not_found.json"))

    with pytest.raises(SessionInvalidError):
        await provider.verify_session(SESSION_TOKEN)


async def test_credentials_stytch_refuses_are_not_mistaken_for_a_bad_session() -> None:
    provider, _ = provider_answering(answer(401, "synthetic_error_unauthorized_credentials.json"))

    with pytest.raises(AuthProviderError) as raised:
        await provider.verify_session(SESSION_TOKEN)
    assert not isinstance(raised.value, SessionInvalidError)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500),
        httpx.Response(503, content=b"<html>down</html>"),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"status_code": 200}),
    ],
)
async def test_a_failed_or_unreadable_answer_is_a_provider_error(response: httpx.Response) -> None:
    provider, _ = provider_answering(response)

    with pytest.raises(AuthProviderError) as raised:
        await provider.verify_session(SESSION_TOKEN)
    assert type(raised.value) is AuthProviderError
    assert SESSION_TOKEN not in str(raised.value)
    assert SECRET not in str(raised.value)


async def test_no_answer_is_a_provider_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("synthetic timeout", request=request)

    provider = provider_with(httpx.MockTransport(fail))

    with pytest.raises(AuthProviderError, match="ConnectTimeout"):
        await provider.send_email_code(EMAIL)


async def test_a_user_without_a_verified_email_is_refused() -> None:
    body = json.loads(fixture("synthetic_session.json"))
    body["user"]["emails"][0]["verified"] = False
    provider, _ = provider_answering(httpx.Response(200, json=body))

    with pytest.raises(AuthProviderError):
        await provider.verify_session(SESSION_TOKEN)


async def test_the_provider_is_named_stytch() -> None:
    provider, _ = provider_answering()

    assert provider.name == "stytch"
