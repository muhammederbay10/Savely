"""The signup website from a browser's side, with the real database and Redis.

The auth provider is the in-memory fake and the job queue an in-memory stand-in.
The Instagram side runs through the real signed webhook and the signup gate, so
a whole signup is played here: email, code, pairing code, the claim on
Instagram, both confirmations, the link.

These tests need Postgres with PostGIS and pgvector, and Redis. See `tests/database.py`.
"""

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from datetime import timedelta

import pytest
from arq.connections import ArqRedis
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.webhooks import create_instagram_webhook_router
from app.auth.base import AuthProviderError, RateLimitedError
from app.auth.fakes import FAKE_EMAIL_CODE, FakeAuthProvider
from app.config.base import Settings
from app.db.models import (
    PairingRequest,
    PlatformAccount,
    ProviderAccountDeletion,
    ProviderDeletionReason,
    SavedItem,
    User,
    WebIdentity,
)
from app.ingestion.jobs import ANSWER_CHAT_MESSAGE_JOB, SEND_SIGNUP_REPLY_JOB
from app.ingestion.service import IngestionService
from app.ingestion.session_state import RedisIngestionState
from app.signup.cleanup import ProviderAccountDeletions
from app.signup.gate import SignupGate
from app.signup.replies import SignupAnswer, SignupReply, signup_payload
from app.signup.repository import record_claimed_handle
from app.signup.state import SignupState
from app.signup.website import SignupWebsite
from app.web.signup import CSRF_COOKIE, SESSION_COOKIE, create_signup_router
from tests.conftest import (
    TEST_PAIRING_MAX_CODES_PER_HOUR,
    TEST_SIGNUP_MAX_EMAIL_CODES_PER_HOUR,
    make_auth_settings,
)
from tests.db_factories import reel_saved_by
from tests.signup.support import (
    NOW,
    PLATFORM,
    add_linked_account,
    add_web_identity,
    new_sender,
)
from tests.webhooks import TEXT_QUESTION, RecordingJobQueue, body_of, fixture_json, signed_headers

BASE_URL = "https://testserver"
WEBHOOK_PATH = "/webhooks/instagram"
HANDLE = "synthetic.handle"
CODE_ON_PAGE = re.compile(r"LINK ([0-9A-Z]{4}-[0-9A-Z]{4})")
REQUEST_ID_ON_PAGE = re.compile(r'name="request_id" value="([0-9a-f-]{36})"')
CSRF_ON_PAGE = re.compile(r'name="csrf_token" value="([^"]+)"')
SECURITY_HEADERS = {
    "cache-control": "no-store",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "x-content-type-options": "nosniff",
}


class Browser:
    """One browser on the website: its cookies, and the CSRF token of the last page."""

    def __init__(self, client: AsyncClient) -> None:
        self.client = client
        self.csrf_token = ""

    async def open(self, path: str) -> Response:
        response = await self.client.get(path)
        self._remember_csrf(response)
        return response

    async def submit(self, path: str, **fields: str) -> Response:
        response = await self.client.post(
            path,
            data={"csrf_token": self.csrf_token, **fields},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        self._remember_csrf(response)
        return response

    def _remember_csrf(self, response: Response) -> None:
        match = CSRF_ON_PAGE.search(response.text)
        if match is not None:
            self.csrf_token = match.group(1)


class Signup:
    """The website and the webhook, on one database, Redis and job queue."""

    def __init__(
        self,
        app: FastAPI,
        provider: FakeAuthProvider,
        job_queue: RecordingJobQueue,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self.app = app
        self.provider = provider
        self.job_queue = job_queue
        self.session_factory = session_factory
        self.clients: list[AsyncClient] = []

    def browser(self) -> Browser:
        client = AsyncClient(transport=ASGITransport(app=self.app), base_url=BASE_URL)
        self.clients.append(client)
        return Browser(client)

    async def instagram_message(
        self, sender_id: str, text: str, payload: str | None = None
    ) -> None:
        body = fixture_json(TEXT_QUESTION)
        event = body["entry"][0]["messaging"][0]
        event["sender"]["id"] = sender_id
        event["timestamp"] = int(time.time() * 1000)
        event["message"] = {"mid": f"aWdfZAGFAKEMID{uuid.uuid4().hex}", "text": text}
        if payload is not None:
            event["message"]["quick_reply"] = {"payload": payload}
        raw = body_of(body)
        client = self.browser().client
        response = await client.post(WEBHOOK_PATH, content=raw, headers=signed_headers(raw))
        assert response.status_code == 200

    async def handle_looked_up(self, request_id: uuid.UUID, sender_id: str) -> None:
        # Stands in for the reply job, which looks the username up on Meta.
        async with self.session_factory.begin() as session:
            request = await session.get_one(PairingRequest, request_id)
            assert await record_claimed_handle(
                session, request_id, PLATFORM, sender_id, HANDLE, request.created_at
            )

    def replies(self) -> list[str]:
        return [job.arguments["reply"] for job in self.job_queue.named(SEND_SIGNUP_REPLY_JOB)]


@pytest.fixture
async def signup(
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    ingestion_redis: ArqRedis,
    ingestion_state: RedisIngestionState,
) -> AsyncIterator[Signup]:
    provider = FakeAuthProvider()
    job_queue = RecordingJobQueue()
    auth_settings = make_auth_settings()
    state = SignupState(ingestion_redis)
    ingestion = IngestionService(
        session_factory,
        job_queue,
        ingestion_state,
        timedelta(seconds=settings.collection_hint_window_seconds),
    )
    gate = SignupGate(
        session_factory, state, job_queue, auth_settings, provider.name, required=True
    )
    deletions = ProviderAccountDeletions(
        session_factory,
        provider,
        request_retention=timedelta(minutes=auth_settings.web_session_minutes),
    )
    website = SignupWebsite(session_factory, state, job_queue, provider, deletions, auth_settings)
    app = FastAPI()
    app.include_router(create_instagram_webhook_router(settings, ingestion, gate))
    app.include_router(create_signup_router(website, auth_settings))
    signup = Signup(app, provider, job_queue, session_factory)
    yield signup
    for client in signup.clients:
        await client.aclose()


def new_email() -> str:
    return f"synthetic.{uuid.uuid4().hex[:8]}@example.test"


async def sign_in(browser: Browser, email: str) -> None:
    await browser.open("/signup")
    sent = await browser.submit("/signup/email", email=email)
    assert sent.status_code == 303 and sent.headers["location"] == "/signup/code"
    await browser.open("/signup/code")
    signed_in = await browser.submit("/signup/code", code=FAKE_EMAIL_CODE)
    assert signed_in.status_code == 303 and signed_in.headers["location"] == "/signup/pair"


async def get_code(browser: Browser) -> str:
    await browser.open("/signup/pair")
    page = await browser.submit("/signup/pair")
    assert page.status_code == 200
    match = CODE_ON_PAGE.search(page.text)
    assert match is not None
    return match.group(1)


async def claimed_request_id(signup: Signup, browser: Browser, sender_id: str) -> uuid.UUID:
    code = await get_code(browser)
    await signup.instagram_message(sender_id, f"LINK {code}")
    async with signup.session_factory() as session:
        statement = select(PairingRequest.id).where(
            PairingRequest.claimed_platform_user_id == sender_id
        )
        request_id = (await session.execute(statement)).scalar_one()
    await signup.handle_looked_up(request_id, sender_id)
    return request_id


async def linked_identity(signup: Signup, sender_id: str) -> WebIdentity | None:
    async with signup.session_factory() as session:
        statement = (
            select(WebIdentity)
            .join(PlatformAccount, PlatformAccount.user_id == WebIdentity.user_id)
            .where(PlatformAccount.platform_user_id == sender_id)
        )
        return (await session.execute(statement)).scalar_one_or_none()


# --- A whole signup ------------------------------------------------------------


async def test_a_new_user_signs_up_confirming_on_the_website_first(signup: Signup) -> None:
    browser = signup.browser()
    sender_id = new_sender()
    await sign_in(browser, new_email())

    request_id = await claimed_request_id(signup, browser, sender_id)
    page = await browser.open("/signup/pair")
    assert f"You're linking @{HANDLE}" in page.text
    assert REQUEST_ID_ON_PAGE.search(page.text) is not None
    confirmed = await browser.submit("/signup/confirm", request_id=str(request_id))
    waiting = await browser.open(confirmed.headers["location"])
    assert "tap" in waiting.text and "Yes, link" in waiting.text
    assert await linked_identity(signup, sender_id) is None

    payload = signup_payload(SignupAnswer.YES, request_id)
    await signup.instagram_message(sender_id, "Yes, link", payload=payload)

    done = await browser.open("/signup/pair")
    assert "You're all set" in done.text
    assert await linked_identity(signup, sender_id) is not None
    assert signup.replies() == [SignupReply.CONFIRM_LINK, SignupReply.LINKED]


async def test_confirming_on_instagram_first_links_on_the_website_and_tells_the_sender(
    signup: Signup,
) -> None:
    browser = signup.browser()
    sender_id = new_sender()
    await sign_in(browser, new_email())
    request_id = await claimed_request_id(signup, browser, sender_id)

    payload = signup_payload(SignupAnswer.YES, request_id)
    await signup.instagram_message(sender_id, "Yes, link", payload=payload)
    await browser.open("/signup/pair")
    await browser.submit("/signup/confirm", request_id=str(request_id))
    await browser.submit("/signup/confirm", request_id=str(request_id))

    assert await linked_identity(signup, sender_id) is not None
    assert signup.replies() == [
        SignupReply.CONFIRM_LINK,
        SignupReply.CONFIRMED_ON_INSTAGRAM,
        SignupReply.LINKED,
    ]
    (linked_job,) = [
        job
        for job in signup.job_queue.named(SEND_SIGNUP_REPLY_JOB)
        if job.arguments["reply"] == SignupReply.LINKED
    ]
    assert linked_job.arguments["sender_id"] == sender_id


async def test_a_linked_sender_now_passes_the_gate(signup: Signup) -> None:
    browser = signup.browser()
    sender_id = new_sender()
    await sign_in(browser, new_email())
    request_id = await claimed_request_id(signup, browser, sender_id)
    await browser.open("/signup/pair")
    await browser.submit("/signup/confirm", request_id=str(request_id))
    await signup.instagram_message(
        sender_id, "Yes, link", payload=signup_payload(SignupAnswer.YES, request_id)
    )
    replies_before = len(signup.replies())

    await signup.instagram_message(sender_id, "which cafés did I save?")

    assert len(signup.replies()) == replies_before


async def test_an_existing_user_links_an_email_and_keeps_their_account_and_saves(
    signup: Signup,
) -> None:
    sender_id = new_sender()
    async with signup.session_factory.begin() as session:
        user_id = await add_linked_account(session, sender_id)
        item = reel_saved_by(await session.get_one(User, user_id))
        session.add(item)
    await signup.instagram_message(sender_id, "which cafés did I save?")
    assert signup.replies() == []
    browser = signup.browser()
    await sign_in(browser, new_email())

    request_id = await claimed_request_id(signup, browser, sender_id)
    await browser.open("/signup/pair")
    await browser.submit("/signup/confirm", request_id=str(request_id))
    await signup.instagram_message(
        sender_id, "Yes, link", payload=signup_payload(SignupAnswer.YES, request_id)
    )
    await signup.instagram_message(sender_id, "and which restaurants?")

    identity = await linked_identity(signup, sender_id)
    assert identity is not None and identity.user_id == user_id
    async with signup.session_factory() as session:
        assert await session.get(SavedItem, item.id) is not None
        accounts = select(PlatformAccount).where(PlatformAccount.platform_user_id == sender_id)
        assert len((await session.execute(accounts)).all()) == 1
    assert signup.replies() == [SignupReply.CONFIRM_LINK, SignupReply.LINKED]
    assert len(signup.job_queue.named(ANSWER_CHAT_MESSAGE_JOB)) == 2


# --- What the website refuses ---------------------------------------------------


async def test_cancel_on_the_website_stops_the_link(signup: Signup) -> None:
    browser = signup.browser()
    sender_id = new_sender()
    await sign_in(browser, new_email())
    request_id = await claimed_request_id(signup, browser, sender_id)
    await browser.open("/signup/pair")

    cancelled = await browser.submit("/signup/cancel", request_id=str(request_id))
    page = await browser.open(cancelled.headers["location"])
    await signup.instagram_message(
        sender_id, "Yes, link", payload=signup_payload(SignupAnswer.YES, request_id)
    )

    assert "Cancelled. Nothing was linked." in page.text
    assert await linked_identity(signup, sender_id) is None
    assert signup.replies()[-1] == SignupReply.NOT_OPEN


async def test_another_browser_cannot_confirm_someone_elses_request(signup: Signup) -> None:
    owner = signup.browser()
    sender_id = new_sender()
    await sign_in(owner, new_email())
    request_id = await claimed_request_id(signup, owner, sender_id)
    stranger = signup.browser()
    await sign_in(stranger, new_email())
    await stranger.open("/signup/pair")

    response = await stranger.submit("/signup/confirm", request_id=str(request_id))

    assert response.headers["location"] == "/signup/pair?notice=not_open"
    async with signup.session_factory() as session:
        request = await session.get_one(PairingRequest, request_id)
    assert request.web_confirmed_at is None


async def test_a_form_without_the_csrf_token_changes_nothing(signup: Signup) -> None:
    browser = signup.browser()
    await browser.open("/signup")
    browser.csrf_token = "forged"

    response = await browser.submit("/signup/email", email=new_email())

    assert response.status_code == 403
    assert signup.provider.sent_emails == []


async def test_a_wrong_email_code_shows_the_form_again(signup: Signup) -> None:
    browser = signup.browser()
    await browser.open("/signup")
    await browser.submit("/signup/email", email=new_email())
    await browser.open("/signup/code")

    response = await browser.submit("/signup/code", code="999999")

    assert response.status_code == 400
    assert "That code didn" in response.text
    assert SESSION_COOKIE not in browser.client.cookies


@pytest.mark.parametrize("email", ["not-an-email", "x" * 250 + "@example.test"])
async def test_an_unusable_email_is_refused_without_calling_the_provider(
    signup: Signup, email: str
) -> None:
    browser = signup.browser()
    await browser.open("/signup")

    response = await browser.submit("/signup/email", email=email)

    assert response.status_code == 400
    assert signup.provider.sent_emails == []


@pytest.mark.parametrize("path", ["/signup/pair", "/signup/code"])
async def test_pages_after_sign_in_send_a_stranger_back_to_the_start(
    signup: Signup, path: str
) -> None:
    response = await signup.browser().open(path)

    assert (response.status_code, response.headers["location"]) == (303, "/signup")


async def test_a_signed_in_browser_skips_the_email_page(signup: Signup) -> None:
    browser = signup.browser()
    await sign_in(browser, new_email())

    response = await browser.open("/signup")

    assert response.headers["location"] == "/signup/pair"


async def test_codes_past_the_hourly_limit_are_refused(signup: Signup) -> None:
    browser = signup.browser()
    await sign_in(browser, new_email())
    for _ in range(TEST_PAIRING_MAX_CODES_PER_HOUR):
        await get_code(browser)

    refused = await browser.submit("/signup/pair")
    page = await browser.open(refused.headers["location"])

    assert CODE_ON_PAGE.search(page.text) is None
    assert "too many codes" in page.text


async def test_an_email_that_is_already_linked_gets_no_code(signup: Signup) -> None:
    email = new_email()
    sent = await signup.provider.send_email_code(email)
    async with signup.session_factory.begin() as session:
        user_id = await add_linked_account(session, new_sender())
        await add_web_identity(
            session, user_id, sent.provider_user_id, provider=signup.provider.name
        )
    browser = signup.browser()
    await sign_in(browser, email)

    page = await browser.open("/signup/pair")
    refused = await browser.submit("/signup/pair")

    assert "This email is already linked" in page.text
    assert CODE_ON_PAGE.search(refused.text) is None


async def test_signing_out_ends_the_session(signup: Signup) -> None:
    browser = signup.browser()
    await sign_in(browser, new_email())
    await browser.open("/signup/pair")

    signed_out = await browser.submit("/signup/sign-out")
    after = await browser.open("/signup/pair")

    assert signed_out.headers["location"] == "/signup"
    assert after.headers["location"] == "/signup"


@pytest.mark.parametrize(
    ("error", "status_code"),
    [(RateLimitedError("too_many_requests"), 429), (AuthProviderError("down"), 503)],
)
async def test_a_provider_failure_shows_an_error_page(
    signup: Signup, error: AuthProviderError, status_code: int
) -> None:
    browser = signup.browser()
    await browser.open("/signup")
    signup.provider.fail_next["send_email_code"] = error

    response = await browser.submit("/signup/email", email=new_email())

    assert response.status_code == status_code
    assert "Start again" in response.text


async def erasure_waits_at_the_provider(signup: Signup, email: str) -> str:
    provider_user_id = (await signup.provider.send_email_code(email)).provider_user_id
    async with signup.session_factory.begin() as session:
        # The website may have recorded the account as never linked already.
        await session.merge(
            ProviderAccountDeletion(
                provider=signup.provider.name,
                provider_user_id=provider_user_id,
                reason=ProviderDeletionReason.ERASED,
                delete_after=NOW,
            )
        )
    return provider_user_id


async def test_an_email_whose_deletion_waits_signs_up_with_a_new_account(signup: Signup) -> None:
    email = new_email()
    erased = await erasure_waits_at_the_provider(signup, email)
    browser = signup.browser()

    await sign_in(browser, email)

    assert signup.provider.deleted_users == [erased]
    assert (await signup.provider.send_email_code(email)).provider_user_id != erased


async def test_an_email_whose_deletion_still_fails_is_asked_to_come_back_later(
    signup: Signup,
) -> None:
    email = new_email()
    await erasure_waits_at_the_provider(signup, email)
    signup.provider.fail_next["delete_user"] = AuthProviderError("synthetic outage")
    browser = signup.browser()
    await browser.open("/signup")

    response = await browser.submit("/signup/email", email=email)

    assert response.status_code == 503
    assert "still removing your earlier Savely sign-in" in response.text


async def test_opening_a_page_of_an_erased_account_signs_out_and_deletes_nothing(
    signup: Signup,
) -> None:
    email = new_email()
    browser = signup.browser()
    await sign_in(browser, email)
    await erasure_waits_at_the_provider(signup, email)

    page = await browser.open("/signup/pair")
    start = await browser.open("/signup")

    assert page.status_code == 303 and page.headers["location"] == "/signup"
    assert start.status_code == 200 and "Send me a code" in start.text
    assert signup.provider.deleted_users == []


async def test_a_form_of_an_erased_account_finishes_its_deletion_and_is_refused(
    signup: Signup,
) -> None:
    email = new_email()
    browser = signup.browser()
    await sign_in(browser, email)
    page = await browser.open("/signup/pair")
    erased = await erasure_waits_at_the_provider(signup, email)

    response = await browser.submit("/signup/pair")

    assert page.status_code == 200
    assert response.status_code == 303 and response.headers["location"] == "/signup"
    assert signup.provider.deleted_users == [erased]


async def test_a_form_that_is_too_large_is_refused_unread(signup: Signup) -> None:
    browser = signup.browser()
    await browser.open("/signup")

    response = await browser.submit("/signup/email", email="x" * 5000)

    assert response.status_code == 413
    assert signup.provider.sent_emails == []


async def test_a_form_that_is_not_urlencoded_is_refused(signup: Signup) -> None:
    browser = signup.browser()
    await browser.open("/signup")

    response = await browser.client.post("/signup/email", json={"email": new_email()})

    assert response.status_code == 400


# --- Cookies, headers and logs --------------------------------------------------


async def test_every_page_and_redirect_is_sent_with_the_security_headers(signup: Signup) -> None:
    browser = signup.browser()
    page = await browser.open("/signup")
    redirect = await browser.open("/signup/pair")

    for response in (page, redirect):
        for name, value in SECURITY_HEADERS.items():
            assert response.headers[name] == value
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


async def test_cookies_are_secure_http_only_same_site_and_kept_to_the_website(
    signup: Signup,
) -> None:
    browser = signup.browser()
    first = await browser.open("/signup")
    await browser.submit("/signup/email", email=new_email())
    await browser.open("/signup/code")
    signed_in = await browser.submit("/signup/code", code=FAKE_EMAIL_CODE)

    for set_cookie in [first.headers["set-cookie"], *signed_in.headers.get_list("set-cookie")]:
        assert "HttpOnly" in set_cookie
        assert "Secure" in set_cookie
        assert "SameSite=lax" in set_cookie
        assert "Path=/signup" in set_cookie
    assert CSRF_COOKIE in first.headers["set-cookie"]


async def test_the_pairing_code_is_only_in_the_page_body(signup: Signup) -> None:
    browser = signup.browser()
    await sign_in(browser, new_email())
    await browser.open("/signup/pair")

    page = await browser.submit("/signup/pair")

    match = CODE_ON_PAGE.search(page.text)
    assert match is not None
    code = match.group(1)
    assert code not in str(page.url)
    assert all(code not in value for value in page.headers.values())
    assert all(code.replace("-", "") not in value for value in browser.client.cookies.values())
    assert "https://ig.me/m/savely.test.bot" in page.text


async def test_no_email_code_or_token_is_logged(
    signup: Signup, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    browser = signup.browser()
    email = new_email()
    sender_id = new_sender()
    await sign_in(browser, email)
    code = await get_code(browser)
    await signup.instagram_message(sender_id, f"LINK {code}")

    token = browser.client.cookies[SESSION_COOKIE]
    logged = "\n".join(f"{record.getMessage()} {record.__dict__}" for record in caplog.records)
    for secret in (email, code, code.replace("-", ""), token, FAKE_EMAIL_CODE, sender_id):
        assert secret not in logged


async def test_an_address_past_its_hourly_codes_gets_too_many_attempts(signup: Signup) -> None:
    browser = signup.browser()
    email = new_email()
    await browser.open("/signup")
    for _ in range(TEST_SIGNUP_MAX_EMAIL_CODES_PER_HOUR):
        await browser.submit("/signup/email", email=email)
        await browser.open("/signup")

    response = await browser.submit("/signup/email", email=email)

    assert response.status_code == 429
    assert "Too many attempts" in response.text
    assert signup.provider.sent_emails == [email] * TEST_SIGNUP_MAX_EMAIL_CODES_PER_HOUR


async def test_the_email_page_explains_what_savely_is_before_asking_for_an_email(
    signup: Signup,
) -> None:
    page = await signup.browser().open("/signup")

    assert page.status_code == 200
    explanation = page.text.index("Savely keeps track of the posts and reels you save")
    assert explanation < page.text.index('name="email"')
    assert "never ask for your Instagram password" in page.text
