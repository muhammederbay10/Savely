"""The signup website's pages, under `/signup` (decision record 0023, point 7).

| Page | What it does |
|---|---|
| `GET /signup` | Explains Savely, asks for an email; signed in: on to `/signup/pair` |
| `POST /signup/email` | Emails a code, then shows `/signup/code` |
| `GET, POST /signup/code` | Asks for the code, then signs the browser in |
| `GET /signup/pair` | Shows where the pairing is; reloads itself while it waits |
| `POST /signup/pair` | Shows a new pairing code, once |
| `POST /signup/confirm`, `/signup/cancel` | Answer "You're linking @handle" |
| `POST /signup/sign-out` | Ends the session, to start again with another email |

Opening a page changes nothing in Savely or at the auth provider; it only
checks the session. Only posting a form changes something, and every form
carries a CSRF token. Three cookies, all `Secure`, `HttpOnly`, `SameSite=Lax`
and limited to `/signup`: the CSRF token, the provider's id of the email
between the two sign-in steps, and the provider's session token. The pairing
code is shown once and is never in a URL or a cookie. Every page is sent
`no-store`, `no-referrer` and may not be framed.

The work is done by `app.signup.website.SignupWebsite`; this module only turns
it into pages. No email, code or token is logged.
"""

import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from typing import Final

from fastapi import APIRouter, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from app.auth.base import (
    AuthProviderError,
    InvalidCodeError,
    InvalidEmailError,
    RateLimitedError,
    SessionInvalidError,
    VerifiedSession,
)
from app.config.auth import INSTAGRAM_CHAT_LINK_BASE, AuthSettings
from app.config.base import SECONDS_PER_MINUTE
from app.signup.web_repository import WebAnswer
from app.signup.website import (
    AccountDeletionPendingError,
    CodeRefusal,
    IssuedCode,
    PageState,
    SignupWebsite,
)
from app.web.forms import FormError, FormTooLargeError, csrf_matches, new_csrf_token, read_form

logger = logging.getLogger(__name__)

SIGNUP_PATH: Final = "/signup"
CSRF_COOKIE: Final = "savely_signup_csrf"
EMAIL_COOKIE: Final = "savely_signup_email"
SESSION_COOKIE: Final = "savely_signup_session"
# The longest email address SMTP allows.
MAX_EMAIL_LENGTH: Final = 254
MAX_EMAIL_CODE_LENGTH: Final = 20
_SECURITY_HEADERS: Final = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; "
        "frame-ancestors 'none'; base-uri 'none'"
    ),
}
# Fixed notices a redirect may name in `?notice=`; anything else is ignored.
_NOTICES: Final = {
    "cancelled": "Cancelled. Nothing was linked.",
    "already_linked": "That Instagram account or this email is already linked. Nothing changed.",
    "not_open": "That request is no longer open.",
    "too_many_codes": "You asked for too many codes. Please wait an hour, then try again.",
}
_NOTICE_OF_ANSWER: Final = {
    WebAnswer.CANCELLED: "cancelled",
    WebAnswer.ALREADY_LINKED: "already_linked",
    WebAnswer.NOT_OPEN: "not_open",
}

_INVALID_EMAIL: Final = "Please enter a valid email address."
_INVALID_CODE: Final = "That code didn't work. Check the latest email from us and try again."
# The pages that wait for something done on Instagram reload themselves.
_WAITING_STATES: Final = frozenset(
    {PageState.WAITING_FOR_CLAIM, PageState.NEEDS_HANDLE, PageState.WAITING_FOR_INSTAGRAM}
)

_templates = Environment(
    loader=PackageLoader("app.web", "templates"),
    autoescape=select_autoescape(default=True),
    undefined=StrictUndefined,
)

SignedInHandler = Callable[[VerifiedSession], Awaitable[Response]]
Answer = Callable[[VerifiedSession, uuid.UUID], Awaitable[WebAnswer]]
# `SignupWebsite.verify` for showing a page, `verify_for_change` before a form's change.
Verify = Callable[[str], Awaitable[VerifiedSession]]


def create_signup_router(website: SignupWebsite, settings: AuthSettings) -> APIRouter:
    """Build the signup website's routes.

    Args:
        website: Does the work behind the pages.
        settings: The bot's username, the session's length and the refresh interval.

    Returns:
        A router with every page under `/signup`.
    """
    router = APIRouter(prefix=SIGNUP_PATH)
    pages = _Pages(settings)

    @router.get("", response_class=HTMLResponse)
    async def email_page(request: Request) -> Response:
        """Ask for an email, or go on to the pairing for a signed-in browser."""
        token = request.cookies.get(SESSION_COOKIE)
        if token is not None and await _session_is_valid(website, token):
            return _redirect(f"{SIGNUP_PATH}/pair")
        return pages.render(request, "email.html")

    @router.post("/email", response_class=HTMLResponse)
    async def send_email_code(request: Request) -> Response:
        """Email a sign-in code to the address in the form."""
        form = await _read_checked_form(request, pages)
        if isinstance(form, Response):
            return form
        email = form.get("email", "").strip()
        if "@" not in email or len(email) > MAX_EMAIL_LENGTH:
            return pages.render(
                request, "email.html", status.HTTP_400_BAD_REQUEST, error=_INVALID_EMAIL
            )
        try:
            sent = await website.send_email_code(email)
        except InvalidEmailError:
            return pages.render(
                request, "email.html", status.HTTP_400_BAD_REQUEST, error=_INVALID_EMAIL
            )
        except AuthProviderError as error:
            return pages.provider_failed(request, error)
        response = _redirect(f"{SIGNUP_PATH}/code")
        _set_cookie(response, EMAIL_COOKIE, sent.method_id)
        return response

    @router.get("/code", response_class=HTMLResponse)
    async def code_page(request: Request) -> Response:
        """Ask for the emailed code."""
        if EMAIL_COOKIE not in request.cookies:
            return _redirect(SIGNUP_PATH)
        return pages.render(request, "code.html")

    @router.post("/code", response_class=HTMLResponse)
    async def sign_in(request: Request) -> Response:
        """Check the emailed code and sign the browser in."""
        form = await _read_checked_form(request, pages)
        if isinstance(form, Response):
            return form
        method_id = request.cookies.get(EMAIL_COOKIE)
        if method_id is None:
            return _redirect(SIGNUP_PATH)
        code = "".join(form.get("code", "").split())
        if not code or len(code) > MAX_EMAIL_CODE_LENGTH:
            return pages.render(
                request, "code.html", status.HTTP_400_BAD_REQUEST, error=_INVALID_CODE
            )
        try:
            signed_in = await website.sign_in(method_id, code)
        except InvalidCodeError:
            return pages.render(
                request, "code.html", status.HTTP_400_BAD_REQUEST, error=_INVALID_CODE
            )
        except AuthProviderError as error:
            return pages.provider_failed(request, error)
        logger.info("signup_signed_in")
        response = _redirect(f"{SIGNUP_PATH}/pair")
        response.delete_cookie(EMAIL_COOKIE, path=SIGNUP_PATH, secure=True, httponly=True)
        _set_cookie(
            response,
            SESSION_COOKIE,
            signed_in.session_token,
            max_age=settings.web_session_minutes * SECONDS_PER_MINUTE,
        )
        return response

    @router.get("/pair", response_class=HTMLResponse)
    async def pairing_page(request: Request) -> Response:
        """Show where the pairing is."""

        async def show(verified: VerifiedSession) -> Response:
            page = await website.status(verified)
            notice = _NOTICES.get(request.query_params.get("notice", ""))
            return pages.status(request, page.state, page.request_id, page.handle, notice)

        return await _signed_in(request, website.verify, pages, show)

    @router.post("/pair", response_class=HTMLResponse)
    async def issue_code(request: Request) -> Response:
        """Show a new pairing code."""
        form = await _read_checked_form(request, pages)
        if isinstance(form, Response):
            return form

        async def issue(verified: VerifiedSession) -> Response:
            issued = await website.issue_code(verified)
            if isinstance(issued, IssuedCode):
                return pages.pairing_code(request, issued)
            if issued is CodeRefusal.TOO_MANY_CODES:
                return _redirect(f"{SIGNUP_PATH}/pair?notice=too_many_codes")
            return _redirect(f"{SIGNUP_PATH}/pair")

        return await _signed_in(request, website.verify_for_change, pages, issue)

    @router.post("/confirm", response_class=HTMLResponse)
    async def confirm(request: Request) -> Response:
        """Link the account the page showed, once Instagram confirms too."""
        return await _answer(request, website, pages, website.confirm)

    @router.post("/cancel", response_class=HTMLResponse)
    async def cancel(request: Request) -> Response:
        """Cancel the browser's request."""
        return await _answer(request, website, pages, website.cancel)

    @router.post("/sign-out", response_class=HTMLResponse)
    async def sign_out(request: Request) -> Response:
        """End the session, so the browser can start again with another email."""
        form = await _read_checked_form(request, pages)
        if isinstance(form, Response):
            return form
        token = request.cookies.get(SESSION_COOKIE)
        if token is not None:
            try:
                await website.sign_out(token)
            except AuthProviderError as error:
                return pages.provider_failed(request, error)
        response = _redirect(SIGNUP_PATH)
        for cookie in (SESSION_COOKIE, EMAIL_COOKIE):
            response.delete_cookie(cookie, path=SIGNUP_PATH, secure=True, httponly=True)
        return response

    return router


class _Pages:
    """Renders the website's pages, with the CSRF cookie and the security headers."""

    def __init__(self, settings: AuthSettings) -> None:
        self._settings = settings
        self._chat_url = f"{INSTAGRAM_CHAT_LINK_BASE}{settings.instagram_bot_username}"

    def render(
        self,
        request: Request,
        template: str,
        status_code: int = status.HTTP_200_OK,
        *,
        signed_in: bool = False,
        refresh: bool = False,
        error: str | None = None,
        notice: str | None = None,
        **context: object,
    ) -> Response:
        csrf_token = request.cookies.get(CSRF_COOKIE) or new_csrf_token()
        html = _templates.get_template(template).render(
            csrf_token=csrf_token,
            signed_in=signed_in,
            refresh_seconds=self._settings.signup_status_refresh_seconds if refresh else None,
            error=error,
            notice=notice,
            bot_username=self._settings.instagram_bot_username,
            instagram_chat_url=self._chat_url,
            **context,
        )
        response = _secured(HTMLResponse(html, status_code=status_code))
        if request.cookies.get(CSRF_COOKIE) != csrf_token:
            _set_cookie(response, CSRF_COOKIE, csrf_token)
        return response

    def status(
        self,
        request: Request,
        state: PageState,
        request_id: uuid.UUID | None,
        handle: str | None,
        notice: str | None,
    ) -> Response:
        waiting = state in _WAITING_STATES
        return self.render(
            request,
            "status.html",
            signed_in=True,
            refresh=waiting,
            notice=notice,
            state=state.value,
            request_id="" if request_id is None else str(request_id),
            handle=handle or "",
        )

    def pairing_code(self, request: Request, issued: IssuedCode) -> Response:
        lifetime_minutes = math.ceil(issued.lifetime.total_seconds() / SECONDS_PER_MINUTE)
        return self.render(
            request,
            "pairing_code.html",
            signed_in=True,
            code=issued.code,
            lifetime_minutes=lifetime_minutes,
        )

    def error(self, request: Request, status_code: int, heading: str, message: str) -> Response:
        return self.render(request, "error.html", status_code, heading=heading, message=message)

    def provider_failed(self, request: Request, error: AuthProviderError) -> Response:
        if isinstance(error, AccountDeletionPendingError):
            logger.info("signup_account_deletion_pending")
            return self.error(
                request,
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Almost ready",
                "We're still removing your earlier Savely sign-in. "
                "Please try again in a few minutes.",
            )
        if isinstance(error, RateLimitedError):
            return self.error(
                request,
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Too many attempts",
                "Please wait a few minutes, then try again.",
            )
        logger.warning("signup_provider_failed", extra={"error": type(error).__name__})
        return self.error(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Something went wrong",
            "We couldn't reach our sign-in service. Please try again in a minute.",
        )


async def _read_checked_form(request: Request, pages: _Pages) -> dict[str, str] | Response:
    try:
        form = await read_form(request)
    except FormTooLargeError:
        return pages.error(
            request,
            status.HTTP_413_CONTENT_TOO_LARGE,
            "That was too much",
            "The form was too large. Please try again.",
        )
    except FormError:
        return pages.error(
            request,
            status.HTTP_400_BAD_REQUEST,
            "That didn't work",
            "The form could not be read. Please try again.",
        )
    if not csrf_matches(form, request.cookies.get(CSRF_COOKIE)):
        return pages.error(
            request,
            status.HTTP_403_FORBIDDEN,
            "This page has expired",
            "Please start again from the signup page.",
        )
    return form


async def _signed_in(
    request: Request, verify: Verify, pages: _Pages, handler: SignedInHandler
) -> Response:
    token = request.cookies.get(SESSION_COOKIE)
    if token is None:
        return _redirect(SIGNUP_PATH)
    try:
        verified = await verify(token)
    except SessionInvalidError:
        response = _redirect(SIGNUP_PATH)
        response.delete_cookie(SESSION_COOKIE, path=SIGNUP_PATH, secure=True, httponly=True)
        return response
    except AuthProviderError as error:
        return pages.provider_failed(request, error)
    return await handler(verified)


async def _answer(
    request: Request, website: SignupWebsite, pages: _Pages, answer: Answer
) -> Response:
    form = await _read_checked_form(request, pages)
    if isinstance(form, Response):
        return form
    try:
        request_id = uuid.UUID(form.get("request_id", ""))
    except ValueError:
        return _redirect(f"{SIGNUP_PATH}/pair")

    async def answer_request(verified: VerifiedSession) -> Response:
        outcome = await answer(verified, request_id)
        notice = _NOTICE_OF_ANSWER.get(outcome)
        query = "" if notice is None else f"?notice={notice}"
        return _redirect(f"{SIGNUP_PATH}/pair{query}")

    return await _signed_in(request, website.verify_for_change, pages, answer_request)


async def _session_is_valid(website: SignupWebsite, token: str) -> bool:
    try:
        await website.verify(token)
    except AuthProviderError:
        return False
    return True


def _redirect(path: str) -> Response:
    # 303 makes the browser follow a form's POST with a GET, so a reload posts nothing.
    return _secured(RedirectResponse(path, status_code=status.HTTP_303_SEE_OTHER))


def _secured(response: Response) -> Response:
    response.headers.update(_SECURITY_HEADERS)
    return response


def _set_cookie(response: Response, name: str, value: str, max_age: int | None = None) -> None:
    response.set_cookie(
        name,
        value,
        max_age=max_age,
        path=SIGNUP_PATH,
        secure=True,
        httponly=True,
        samesite="lax",
    )
