"""Settings of signup and account linking (decision record 0023)."""

from functools import lru_cache
from typing import Annotated, Final

from pydantic import Field, HttpUrl, StringConstraints, UrlConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

# A pairing code shorter than this is too easy to guess within its lifetime, even
# with the per-sender limit; a longer one is tedious to type on a phone.
MIN_PAIRING_CODE_LENGTH: Final = 6
MAX_PAIRING_CODE_LENGTH: Final = 16
# Stytch's limits for `session_duration_minutes`: 5 minutes to 366 days.
MIN_WEB_SESSION_MINUTES: Final = 5
MAX_WEB_SESSION_MINUTES: Final = 527040
# A signup form holds a few short fields; a larger body is refused unread.
MAX_SIGNUP_FORM_BYTES: Final = 4096
# The website's "Open Instagram chat" link: this, then the bot's username.
INSTAGRAM_CHAT_LINK_BASE: Final = "https://ig.me/m/"
# Instagram usernames: letters, digits, periods and underscores, at most 30.
InstagramUsername = Annotated[
    str, StringConstraints(strip_whitespace=True, pattern=r"^[A-Za-z0-9._]{1,30}$")
]


class AuthSettings(BaseSettings):
    """Configuration of the signup gate and of pairing an Instagram account with an email.

    Read by the API (the gate in the webhook and the signup website) and by the
    chat worker (the signup replies), only while `SIGNUP_MODE` is not `off`.
    Like the other settings groups, values come from environment variables
    with `.env` as a fallback, no field has a default, and a validation error
    names the field but never repeats its value.

    Attributes:
        signup_base_url: The public address of the signup website, sent in the
            invitation (`SIGNUP_BASE_URL`). The same for every sender: it
            carries no token.
        pairing_code_length: How many characters a pairing code has, without
            the dash shown in the middle (`PAIRING_CODE_LENGTH`).
        pairing_code_ttl_seconds: How long a pairing code, and its request, can
            be used after it was created (`PAIRING_CODE_TTL_SECONDS`).
        pairing_max_failed_claims_per_hour: How many wrong codes one sender may
            send within an hour before every further code is refused unread
            (`PAIRING_MAX_FAILED_CLAIMS_PER_HOUR`).
        signup_reminder_interval_seconds: The least time between two signup
            invitations to the same sender (`SIGNUP_REMINDER_INTERVAL_SECONDS`).
            Messages in between get no reply.
        pairing_max_codes_per_hour: How many pairing codes one verified email
            may get within an hour (`PAIRING_MAX_CODES_PER_HOUR`).
        web_session_minutes: How long the website's sign-in lasts after the
            email code is accepted (`WEB_SESSION_MINUTES`), within the auth
            provider's limits of 5 minutes to 366 days.
        signup_status_refresh_seconds: How often a waiting page of the website
            reloads itself to show the latest state (`SIGNUP_STATUS_REFRESH_SECONDS`).
        instagram_bot_username: The bot's Instagram username, without "@", for
            the website's "Open Instagram chat" link (`INSTAGRAM_BOT_USERNAME`).
        signup_max_email_codes_per_hour: How many sign-in codes may be emailed
            to one address within an hour (`SIGNUP_MAX_EMAIL_CODES_PER_HOUR`).
        signup_max_email_codes_total_per_hour: How many sign-in codes the
            website may email in all within an hour, a ceiling on what a flood
            of addresses can cost at the provider
            (`SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR`).
        unlinked_web_account_ttl_seconds: How long an auth provider account
            that never finished a link is kept, counted from its last email
            code or pairing request (`UNLINKED_WEB_ACCOUNT_TTL_SECONDS`).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # Users open it in their browser, so plain HTTP is refused.
    signup_base_url: Annotated[HttpUrl, UrlConstraints(allowed_schemes=["https"])]
    pairing_code_length: int = Field(ge=MIN_PAIRING_CODE_LENGTH, le=MAX_PAIRING_CODE_LENGTH)
    pairing_code_ttl_seconds: int = Field(gt=0)
    pairing_max_failed_claims_per_hour: int = Field(ge=1)
    signup_reminder_interval_seconds: int = Field(gt=0)
    pairing_max_codes_per_hour: int = Field(ge=1)
    web_session_minutes: int = Field(ge=MIN_WEB_SESSION_MINUTES, le=MAX_WEB_SESSION_MINUTES)
    signup_status_refresh_seconds: int = Field(gt=0)
    instagram_bot_username: InstagramUsername
    signup_max_email_codes_per_hour: int = Field(ge=1)
    signup_max_email_codes_total_per_hour: int = Field(ge=1)
    unlinked_web_account_ttl_seconds: int = Field(gt=0)


@lru_cache
def get_auth_settings() -> AuthSettings:
    """Return the process-wide signup settings, read once from the environment.

    Returns:
        The cached `AuthSettings` instance.

    Raises:
        pydantic.ValidationError: If a required variable is missing or invalid.
    """
    return AuthSettings()
