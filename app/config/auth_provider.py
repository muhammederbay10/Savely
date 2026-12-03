"""Settings of the auth provider's client in `app/auth/` (decision record 0023, point 4)."""

from functools import lru_cache
from typing import Annotated, Final

from pydantic import Field, HttpUrl, SecretStr, UrlConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config.base import NonEmptyText

# Stytch accepts an email code's lifetime between 1 and 10 minutes.
MIN_EMAIL_CODE_MINUTES: Final = 1
MAX_EMAIL_CODE_MINUTES: Final = 10


class AuthProviderSettings(BaseSettings):
    """Configuration of the Stytch client, which sends email codes and checks sessions.

    It is separate from `AuthSettings` because only the API and the chat
    worker call Stytch: the chat worker deletes Stytch users for "delete my
    data" and the signup cleanup. Values come from environment variables
    with `.env` as a fallback, no field has a default, and a validation error
    names the field but never repeats its value.

    Attributes:
        auth_provider_api_url: Stytch's API for the project's environment
            (`AUTH_PROVIDER_API_URL`): `https://test.stytch.com` for the test
            environment, `https://api.stytch.com` for the live one.
        auth_provider_project_id: The Stytch project's id for that environment
            (`AUTH_PROVIDER_PROJECT_ID`).
        auth_provider_secret: The project's secret for that environment
            (`AUTH_PROVIDER_SECRET`). It is sent in a header, never in a URL.
        auth_provider_timeout_seconds: Time limit of one request to Stytch
            (`AUTH_PROVIDER_TIMEOUT_SECONDS`).
        email_code_minutes: How long an emailed code can be used
            (`EMAIL_CODE_MINUTES`), within Stytch's limits of 1 to 10 minutes.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # The secret travels in a header of every request, so plain HTTP is refused.
    auth_provider_api_url: Annotated[HttpUrl, UrlConstraints(allowed_schemes=["https"])]
    auth_provider_project_id: NonEmptyText
    auth_provider_secret: SecretStr = Field(min_length=1)
    auth_provider_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    email_code_minutes: int = Field(ge=MIN_EMAIL_CODE_MINUTES, le=MAX_EMAIL_CODE_MINUTES)


@lru_cache
def get_auth_provider_settings() -> AuthProviderSettings:
    """Return the process-wide auth provider settings, read once from the environment.

    Returns:
        The cached `AuthProviderSettings` instance.

    Raises:
        pydantic.ValidationError: If a required variable is missing or invalid.
    """
    return AuthProviderSettings()
