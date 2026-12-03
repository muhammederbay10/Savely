"""Whether signup is on, and whether it is required (decision record 0023).

The API and the chat worker read this first. Only when signup is on do they
read the other signup settings (`AuthSettings`, `AuthProviderSettings`,
`SignupCleanupSettings`), so a deployment without signup needs none of them.
"""

from enum import StrEnum
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class SignupMode(StrEnum):
    """How signup works (`SIGNUP_MODE`)."""

    # No signup: no website, no gate, no auth provider; every sender is ingested as before.
    OFF = "off"
    # The website and `LINK` codes work, but a sender without an account is still ingested.
    OPEN = "open"
    # Only a finished signup creates an account; other senders get the signup link.
    REQUIRED = "required"


class SignupModeSettings(BaseSettings):
    """The signup switch, read by the API and the chat worker.

    Like the other settings groups, the value comes from an environment
    variable with `.env` as a fallback, has no default, and a validation error
    names the field but never repeats its value.

    Attributes:
        signup_mode: `off`, `open` or `required` (`SIGNUP_MODE`).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    signup_mode: SignupMode


@lru_cache
def get_signup_mode_settings() -> SignupModeSettings:
    """Return the process-wide signup switch, read once from the environment.

    Returns:
        The cached `SignupModeSettings` instance.

    Raises:
        pydantic.ValidationError: If `SIGNUP_MODE` is missing or invalid.
    """
    return SignupModeSettings()
