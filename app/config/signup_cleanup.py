"""Settings of the signup cleanup, which the chat worker runs (decision record 0023, point 10)."""

from functools import lru_cache
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config.base import SECONDS_PER_HOUR, SECONDS_PER_MINUTE


class SignupCleanupSettings(BaseSettings):
    """How often the signup cleanup runs, and how much it does per run.

    How long a never-linked account is kept is `AuthSettings.unlinked_web_account_ttl_seconds`,
    because the website records accounts too.

    Only the chat worker reads these. Values come from environment variables
    with `.env` as a fallback, no field has a default, and a validation error
    names the field but never repeats its value.

    Attributes:
        signup_cleanup_interval_seconds: How often the cleanup runs
            (`SIGNUP_CLEANUP_INTERVAL_SECONDS`). It runs as an arq cron, so the
            interval must divide a minute, or be whole minutes that divide an hour.
        signup_cleanup_batch_size: The most pairing requests, and the most
            provider accounts, one run handles (`SIGNUP_CLEANUP_BATCH_SIZE`);
            the next run takes the rest.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
    )

    signup_cleanup_interval_seconds: int = Field(gt=0)
    signup_cleanup_batch_size: int = Field(gt=0)

    @model_validator(mode="after")
    def _the_interval_fits_a_cron(self) -> Self:
        interval = self.signup_cleanup_interval_seconds
        fits_a_minute = interval < SECONDS_PER_MINUTE and SECONDS_PER_MINUTE % interval == 0
        fits_an_hour = interval % SECONDS_PER_MINUTE == 0 and SECONDS_PER_HOUR % interval == 0
        if not (fits_a_minute or fits_an_hour):
            raise ValueError(
                "signup_cleanup_interval_seconds must divide a minute, "
                "or be whole minutes that divide an hour"
            )
        return self


@lru_cache
def get_signup_cleanup_settings() -> SignupCleanupSettings:
    """Return the process-wide signup cleanup settings, read once from the environment.

    Returns:
        The cached `SignupCleanupSettings` instance.

    Raises:
        pydantic.ValidationError: If a required variable is missing or invalid.
    """
    return SignupCleanupSettings()
