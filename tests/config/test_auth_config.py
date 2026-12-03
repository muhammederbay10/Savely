import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.auth import AuthSettings

ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
AUTH_ENVIRONMENT = {
    "SIGNUP_BASE_URL": "https://signup.example.test/",
    "PAIRING_CODE_LENGTH": "8",
    "PAIRING_CODE_TTL_SECONDS": "600",
    "PAIRING_MAX_FAILED_CLAIMS_PER_HOUR": "5",
    "SIGNUP_REMINDER_INTERVAL_SECONDS": "3600",
    "PAIRING_MAX_CODES_PER_HOUR": "5",
    "WEB_SESSION_MINUTES": "30",
    "SIGNUP_STATUS_REFRESH_SECONDS": "5",
    "INSTAGRAM_BOT_USERNAME": "savely.test_bot",
    "SIGNUP_MAX_EMAIL_CODES_PER_HOUR": "5",
    "SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR": "200",
    "UNLINKED_WEB_ACCOUNT_TTL_SECONDS": "604800",
}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in AUTH_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def load_from_environment_only() -> AuthSettings:
    return AuthSettings(_env_file=None)


def test_auth_settings_are_read_from_environment_variables(
    environment: pytest.MonkeyPatch,
) -> None:
    settings = load_from_environment_only()

    assert str(settings.signup_base_url) == "https://signup.example.test/"
    assert settings.pairing_code_length == 8
    assert settings.pairing_code_ttl_seconds == 600
    assert settings.pairing_max_failed_claims_per_hour == 5
    assert settings.signup_reminder_interval_seconds == 3600
    assert settings.pairing_max_codes_per_hour == 5
    assert settings.web_session_minutes == 30
    assert settings.signup_status_refresh_seconds == 5
    assert settings.instagram_bot_username == "savely.test_bot"
    assert settings.signup_max_email_codes_per_hour == 5
    assert settings.signup_max_email_codes_total_per_hour == 200
    assert settings.unlinked_web_account_ttl_seconds == 604800


@pytest.mark.parametrize("missing_variable", sorted(AUTH_ENVIRONMENT))
def test_missing_auth_variable_fails_at_load(
    environment: pytest.MonkeyPatch, missing_variable: str
) -> None:
    environment.delenv(missing_variable)

    with pytest.raises(ValidationError, match=missing_variable.lower()):
        load_from_environment_only()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        # The address goes to users' browsers, so it must be HTTPS.
        ("SIGNUP_BASE_URL", "http://signup.example.test/"),
        ("SIGNUP_BASE_URL", "not a url"),
        # Too short to resist guessing, or too long to type.
        ("PAIRING_CODE_LENGTH", "5"),
        ("PAIRING_CODE_LENGTH", "17"),
        ("PAIRING_CODE_TTL_SECONDS", "0"),
        ("PAIRING_MAX_FAILED_CLAIMS_PER_HOUR", "0"),
        ("SIGNUP_REMINDER_INTERVAL_SECONDS", "0"),
        ("PAIRING_MAX_CODES_PER_HOUR", "0"),
        # Outside the auth provider's limits for a session.
        ("WEB_SESSION_MINUTES", "4"),
        ("WEB_SESSION_MINUTES", "527041"),
        ("SIGNUP_STATUS_REFRESH_SECONDS", "0"),
        # It goes into a link, so it must look like an Instagram username.
        ("INSTAGRAM_BOT_USERNAME", "@savely"),
        ("INSTAGRAM_BOT_USERNAME", "savely/../x"),
        ("INSTAGRAM_BOT_USERNAME", ""),
    ],
)
def test_unusable_auth_setting_is_rejected(
    environment: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    environment.setenv(variable, value)

    with pytest.raises(ValidationError, match=variable.lower()):
        load_from_environment_only()


def test_a_rejected_address_is_not_repeated_in_the_error(environment: pytest.MonkeyPatch) -> None:
    environment.setenv("SIGNUP_BASE_URL", "http://synthetic-signup-host.test/")

    with pytest.raises(ValidationError) as raised:
        load_from_environment_only()
    assert "synthetic-signup-host" not in str(raised.value)


def test_env_example_lists_every_auth_variable_with_valid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assignments = re.findall(r"^([A-Z_]+)=(.*)$", ENV_EXAMPLE_PATH.read_text(), flags=re.MULTILINE)
    example = dict(assignments)
    assert set(AUTH_ENVIRONMENT) <= set(example)
    for name in AUTH_ENVIRONMENT:
        monkeypatch.setenv(name, example[name])

    assert load_from_environment_only().pairing_code_length == 8
