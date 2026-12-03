import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.auth_provider import AuthProviderSettings

ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
SYNTHETIC_SECRET = "synthetic-provider-secret-8e1a"
PROVIDER_ENVIRONMENT = {
    "AUTH_PROVIDER_API_URL": "https://test.stytch.com",
    "AUTH_PROVIDER_PROJECT_ID": "project-test-synthetic",
    "AUTH_PROVIDER_SECRET": SYNTHETIC_SECRET,
    "AUTH_PROVIDER_TIMEOUT_SECONDS": "10",
    "EMAIL_CODE_MINUTES": "10",
}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in PROVIDER_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def load_from_environment_only() -> AuthProviderSettings:
    return AuthProviderSettings(_env_file=None)


def test_provider_settings_are_read_from_environment_variables(
    environment: pytest.MonkeyPatch,
) -> None:
    settings = load_from_environment_only()

    assert str(settings.auth_provider_api_url) == "https://test.stytch.com/"
    assert settings.auth_provider_project_id == "project-test-synthetic"
    assert settings.auth_provider_secret.get_secret_value() == SYNTHETIC_SECRET
    assert settings.auth_provider_timeout_seconds == 10
    assert settings.email_code_minutes == 10


def test_the_secret_is_hidden_when_the_settings_are_printed(
    environment: pytest.MonkeyPatch,
) -> None:
    assert SYNTHETIC_SECRET not in repr(load_from_environment_only())


@pytest.mark.parametrize("missing_variable", sorted(PROVIDER_ENVIRONMENT))
def test_missing_provider_variable_fails_at_load(
    environment: pytest.MonkeyPatch, missing_variable: str
) -> None:
    environment.delenv(missing_variable)

    with pytest.raises(ValidationError, match=missing_variable.lower()):
        load_from_environment_only()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        # The secret travels in a header, so plain HTTP is refused.
        ("AUTH_PROVIDER_API_URL", "http://test.stytch.com"),
        ("AUTH_PROVIDER_PROJECT_ID", "  "),
        ("AUTH_PROVIDER_SECRET", ""),
        ("AUTH_PROVIDER_TIMEOUT_SECONDS", "0"),
        ("AUTH_PROVIDER_TIMEOUT_SECONDS", "inf"),
        # Outside Stytch's limits for an email code.
        ("EMAIL_CODE_MINUTES", "0"),
        ("EMAIL_CODE_MINUTES", "11"),
    ],
)
def test_unusable_provider_setting_is_rejected(
    environment: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    environment.setenv(variable, value)

    with pytest.raises(ValidationError, match=variable.lower()):
        load_from_environment_only()


def test_env_example_lists_every_provider_variable_with_a_loadable_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assignments = re.findall(r"^([A-Z_]+)=(.*)$", ENV_EXAMPLE_PATH.read_text(), flags=re.MULTILINE)
    example = dict(assignments)
    assert set(PROVIDER_ENVIRONMENT) <= set(example)
    for name in PROVIDER_ENVIRONMENT:
        monkeypatch.setenv(name, example[name])

    assert str(load_from_environment_only().auth_provider_api_url) == "https://test.stytch.com/"
