import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.signup_cleanup import SignupCleanupSettings

ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
CLEANUP_ENVIRONMENT = {
    "SIGNUP_CLEANUP_INTERVAL_SECONDS": "300",
    "SIGNUP_CLEANUP_BATCH_SIZE": "100",
}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in CLEANUP_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def load_from_environment_only() -> SignupCleanupSettings:
    return SignupCleanupSettings(_env_file=None)


def test_cleanup_settings_are_read_from_environment_variables(
    environment: pytest.MonkeyPatch,
) -> None:
    settings = load_from_environment_only()

    assert settings.signup_cleanup_interval_seconds == 300
    assert settings.signup_cleanup_batch_size == 100


@pytest.mark.parametrize("missing_variable", sorted(CLEANUP_ENVIRONMENT))
def test_missing_cleanup_variable_fails_at_load(
    environment: pytest.MonkeyPatch, missing_variable: str
) -> None:
    environment.delenv(missing_variable)

    with pytest.raises(ValidationError, match=missing_variable.lower()):
        load_from_environment_only()


@pytest.mark.parametrize("interval", ["7", "90", "420"])
def test_an_interval_a_cron_cannot_keep_is_refused(
    environment: pytest.MonkeyPatch, interval: str
) -> None:
    environment.setenv("SIGNUP_CLEANUP_INTERVAL_SECONDS", interval)

    with pytest.raises(ValidationError, match="signup_cleanup_interval_seconds"):
        load_from_environment_only()


@pytest.mark.parametrize("interval", ["15", "60", "900"])
def test_an_interval_that_divides_a_minute_or_an_hour_is_accepted(
    environment: pytest.MonkeyPatch, interval: str
) -> None:
    environment.setenv("SIGNUP_CLEANUP_INTERVAL_SECONDS", interval)

    assert load_from_environment_only().signup_cleanup_interval_seconds == int(interval)


@pytest.mark.parametrize("name", sorted(CLEANUP_ENVIRONMENT))
def test_a_value_that_is_not_positive_is_refused(
    environment: pytest.MonkeyPatch, name: str
) -> None:
    environment.setenv(name, "0")

    with pytest.raises(ValidationError, match=name.lower()):
        load_from_environment_only()


def test_the_example_environment_holds_valid_cleanup_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assignments = re.findall(r"^([A-Z_]+)=(.*)$", ENV_EXAMPLE_PATH.read_text(), flags=re.MULTILINE)
    example = dict(assignments)
    assert set(CLEANUP_ENVIRONMENT) <= set(example)
    for name in CLEANUP_ENVIRONMENT:
        monkeypatch.setenv(name, example[name])

    assert load_from_environment_only().signup_cleanup_batch_size == 100
