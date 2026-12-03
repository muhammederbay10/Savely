import pytest
from pydantic import ValidationError

from app.config.signup_mode import SignupMode, SignupModeSettings


def load_from_environment_only() -> SignupModeSettings:
    return SignupModeSettings(_env_file=None)


@pytest.mark.parametrize("mode", list(SignupMode))
def test_signup_mode_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, mode: SignupMode
) -> None:
    monkeypatch.setenv("SIGNUP_MODE", mode.value)

    assert load_from_environment_only().signup_mode is mode


def test_missing_signup_mode_fails_at_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIGNUP_MODE", raising=False)

    with pytest.raises(ValidationError, match="signup_mode"):
        load_from_environment_only()


def test_unknown_signup_mode_fails_without_repeating_the_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIGNUP_MODE", "sometimes")

    with pytest.raises(ValidationError) as error:
        load_from_environment_only()

    assert "signup_mode" in str(error.value)
    assert "sometimes" not in str(error.value)
