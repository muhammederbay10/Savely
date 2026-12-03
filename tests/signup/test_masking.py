import pytest

from app.signup.codes import browser_session_digest, format_pairing_code
from app.signup.masking import mask_email


@pytest.mark.parametrize(
    ("email", "masked"),
    [
        ("jane.doe@gmail.com", "j***@g***.com"),
        ("  Ali@Example.co.uk ", "A***@E***.uk"),
        ("x@y.z", "x***@y***.z"),
        # Odd addresses still mask everything but the first letters.
        ("someone@localhost", "s***@***"),
        ("@example.com", "***@e***.com"),
    ],
)
def test_an_email_keeps_only_its_first_letters_and_ending(email: str, masked: str) -> None:
    assert mask_email(email) == masked


def test_a_pairing_code_is_shown_in_two_halves() -> None:
    assert format_pairing_code("7KQ2M9XD") == "7KQ2-M9XD"


def test_a_browser_session_is_stored_only_as_a_digest() -> None:
    digest = browser_session_digest("session-test-synthetic")

    assert "session-test-synthetic" not in digest
    assert len(digest) == 64
    assert digest == browser_session_digest("session-test-synthetic")
