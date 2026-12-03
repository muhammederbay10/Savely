"""Pairing codes: generated from the look-alike-free alphabet, read back leniently."""

import pytest

from app.signup.codes import (
    PAIRING_CODE_ALPHABET,
    generate_pairing_code,
    pairing_code_digest,
    read_link_message,
)

CODE_LENGTH = 8


def test_generated_code_has_the_length_and_only_the_alphabet() -> None:
    codes = {generate_pairing_code(CODE_LENGTH) for _ in range(200)}

    assert all(len(code) == CODE_LENGTH for code in codes)
    assert all(set(code) <= set(PAIRING_CODE_ALPHABET) for code in codes)
    assert len(codes) > 1


def test_every_generated_code_has_two_digits_and_two_letters_and_reads_back() -> None:
    codes = [generate_pairing_code(CODE_LENGTH) for _ in range(10_000)]

    assert all(sum(c.isdigit() for c in code) >= 2 for code in codes)
    assert all(sum(c.isalpha() for c in code) >= 2 for code in codes)
    assert all(read_link_message(f"LINK {code}", CODE_LENGTH) == code for code in codes)


def test_alphabet_leaves_out_characters_that_look_alike() -> None:
    assert not set("01ILO") & set(PAIRING_CODE_ALPHABET)


@pytest.mark.parametrize(
    "text",
    [
        "LINK 7KQ2-M9XD",
        "link 7kq2 m9xd",
        "LINK:7KQ2M9XD",
        "  Link - 7KQ2-M9XD ",
        "LINK 7KQ2M9XD",
    ],
)
def test_link_message_gives_the_code_whatever_the_case_spaces_or_dashes(text: str) -> None:
    assert read_link_message(text, CODE_LENGTH) == "7KQ2M9XD"


@pytest.mark.parametrize(
    "text",
    [
        "link the cafe I saved",
        "link pasta bar",
        "link my 2 saves",
        "LINK 2345-6789",
        "LINK ABCD-EFGH",
        "LINK 7KQ2-M9X0",
        "LINK7KQ2M9XD",
        "LINK 7KQ2-M9XD please",
        "LINK 7KQ2-M9X",
        "please LINK 7KQ2-M9XD",
        "LINK 7KQ2-M9XD\nLINK 7KQ2-M9XD",
        "",
    ],
)
def test_text_that_cannot_be_a_link_command_is_left_alone(text: str) -> None:
    assert read_link_message(text, CODE_LENGTH) is None


def test_digest_is_stable_and_does_not_contain_the_code() -> None:
    digest = pairing_code_digest("7KQ2M9XD")

    assert digest == pairing_code_digest("7KQ2M9XD")
    assert digest != pairing_code_digest("7KQ2M9XE")
    assert "7KQ2M9XD" not in digest
