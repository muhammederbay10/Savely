"""Pairing codes: how they are made, shown, read back from a message and stored.

A code is shown on the website as two halves with a dash ("7KQ2-M9XD") and sent
to the bot as `LINK 7KQ2-M9XD`. Its alphabet leaves out characters that look
alike (0 and O, 1, I and L), so a code read off one screen and typed on a phone
comes out right. Reading it back ignores case, spaces and dashes.

Every code has at least two digits and two letters, and only such text is
read as a code. So an ordinary message that starts with "link", like "link
pasta bar" or "link my 2 saves", stays a message. With 8 characters that still
leaves about 6 * 10^11 codes.

Only a digest of a code is stored. Codes are random, single-use and expire
within minutes, so a plain SHA-256 is enough to keep a database copy from
revealing a code that could still be used. The browser session that asked for
a code is stored the same way, by a digest of the provider's session id.
"""

import hashlib
import re
import secrets
from typing import Final

PAIRING_CODE_ALPHABET: Final = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
LINK_COMMAND: Final = "LINK"
# "LINK", optionally followed by ":" or "-", then the code. Anything that can't
# be a code is left alone, so "link the café I saved" stays an ordinary question.
_LINK_MESSAGE = re.compile(
    rf"^\s*{LINK_COMMAND}(?:\s*[:\-]\s*|\s+)(?P<code>[^\n]+?)\s*$", re.IGNORECASE
)
_IGNORED_IN_CODE = re.compile(r"[\s\-]")
MIN_CODE_DIGITS: Final = 2
MIN_CODE_LETTERS: Final = 2


def generate_pairing_code(length: int) -> str:
    """Return a new random pairing code, without separators.

    Args:
        length: How many characters it has.

    Returns:
        The code, in upper case, with at least `MIN_CODE_DIGITS` digits and
        `MIN_CODE_LETTERS` letters.
    """
    while True:
        # Drawing again until the mix fits keeps every fitting code equally likely.
        code = "".join(secrets.choice(PAIRING_CODE_ALPHABET) for _ in range(length))
        if _has_code_mix(code):
            return code


def _has_code_mix(code: str) -> bool:
    digits = sum(character.isdigit() for character in code)
    return digits >= MIN_CODE_DIGITS and len(code) - digits >= MIN_CODE_LETTERS


def read_link_message(text: str, length: int) -> str | None:
    """Return the pairing code a message claims, if the message is a `LINK` command.

    Args:
        text: The message as the user typed it.
        length: How many characters a code has.

    Returns:
        The code in upper case without separators; `None` when the message is
        not `LINK` followed by something that can be a code of that length,
        with at least `MIN_CODE_DIGITS` digits and `MIN_CODE_LETTERS` letters.
    """
    match = _LINK_MESSAGE.match(text)
    if match is None:
        return None
    code = _IGNORED_IN_CODE.sub("", match.group("code")).upper()
    if len(code) != length or any(character not in PAIRING_CODE_ALPHABET for character in code):
        return None
    return code if _has_code_mix(code) else None


def pairing_code_digest(code: str) -> str:
    """Return the digest a code is stored and looked up by.

    Args:
        code: The code in upper case, without separators.

    Returns:
        The SHA-256 of the code, as hexadecimal text.
    """
    return hashlib.sha256(code.encode()).hexdigest()


def browser_session_digest(session_id: str) -> str:
    """Return the digest that ties a pairing request to the browser that asked for it.

    Args:
        session_id: The auth provider's id of the browser's verified session.

    Returns:
        The SHA-256 of the id, as hexadecimal text.
    """
    return hashlib.sha256(session_id.encode()).hexdigest()


def email_digest(email: str) -> str:
    """Return the digest the website counts an email's sign-in codes under.

    The address is lower-cased first, so different spellings of it share one
    count. Only this digest is kept, in a Redis key that expires within an hour.

    Args:
        email: The address as the user typed it.

    Returns:
        The SHA-256 of the lower-cased address, as hexadecimal text.
    """
    return hashlib.sha256(email.strip().lower().encode()).hexdigest()


def format_pairing_code(code: str) -> str:
    """Return a code as the website shows it, split in two halves by a dash.

    Args:
        code: The code, without separators.

    Returns:
        E.g. `7KQ2-M9XD` for `7KQ2M9XD`.
    """
    half = len(code) // 2
    return f"{code[:half]}-{code[half:]}"
