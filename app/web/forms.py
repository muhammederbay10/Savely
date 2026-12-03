"""Reading the signup website's forms, and its CSRF check.

Forms are posted as `application/x-www-form-urlencoded` and read with the
standard library, so no form-parsing dependency is needed. A body larger than
`MAX_SIGNUP_FORM_BYTES` is refused before it is read whole.

Every form that changes something carries a CSRF token, which must match the
token in the browser's CSRF cookie ("double submit"). A site that is not ours
can make a browser post a form, but cannot read or set that cookie.
"""

import secrets
from typing import Final
from urllib.parse import parse_qs

from fastapi import Request

from app.config.auth import MAX_SIGNUP_FORM_BYTES

FORM_CONTENT_TYPE: Final = "application/x-www-form-urlencoded"
CSRF_FIELD: Final = "csrf_token"
# 32 random bytes, as URL-safe text.
_CSRF_TOKEN_BYTES: Final = 32
# A signup form has at most a handful of fields.
_MAX_FORM_FIELDS: Final = 10


class FormError(Exception):
    """The request body is not a form the website accepts."""


class FormTooLargeError(FormError):
    """The request body is larger than `MAX_SIGNUP_FORM_BYTES`."""


def new_csrf_token() -> str:
    """Return a new random CSRF token.

    Returns:
        The token, as URL-safe text.
    """
    return secrets.token_urlsafe(_CSRF_TOKEN_BYTES)


def csrf_matches(form: dict[str, str], cookie_token: str | None) -> bool:
    """Check a form's CSRF token against the browser's cookie.

    Args:
        form: The form's fields.
        cookie_token: The CSRF cookie's value; `None` when there is none.

    Returns:
        Whether both are present and equal.
    """
    form_token = form.get(CSRF_FIELD, "")
    if not cookie_token or not form_token:
        return False
    return secrets.compare_digest(form_token.encode(), cookie_token.encode())


async def read_form(request: Request) -> dict[str, str]:
    """Read a urlencoded form, keeping the first value of each field.

    Args:
        request: The incoming request.

    Returns:
        The fields, by name.

    Raises:
        FormTooLargeError: If the body is larger than `MAX_SIGNUP_FORM_BYTES`.
        FormError: If the body is not a urlencoded form.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if content_type != FORM_CONTENT_TYPE:
        raise FormError("not a urlencoded form")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_SIGNUP_FORM_BYTES:
            raise FormTooLargeError("the form is too large")
    try:
        fields = parse_qs(
            body.decode(),
            keep_blank_values=True,
            strict_parsing=False,
            max_num_fields=_MAX_FORM_FIELDS,
        )
    except (UnicodeDecodeError, ValueError) as error:
        raise FormError("the form cannot be read") from error
    return {name: values[0] for name, values in fields.items()}
