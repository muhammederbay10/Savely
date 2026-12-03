"""What the bot says to a sender during signup, and the payloads of its buttons.

The wording is fixed English for v1 (decision record 0023, point 8) and needs no
model call. Each text names the signup website by `SIGNUP_BASE_URL`, so moving
the website changes only that setting.

The Instagram confirmation has two buttons. Their payloads name the pairing
request, `savely:signup:yes:<request id>` and `savely:signup:no:<request id>`,
so a tap answers that request and no other. Only a tap reports a payload; typed
text never does.
"""

import math
import uuid
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Final

from app.agent.replies.messenger import OutgoingMessage, QuickReply

_PAYLOAD_PREFIX: Final = "savely:signup"
_PAYLOAD_SEPARATOR: Final = ":"
YES_BUTTON: Final = "Yes, link"
NO_BUTTON: Final = "No"
_ONE_MINUTE: Final = timedelta(minutes=1)


class SignupReply(StrEnum):
    """The fixed messages of signup, one per situation."""

    INVITE = "invite"
    INVITE_AFTER_SHARE = "invite_after_share"
    CONFIRM_LINK = "confirm_link"
    CODE_NOT_WORKING = "code_not_working"
    CODE_USED = "code_used"
    TOO_MANY_ATTEMPTS = "too_many_attempts"
    CONFIRMED_ON_INSTAGRAM = "confirmed_on_instagram"
    FINISH_ON_WEBSITE = "finish_on_website"
    CANCELLED = "cancelled"
    NOT_OPEN = "not_open"
    LINKED = "linked"
    ALREADY_LINKED = "already_linked"


class SignupAnswer(StrEnum):
    """Which button of the Instagram confirmation was tapped."""

    YES = "yes"
    NO = "no"


@dataclass(frozen=True)
class SignupTap:
    """A tap on one of the Instagram confirmation's buttons.

    Attributes:
        answer: The button.
        request_id: The pairing request the button belongs to.
    """

    answer: SignupAnswer
    request_id: uuid.UUID


def signup_payload(answer: SignupAnswer, request_id: uuid.UUID) -> str:
    """Return the payload of a confirmation button.

    Args:
        answer: The button.
        request_id: The pairing request it answers.

    Returns:
        E.g. `savely:signup:yes:<request id>`.
    """
    return _PAYLOAD_SEPARATOR.join((_PAYLOAD_PREFIX, answer.value, str(request_id)))


def read_signup_tap(quick_reply_payload: str | None) -> SignupTap | None:
    """Read a tap on a confirmation button from a message's quick reply payload.

    Args:
        quick_reply_payload: The payload of the tapped button; `None` for typed text.

    Returns:
        The tap; `None` when the payload is not one of signup's.
    """
    if quick_reply_payload is None:
        return None
    prefix, separator, rest = quick_reply_payload.partition(_PAYLOAD_PREFIX + _PAYLOAD_SEPARATOR)
    answer, _, request_id = rest.partition(_PAYLOAD_SEPARATOR)
    if prefix or not separator:
        return None
    try:
        return SignupTap(SignupAnswer(answer), uuid.UUID(request_id))
    except ValueError:
        return None


class SignupReplies:
    """Builds signup's fixed messages for one signup website."""

    def __init__(self, signup_url: str, code_lifetime: timedelta) -> None:
        """Create the builder.

        Args:
            signup_url: The public address of the signup website (`SIGNUP_BASE_URL`).
            code_lifetime: How long a pairing code lasts (`PAIRING_CODE_TTL_SECONDS`),
                for the texts that say so. It is shown in whole minutes, rounded up.
        """
        self._signup_url = signup_url
        self._code_lifetime_minutes = math.ceil(code_lifetime / _ONE_MINUTE)

    def fixed(self, reply: SignupReply) -> OutgoingMessage:
        """Build a message that needs nothing but the website's address.

        Args:
            reply: Which message. Not `CONFIRM_LINK`, which needs a request.

        Returns:
            The message.

        Raises:
            ValueError: If `reply` is `CONFIRM_LINK`.
        """
        if reply is SignupReply.CONFIRM_LINK:
            raise ValueError("the link confirmation needs a request; use confirm_link()")
        return OutgoingMessage(self._fixed_text(reply))

    def confirm_link(self, masked_email: str, request_id: uuid.UUID) -> OutgoingMessage:
        """Build the Instagram confirmation, which names the email being linked.

        Args:
            masked_email: The email, masked, e.g. `j***@g***.com`.
            request_id: The pairing request the buttons answer.

        Returns:
            The question with a "Yes, link" and a "No" button.
        """
        return OutgoingMessage(
            f"Link this Instagram account to {masked_email}? Only continue if this is "
            "your email. If someone asked you to send this code, tap No.",
            quick_replies=(
                QuickReply(YES_BUTTON, signup_payload(SignupAnswer.YES, request_id)),
                QuickReply(NO_BUTTON, signup_payload(SignupAnswer.NO, request_id)),
            ),
        )

    def _fixed_text(self, reply: SignupReply) -> str:
        url = self._signup_url
        minutes = self._code_lifetime_minutes
        texts: dict[SignupReply, str] = {
            SignupReply.INVITE: (
                "Hi! To use Savely, sign up first. It takes a minute: verify your "
                "email, then send the code the site gives you here. If you deleted "
                f"your data before, sign up again the same way.\n{url}"
            ),
            SignupReply.INVITE_AFTER_SHARE: (
                "Savely keeps saves only for people who signed up. Sign up, then "
                f"send this post again.\n{url}"
            ),
            SignupReply.CODE_NOT_WORKING: (
                f"That code didn't work. Codes last {minutes} minutes; get a new one here:\n{url}"
            ),
            SignupReply.CODE_USED: f"That code was already used. Get a new one here:\n{url}",
            SignupReply.TOO_MANY_ATTEMPTS: (
                "Too many wrong codes. Please wait an hour, then try again."
            ),
            SignupReply.CONFIRMED_ON_INSTAGRAM: (
                "Thanks! Now go back to the website and confirm there to finish linking."
            ),
            SignupReply.FINISH_ON_WEBSITE: (
                "You're almost done: go back to the website and confirm there to "
                "finish linking. Until then, I don't keep what you send me. If the "
                f"page is closed, get a new code here:\n{url}"
            ),
            SignupReply.CANCELLED: "Cancelled. Nothing was linked.",
            SignupReply.NOT_OPEN: (
                f"This link request is no longer open. Get a new code here:\n{url}"
            ),
            SignupReply.LINKED: (
                "Your account is linked. Share a post with me to save it, or ask me "
                "about the posts you saved."
            ),
            SignupReply.ALREADY_LINKED: (
                "This Instagram account or that email is already linked to Savely. "
                "Nothing was changed."
            ),
        }
        return texts[reply]
