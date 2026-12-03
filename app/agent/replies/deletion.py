"""The "delete my data" question, its button and the "done" message, in the user's language.

The text model writes all three as part of its answer, in any language
(decision record 0020); there is no table of fixed wording. The safety stays in
code and never reads the words:

- Only a tap on the button deletes: its payload is `DELETION_CONFIRM_PAYLOAD`,
  the same in every language, and `confirms_deletion` checks nothing else. A
  typed "yes" never counts, whatever the question says.
- The question is built from separate parts, so each one is there: what is
  deleted, a warning that it can't be undone (shown after `WARNING_SIGN`), and
  how to confirm. The model writes `{minutes}` and `{button}` in the last part
  and the code puts in the real time limit and the button's label, so the
  question always shows the number of minutes the code enforces. No other
  digit may appear in any part, so no other number can contradict it.
- Whether the warning and the time limit say what they must is checked by the
  decision model in the response agent (`app.agent.agent`); a question that
  fails any check is never sent, so nothing becomes confirmable.
- The "done" message is written now, with the question, so nothing has to be
  written after the user's data is gone.
- When the user's sign-in account at the auth provider (Stytch) could not be
  deleted yet, the "done" message gets a fixed English line that says so
  (`with_provider_deletion_pending`); the signup cleanup finishes it.
"""

import string
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from app.agent.replies.messenger import (
    MAX_QUICK_REPLY_TITLE_CHARACTERS,
    MAX_TEXT_BYTES,
    OutgoingMessage,
    QuickReply,
)

# The payload of the "Yes, delete" button under the deletion question (record
# 0015, Q9). It is the bot's own fixed text, the same in every language; only a
# tap on that button reports it, a typed "yes" never does.
DELETION_CONFIRM_PAYLOAD: Final = "savely:delete_my_data:confirm"

# Shown before the model's warning, so the warning stands out in any script.
WARNING_SIGN: Final = "⚠️"
MINUTES_PLACEHOLDER: Final = "minutes"
BUTTON_PLACEHOLDER: Final = "button"
_CONFIRM_PLACEHOLDERS: Final = frozenset({MINUTES_PLACEHOLDER, BUTTON_PLACEHOLDER})
# Fixed English for v1, like signup's replies (decision record 0023, point 10).
PROVIDER_DELETION_PENDING_TEXT: Final = (
    "One step is still running: your sign-in email will be removed from our login "
    "service automatically, usually within a few minutes."
)
# Only used when the model's "done" message leaves no room for the line above.
_SHORT_DONE_TEXT: Final = "Your Savely data is deleted."
_PARAGRAPH_BREAK: Final = "\n\n"
# Unicode's category for decimal digits, in any script: Latin, Arabic-Indic, Devanagari…
_DIGIT_CATEGORY: Final = "Nd"


class DeletionWordingProblem(StrEnum):
    """Why the model's deletion wording was refused; logged and told to the model."""

    EMPTY_PART = "empty_part"
    BAD_PLACEHOLDERS = "bad_placeholders"
    HAS_DIGITS = "has_digits"
    BUTTON_TOO_LONG = "button_too_long"
    TOO_LONG = "too_long"


@dataclass(frozen=True)
class DeletionWording:
    """The model's words for "delete my data", in the user's language.

    Attributes:
        deletes: What is deleted: all saves, their stored media, the
            conversation and the profile.
        warning: That the deletion can't be undone.
        confirm: How to confirm: tap `{button}` within `{minutes}` minutes;
            anything else cancels. Each placeholder appears exactly once.
        button: The button's label, at most `MAX_QUICK_REPLY_TITLE_CHARACTERS`.
        done: Sent after the deletion: the data is gone, and writing again
            starts fresh.
    """

    deletes: str = field(repr=False)
    warning: str = field(repr=False)
    confirm: str = field(repr=False)
    button: str = field(repr=False)
    done: str = field(repr=False)

    def problem(self, minutes: int) -> DeletionWordingProblem | None:
        """Check the wording without reading its words.

        Args:
            minutes: The time limit the question will show.

        Returns:
            The first problem found, or `None` if the wording can be sent.
        """
        others = (self.deletes, self.warning, self.button, self.done)
        parts = (*others, self.confirm)
        if any(not part.strip() for part in parts):
            return DeletionWordingProblem.EMPTY_PART
        if _placeholders(self.confirm) != _CONFIRM_PLACEHOLDERS or any(
            _placeholders(part) != frozenset() for part in others
        ):
            return DeletionWordingProblem.BAD_PLACEHOLDERS
        if any(_has_digit(part) for part in parts):
            return DeletionWordingProblem.HAS_DIGITS
        if len(self.button.strip()) > MAX_QUICK_REPLY_TITLE_CHARACTERS:
            return DeletionWordingProblem.BUTTON_TOO_LONG
        too_long = (
            len(self.question_text(minutes).encode()) > MAX_TEXT_BYTES
            or len(self.done.strip().encode()) > MAX_TEXT_BYTES
        )
        return DeletionWordingProblem.TOO_LONG if too_long else None

    def question_text(self, minutes: int) -> str:
        """Return the question's text, with the real time limit and button label.

        Args:
            minutes: The time limit to show.

        Returns:
            What is deleted, the warning after `WARNING_SIGN`, and how to confirm.

        Raises:
            KeyError: If `confirm` lacks a placeholder; call `problem` first.
        """
        confirm = _render_confirm(self.confirm.strip(), minutes, self.button.strip())
        warning = f"{WARNING_SIGN} {self.warning.strip()}"
        return _PARAGRAPH_BREAK.join((self.deletes.strip(), warning, confirm))

    def question(self, minutes: int) -> OutgoingMessage:
        """Build the question with its one button, whose payload alone confirms.

        Args:
            minutes: The time limit to show.

        Returns:
            The question, with one button whose payload is `DELETION_CONFIRM_PAYLOAD`.
        """
        return OutgoingMessage(
            text=self.question_text(minutes),
            quick_replies=(
                QuickReply(title=self.button.strip(), payload=DELETION_CONFIRM_PAYLOAD),
            ),
        )

    def done_text(self) -> str:
        """Return the "done" message, to keep with the request until the deletion."""
        return self.done.strip()


def with_provider_deletion_pending(done_text: str) -> str:
    """Add to a "done" message that the sign-in account's deletion is still running.

    Args:
        done_text: The model's "done" message.

    Returns:
        The message with `PROVIDER_DELETION_PENDING_TEXT` after it, within the
        messenger's size limit. If the two don't fit together, a short fixed
        English "done" stands in for the model's.
    """
    combined = f"{done_text}\n\n{PROVIDER_DELETION_PENDING_TEXT}"
    if len(combined.encode()) <= MAX_TEXT_BYTES:
        return combined
    return f"{_SHORT_DONE_TEXT}\n\n{PROVIDER_DELETION_PENDING_TEXT}"


def confirms_deletion(quick_reply_payload: str | None) -> bool:
    """Tell whether a message is a tap on the deletion question's button.

    The chat worker (SAV-18) sets `AgentTurn.deletion_confirmed` from it. The
    tools still check that a delivered question is waiting for this sender's
    next message and that it hasn't expired.

    Args:
        quick_reply_payload: `ChatMessage.quick_reply_payload` of the message.

    Returns:
        True only for the button's fixed payload; never for typed text.
    """
    return quick_reply_payload == DELETION_CONFIRM_PAYLOAD


def _render_confirm(confirm: str, minutes: int, button: str) -> str:
    return confirm.format_map({MINUTES_PLACEHOLDER: minutes, BUTTON_PLACEHOLDER: button})


def _placeholders(text: str) -> frozenset[str] | None:
    """Return the bare placeholders of `text`, each counted once.

    Returns `None` (never equal to a set) for malformed braces, a placeholder
    with a format spec or conversion, or one that appears twice.
    """
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError:
        return None
    names: list[str] = []
    for _, name, format_spec, conversion in parsed:
        if name is None:
            continue
        if format_spec or conversion is not None:
            return None
        names.append(name)
    return frozenset(names) if len(names) == len(set(names)) else None


def _has_digit(text: str) -> bool:
    return any(unicodedata.category(character) == _DIGIT_CATEGORY for character in text)
