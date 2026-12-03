"""Step 7, confirm: tell the user what was saved, in their language.

**The save note** describes what was saved, not a category label: "Saved:
White Pizza, a pizza place in Maslak", "Saved: Inception, a sci-fi movie",
"Saved: a tip on spaced repetition". The text model wrote it with the
extraction, from the post's own facts, so the user sees what the bot
understood and can correct it (`docs/ARCHITECTURE.md` §3.3 and §3.4, decision
record 0021). It never names an Instagram collection, which Meta never sends
(decision record 0003). When the user named a collection for the post in the
DM before the note went out, the note shows it as given, after a 📁 mark
("… · 📁 Food"), so one share gets one message (decision record 0018).

**Language.** The note is in the language of the user's profile, which the
chat worker sets to the language the user last wrote in, read when the note
was written. Until the user has written anything, it is in English, the
owner's choice on SAV-14 (18 Nov 2026); the language is never guessed from the
post. When the model wrote no note, or one too long for a DM, a short English
note (`FALLBACK_SAVE_NOTE`) is sent rather than nothing, and the output and
the log say why (`NoteProblem`). The output records which language was used.

The collection confirmation, sent on its own for an item whose indexing failed
for good, keeps its fixed wording (`app.agent.replies.templates`): English
until the user's language is known or while it has no wording.

Both the save confirmation and the collection confirmation reply to the
message the item was saved with, so the user sees which reel they are about
(`app.agent.replies.quoting`, SAV-41). When Meta refuses the reply, the same
text is sent once without the quote; the output records which happened.
A failed send is recorded and not tried again, because a message whose
delivery is unknown would be sent twice.
"""

import logging
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from app.agent.replies.messenger import MessengerError, OutgoingMessage, SendResult, SendStatus
from app.agent.replies.quoting import QuoteOutcome, send_quoting
from app.agent.replies.templates import (
    FALLBACK_LANGUAGE,
    FALLBACK_SAVE_NOTE,
    ReplyWording,
    ReplyWordingUnavailableError,
    collection_confirmation,
    reply_wording,
    save_note,
)

logger = logging.getLogger(__name__)


class Messenger(Protocol):
    """Sends a DM to a user on the platform an item came from."""

    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        """Send one message, unless the platform's reply window has closed.

        Args:
            recipient_id: The user's id on the platform.
            message: The message.
            last_user_message_at: When the user last wrote to the bot.

        Returns:
            Whether it was sent or skipped for the window.

        Raises:
            MessengerError: If it could not be sent.
        """
        ...


class ConfirmationStatus(StrEnum):
    """What happened to the confirmation."""

    SENT = "sent"
    OUTSIDE_REPLY_WINDOW = "outside_reply_window"
    SKIPPED = "skipped"
    FAILED = "failed"


class SkipReason(StrEnum):
    """Why the confirmation was not sent."""

    NO_RECIPIENT = "no_recipient"


class LanguageChoice(StrEnum):
    """Which language the confirmation was written in."""

    USER = "user"
    FALLBACK_NO_LANGUAGE = "fallback_no_language"
    FALLBACK_NO_WORDING = "fallback_no_wording"
    FALLBACK_NO_NOTE = "fallback_no_note"


class NoteProblem(StrEnum):
    """Why the model's save note was not sent, and the English fallback was."""

    MISSING = "missing"
    EMPTY = "empty"
    TOO_LONG = "too_long"


@dataclass(frozen=True)
class Confirmation:
    """The result of the confirm step.

    Attributes:
        status: What happened.
        reason: Why it was skipped, or the error's class when it failed.
        language: The language it was written in, when one was chosen.
        language_choice: Whether that is the user's language or the fallback.
        quote: Whether the sent confirmation quoted the saved reel; `None`
            when nothing was sent.
        note_problem: Why the model's save note was replaced by the English
            fallback; `None` when it was used, or for a collection confirmation.
    """

    status: ConfirmationStatus
    reason: str | None = None
    language: str | None = None
    language_choice: LanguageChoice | None = None
    quote: QuoteOutcome | None = None
    note_problem: NoteProblem | None = None

    def to_output(self) -> dict[str, object]:
        """Return the step's output for `enrichment_run.output`.

        Returns:
            A JSON object with every attribute.
        """
        return {
            "status": self.status,
            "reason": self.reason,
            "language": self.language,
            "language_choice": self.language_choice,
            "quote": self.quote,
            "note_problem": self.note_problem,
        }


class SaveConfirmer:
    """Sends the save confirmation."""

    def __init__(self, messenger: Messenger) -> None:
        """Create the step.

        Args:
            messenger: Sends the DM.
        """
        self._messenger = messenger

    async def confirm(
        self,
        *,
        recipient_id: str | None,
        note: str | None,
        note_language: str | None,
        collection: str | None,
        source_message_id: str | None,
        last_user_message_at: datetime,
    ) -> Confirmation:
        """Tell the user what was saved, quoting the message it was saved with.

        Args:
            recipient_id: The user's id on the item's platform.
            note: The save note the text model wrote; `None` if it wrote none.
            note_language: The user's language the note was written in; `None`
                when it was unknown and the note was asked in English.
            collection: The collection the user named for the item; `None` if none.
            source_message_id: The item's `source_message_id`, the message to
                reply to; `None` sends a plain message.
            last_user_message_at: When the user sent the share.

        Returns:
            Whether the note was sent, skipped or failed, and which note it was.
        """
        if recipient_id is None:
            return Confirmation(ConfirmationStatus.SKIPPED, SkipReason.NO_RECIPIENT)
        message, problem = _note_message(note, collection)
        if problem is not None:
            logger.warning("save_note_fallback", extra={"problem": problem})
            language, choice = FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_NOTE
        elif note_language is None:
            language, choice = FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_LANGUAGE
        else:
            language, choice = note_language, LanguageChoice.USER
        confirmation = await self._send(
            recipient_id, message, source_message_id, last_user_message_at, language, choice
        )
        return replace(confirmation, note_problem=problem)

    async def confirm_collection(
        self,
        *,
        recipient_id: str | None,
        language: str | None,
        collection: str,
        source_message_id: str | None,
        last_user_message_at: datetime,
    ) -> Confirmation:
        """Tell the user which collection their item is in, when no save confirmation will.

        Sent for an item whose indexing failed for good (decision record 0018),
        quoting the message it was saved with.

        Args:
            recipient_id: The user's id on the item's platform.
            language: The user's language from their profile; `None` while unknown.
            collection: The collection the user named for the item.
            source_message_id: The item's `source_message_id`, the message to
                reply to; `None` sends a plain message.
            last_user_message_at: When the user sent the share.

        Returns:
            Whether the confirmation was sent, skipped or failed.
        """
        if recipient_id is None:
            return Confirmation(ConfirmationStatus.SKIPPED, SkipReason.NO_RECIPIENT)
        used_language, choice, wording = _wording_for(language)
        return await self._send(
            recipient_id,
            collection_confirmation(collection, wording),
            source_message_id,
            last_user_message_at,
            used_language,
            choice,
        )

    async def _send(
        self,
        recipient_id: str,
        message: OutgoingMessage,
        source_message_id: str | None,
        last_user_message_at: datetime,
        used_language: str,
        choice: LanguageChoice,
    ) -> Confirmation:
        message = replace(message, reply_to_message_id=source_message_id)
        try:
            quoted = await send_quoting(
                self._messenger, recipient_id, message, last_user_message_at
            )
        except MessengerError as error:
            logger.warning("save_confirmation_failed", extra={"error": type(error).__name__})
            return Confirmation(
                ConfirmationStatus.FAILED, type(error).__name__, used_language, choice
            )
        if quoted.result.status is SendStatus.OUTSIDE_REPLY_WINDOW:
            return Confirmation(
                ConfirmationStatus.OUTSIDE_REPLY_WINDOW, None, used_language, choice
            )
        return Confirmation(ConfirmationStatus.SENT, None, used_language, choice, quoted.quote)


def _note_message(
    note: str | None, collection: str | None
) -> tuple[OutgoingMessage, NoteProblem | None]:
    """Build the save note's DM, or the English fallback's when the note can't be sent.

    The note is put on one line: the model may break it, and the DM is one line.
    """
    one_line = " ".join(note.split()) if note is not None else None
    if one_line is None:
        problem = NoteProblem.MISSING
    elif not one_line:
        problem = NoteProblem.EMPTY
    else:
        try:
            return save_note(one_line, collection), None
        except ValueError:
            # The note isn't empty, so the only thing `OutgoingMessage` refuses is its length.
            problem = NoteProblem.TOO_LONG
    return save_note(FALLBACK_SAVE_NOTE, collection), problem


def _wording_for(language: str | None) -> tuple[str, LanguageChoice, ReplyWording]:
    if language is None:
        return FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_LANGUAGE, _fallback_wording()
    try:
        return language, LanguageChoice.USER, reply_wording(language)
    except ReplyWordingUnavailableError:
        return FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_WORDING, _fallback_wording()


def _fallback_wording() -> ReplyWording:
    return reply_wording(FALLBACK_LANGUAGE)
