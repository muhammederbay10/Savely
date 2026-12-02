"""Sends an answer that lists saved items: a short intro, then one reply per result.

ARCHITECTURE §3.5 and decision record 0004. Each result is its own message
that replies to the message the item was saved with (`reply_to.mid` = the
item's `source_message_id`), so Instagram shows the saved reel above the line.

When that is not possible, each result falls back, in this order:

1. a reply quoting the saved message, with the item's Maps or TMDB link;
2. the post link, which Instagram shows as a preview card;
3. the name with the Maps or TMDB link.

A step is skipped when the item lacks what it needs (no message id, no post
link). A step that Meta refuses (`MessengerRequestError`, e.g. an old or
deleted message id) moves on to the next one. Whether Instagram actually
showed the quote cannot be seen in Meta's answer, so a reply that was accepted
counts as delivered.

The intro can quote a message too (`intro_reply_to_message_id`), e.g. the
collection confirmation the chat worker sends about one save. It goes through
`app.agent.replies.quoting`: a refused quote is sent once without it.

A result line holds no words of its own, in any language: its number, the
item's name and area, and the link, all from the tools (an item with no name
shows no category instead, because categories are stored in English), joined by the
templates' `SEPARATOR` (decision record 0020). What the bot says about the
results is in the intro, which the response agent writes in the user's language.

When the reply window has closed, nothing more is sent. Any other messenger
error (throttled, unreachable, delivery unknown) is raised; it is never retried
here as another step, so a message that may have been delivered is not sent
twice.
"""

import logging
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Final, Protocol

from app.agent.replies.messenger import (
    MessengerRequestError,
    OutgoingMessage,
    QuickReply,
    SendResult,
    SendStatus,
)
from app.agent.replies.quoting import QuoteOutcome, send_quoting
from app.agent.replies.templates import SEPARATOR

logger = logging.getLogger(__name__)

# Joins the names of a list post's places or titles in one line. Like the
# templates' separator, it is the bot's own layout, used in every language.
NAME_SEPARATOR: Final = " / "


class Messenger(Protocol):
    """Sends one DM; `InstagramMessenger` in production."""

    async def send(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> SendResult:
        """Send one message, unless the reply window has closed."""
        ...


@dataclass(frozen=True)
class ResultLine:
    """One search result, sent as its own message.

    Attributes:
        position: The result's number, starting at 1.
        total: How many results the answer shows.
        name: The item's name, e.g. "Kronotrop"; `None` for an item with no
            name yet (e.g. one that is still being indexed).
        area: Where it is, e.g. "Beşiktaş", for places.
        link: A link to show, e.g. a Maps, TMDB or post link.
    """

    position: int
    total: int
    name: str | None = field(repr=False)
    area: str | None = field(default=None, repr=False)
    link: str | None = None


def result_reply(line: ResultLine, reply_to_message_id: str | None) -> OutgoingMessage:
    """Build the message for one search result.

    When the item has a message id, the message replies to it, so Instagram
    shows the saved reel above the line (decision record 0004).

    Args:
        line: The result to show.
        reply_to_message_id: The item's `source_message_id`, or `None` when it
            has none (e.g. an imported item); then put the post link in `line.link`.

    Returns:
        E.g. "1/3 · Kronotrop · Beşiktaş · https://maps…", as a reply to the
        saved reel.

    Raises:
        ValueError: If `position` is not between 1 and `total`.
    """
    if not 1 <= line.position <= line.total:
        raise ValueError("position must be between 1 and total")
    parts = [f"{line.position}/{line.total}"]
    parts.extend(part for part in (line.name, line.area, line.link) if part is not None)
    return OutgoingMessage(text=SEPARATOR.join(parts), reply_to_message_id=reply_to_message_id)


@dataclass(frozen=True)
class ResultCard:
    """What a reply needs to show one saved item.

    Attributes:
        item_id: The saved item.
        names: The names of the real things it is about, e.g. ("Kronotrop",);
            several for a list post, none when nothing was resolved.
        label: What to call it without a name, e.g. its open category "car review".
            Shown to the model, never in the result line: it is in English.
        area: Where it is, for places, e.g. "Beşiktaş".
        link: The Maps or TMDB link of the real thing, when the resolver stored one.
        post_url: The link to the original post, when the item has one.
        source_message_id: The message the item was saved with, when it has one.
    """

    item_id: uuid.UUID
    names: tuple[str, ...] = field(repr=False)
    label: str | None = field(repr=False)
    area: str | None = field(repr=False)
    link: str | None
    post_url: str | None
    source_message_id: str | None = field(repr=False)


@dataclass(frozen=True)
class AnswerMessages:
    """An answer ready to send.

    Attributes:
        intro: The intro, in the user's language, written by the response agent.
        results: The items to show, in order, already capped.
        intro_quick_replies: Buttons under the intro, e.g. the deletion
            question's button.
        intro_reply_to_message_id: The message the intro quotes, e.g. the share
            a collection confirmation is about; `None` for a plain intro.
    """

    intro: str = field(repr=False)
    results: tuple[ResultCard, ...]
    intro_quick_replies: tuple[QuickReply, ...] = ()
    intro_reply_to_message_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class DeliveryReport:
    """What happened when an answer was sent.

    Attributes:
        sent: How many messages were sent, the intro included.
        fallbacks: How many messages needed a fallback: results that took a
            later step, and an intro whose quote was refused.
        outside_reply_window: Whether sending stopped because the window had closed.
    """

    sent: int
    fallbacks: int
    outside_reply_window: bool

    @property
    def complete(self) -> bool:
        """Return whether every message of the answer was sent."""
        return not self.outside_reply_window


@dataclass(frozen=True)
class _Step:
    reply_to: str | None
    link: str | None


class _WindowClosedError(Exception):
    """The reply window closed; nothing more is sent."""


class AnswerSender:
    """Sends an answer as an intro plus one reply per result, with the fallbacks of record 0004."""

    def __init__(self, messenger: Messenger) -> None:
        """Create the sender.

        Args:
            messenger: Sends one DM.
        """
        self._messenger = messenger

    async def send(
        self, recipient_id: str, answer: AnswerMessages, last_user_message_at: datetime
    ) -> DeliveryReport:
        """Send the intro, then each result.

        Args:
            recipient_id: The user's Instagram-scoped id.
            answer: What to send.
            last_user_message_at: When the user last wrote, as Meta reported it.

        Returns:
            How many messages were sent, and whether the window closed.

        Raises:
            MessengerRequestError: If Meta refused every step of a result, or the intro.
            MessengerError: Any other failure to send; it is not retried here.
        """
        sent = 0
        fallbacks = 0
        try:
            fallbacks += await self._send_intro(recipient_id, answer, last_user_message_at)
            sent += 1
            for position, card in enumerate(answer.results, start=1):
                line = ResultLine(
                    position=position, total=len(answer.results), name=_name(card), area=card.area
                )
                steps_taken = await self._send_result(
                    recipient_id, card, line, last_user_message_at
                )
                sent += 1
                fallbacks += steps_taken > 1
        except _WindowClosedError:
            return DeliveryReport(sent=sent, fallbacks=fallbacks, outside_reply_window=True)
        return DeliveryReport(sent=sent, fallbacks=fallbacks, outside_reply_window=False)

    async def _send_intro(
        self, recipient_id: str, answer: AnswerMessages, last_user_message_at: datetime
    ) -> int:
        """Send the intro, quoting its message if it has one; return 1 if the quote was refused."""
        intro = OutgoingMessage(
            answer.intro,
            quick_replies=answer.intro_quick_replies,
            reply_to_message_id=answer.intro_reply_to_message_id,
        )
        quoted = await send_quoting(self._messenger, recipient_id, intro, last_user_message_at)
        if quoted.result.status is SendStatus.OUTSIDE_REPLY_WINDOW:
            raise _WindowClosedError
        return int(quoted.quote is QuoteOutcome.REFUSED_SENT_PLAIN)

    async def _send_result(
        self,
        recipient_id: str,
        card: ResultCard,
        line: ResultLine,
        last_user_message_at: datetime,
    ) -> int:
        """Send one result through its steps; return how many steps it took."""
        steps = _steps(card)
        for number, step in enumerate(steps, start=1):
            message = result_reply(replace(line, link=step.link), step.reply_to)
            try:
                await self._send_one(recipient_id, message, last_user_message_at)
            except MessengerRequestError as error:
                if number == len(steps):
                    raise
                logger.warning(
                    "answer_result_fallback",
                    extra={
                        "saved_item_id": str(card.item_id),
                        "step": number,
                        "error_code": error.error_code,
                    },
                )
                continue
            return number
        raise AssertionError("a result always has at least one step")

    async def _send_one(
        self, recipient_id: str, message: OutgoingMessage, last_user_message_at: datetime
    ) -> None:
        result = await self._messenger.send(recipient_id, message, last_user_message_at)
        if result.status is SendStatus.OUTSIDE_REPLY_WINDOW:
            raise _WindowClosedError


def _name(card: ResultCard) -> str | None:
    # No fallback to `card.label`: it is the item's open category, stored in
    # English, and the line must have no words of its own (record 0020).
    return NAME_SEPARATOR.join(card.names) if card.names else None


def _steps(card: ResultCard) -> list[_Step]:
    steps: list[_Step] = []
    if card.source_message_id is not None:
        steps.append(_Step(reply_to=card.source_message_id, link=card.link))
    if card.post_url is not None:
        steps.append(_Step(reply_to=None, link=card.post_url))
    if card.link is not None or not steps:
        steps.append(_Step(reply_to=None, link=card.link))
    return steps
