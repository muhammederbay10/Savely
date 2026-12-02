"""Tells the user once when their item's indexing fails for good (SAV-46, decision record 0018).

Whatever marks an item `failed` (the indexer, when its last try fails, its
tries are spent or the account is out of credits, or the stuck-item sweeper)
sends the user one short notice, written by the text model in their language
(`app.pipeline.recovery.notice_wording`): the bot couldn't save the post, and
they can share it again later. When the user named a collection for the post,
the same message says the post isn't in it either, so a stored collection
label never reads as a successful save. It replies to the share, so it quotes
the reel it is about (SAV-41); when Meta refuses the quote it goes out once
without it.

Two steps, like the save confirmation:

1. In the transaction that marks the item `failed`, under the owner's row lock:
   if the item's confirm step never started, it is marked `started`
   (`claim_failure_notice`), with `after_failure`. The chat worker reads the
   `failed` status under the same lock when the user names a collection
   (`collection_needs_own_confirmation`) and leaves a failed item to this
   notice, so for any order of "label set" and "indexing failed", the user
   gets one message about the item, and never "Saved to …".
2. After the commit: write it, send it, and record how it went
   (`FailureNotifier`). The mark is written before sending, so it is never
   sent twice; a failed send is recorded and not tried again.

**"Delete my data" never races the send** (the chat worker's protocol). Step 2
takes the user's row `FOR KEY SHARE`, which only the erasure's `FOR UPDATE`
waits for, and keeps it while it reads what to send, writes it, sends and
records; the webhook, which locks the user's row too, never waits for a send.
The claim carries only ids: the recipient, the language and the collection
are read again under that hold, so a collection named after the item failed
but before the notice went out is in it. A user or item deleted after the
claim gets nothing, and nothing is written for them; an erasure that starts
while the notice is being written or sent waits for it (at most
`FAILURE_NOTICE_TIMEOUT_SECONDS` for the model), then erases everything.

**Once.** Step 2 also locks the item's confirm-step row `FOR UPDATE`, and sends
only while it is still `started`. An overlapping send of the same claim waits
for that row, then finds it recorded and sends nothing.

**The reply window.** Meta only lets the bot answer within 24 hours of the
user's share. A notice whose window closed is recorded as skipped
(`outside_reply_window`); the model is still asked, because the window is
only known from Meta's answer.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Final

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.replies.messenger import MessengerError, OutgoingMessage, SendStatus
from app.agent.replies.quoting import Messenger, send_quoting
from app.agent.replies.templates import FALLBACK_LANGUAGE
from app.db.models import SavedItem, User
from app.pipeline.recovery.notice_wording import FailureNoticeWriter
from app.pipeline.recovery.runs import (
    JsonObject,
    RunStatus,
    Step,
    confirmation_started,
    language_of,
    load_item,
    lock_step,
    recipient_of,
    record_step,
)
from app.pipeline.steps.confirm import (
    Confirmation,
    ConfirmationStatus,
    LanguageChoice,
    SkipReason,
)

logger = logging.getLogger(__name__)

# How the confirm step's outcome is recorded in `enrichment_run`.
CONFIRMATION_RUN_STATUS: Final = {
    ConfirmationStatus.SENT: RunStatus.DONE,
    ConfirmationStatus.OUTSIDE_REPLY_WINDOW: RunStatus.SKIPPED,
    ConfirmationStatus.SKIPPED: RunStatus.SKIPPED,
    ConfirmationStatus.FAILED: RunStatus.FAILED,
}
# Marks a confirm step that told the user their item's indexing failed.
AFTER_FAILURE: Final = "after_failure"


@dataclass(frozen=True)
class FailureNotice:
    """A failure notice claimed for a failed item. Ids only, no content.

    Attributes:
        user_id: The item's owner.
        saved_item_id: The item.
    """

    user_id: uuid.UUID
    saved_item_id: uuid.UUID


async def claim_failure_notice(session: AsyncSession, item: SavedItem) -> FailureNotice | None:
    """Claim the failure notice of an item that is being marked `failed`.

    Call it under the owner's row lock, in the transaction that marks the item
    `failed`; send the claim only after that commits.

    Args:
        session: The session to work in.
        item: The item, loaded in that session.

    Returns:
        The claim; `None` when the item's save confirmation or failure notice
        already started.
    """
    if await confirmation_started(session, item.id):
        return None
    await record_step(
        session, item.id, Step.CONFIRM, RunStatus.STARTED, output={AFTER_FAILURE: True}
    )
    return FailureNotice(user_id=item.user_id, saved_item_id=item.id)


class FailureNotifier:
    """Writes and sends a claimed failure notice, and records how it went."""

    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        messenger: Messenger,
        writer: FailureNoticeWriter,
        *,
        send_reserve_seconds: float,
    ) -> None:
        """Create the notifier.

        Args:
            sessions: Opens a database session.
            messenger: Sends the DM.
            writer: Writes the notice in the user's language.
            send_reserve_seconds: The time kept for sending and recording when
                the caller has a deadline: the wording must be ready this long
                before it. `INDEXING_FAILURE_RECORDING_SECONDS` minus
                `FAILURE_NOTICE_TIMEOUT_SECONDS`.

        Raises:
            ValueError: If `send_reserve_seconds` is not positive.
        """
        if send_reserve_seconds <= 0:
            raise ValueError("send_reserve_seconds must be positive")
        self._sessions = sessions
        self._messenger = messenger
        self._writer = writer
        self._send_reserve_seconds = send_reserve_seconds

    async def send(self, claimed: FailureNotice, *, send_by: float | None = None) -> None:
        """Send the notice once while holding the user, then record its outcome.

        Nothing is sent or written when the user or the item is gone, or the
        claim was already used. A database failure is logged: the `started`
        mark already keeps the notice from being sent again.

        Args:
            claimed: What `claim_failure_notice` returned.
            send_by: The caller's deadline on the event loop's clock, if it has
                one. The wording stops `send_reserve_seconds` before it, so a
                stalled model still leaves time to send the generic error line.
        """
        write_by = None if send_by is None else send_by - self._send_reserve_seconds
        try:
            async with self._sessions.begin() as session:
                confirmation = await self._send_held(session, claimed, write_by)
        except SQLAlchemyError as error:
            logger.error(
                "failure_notice_not_recorded",
                extra={"saved_item_id": str(claimed.saved_item_id), "error": type(error).__name__},
            )
            return
        if confirmation is None:
            logger.info(
                "failure_notice_dropped", extra={"saved_item_id": str(claimed.saved_item_id)}
            )
            return
        logger.info(
            "failure_notice_finished",
            extra={
                "saved_item_id": str(claimed.saved_item_id),
                "status": confirmation.status,
                "reason": confirmation.reason,
            },
        )

    async def _send_held(
        self, session: AsyncSession, claimed: FailureNotice, write_by: float | None
    ) -> Confirmation | None:
        """Read, write, send and record, holding the user and the claim.

        Returns `None` when nothing may be sent.
        """
        # Both are held until the transaction ends. The erasure's FOR UPDATE on the
        # user waits for the send and the record; ingestion's lock doesn't.
        if not await _hold_user(session, claimed.user_id):
            return None
        # An overlapping send of the same claim waits here, then finds it used.
        if await lock_step(session, claimed.saved_item_id, Step.CONFIRM) != RunStatus.STARTED:
            return None
        item = await load_item(session, claimed.saved_item_id)
        if item is None or item.user_id != claimed.user_id:
            return None
        confirmation, wording = await self._write_and_send(session, item, write_by)
        await record_step(
            session,
            item.id,
            Step.CONFIRM,
            CONFIRMATION_RUN_STATUS[confirmation.status],
            output={
                **confirmation.to_output(),
                **wording,
                AFTER_FAILURE: True,
                "collection_included": item.collection is not None,
            },
        )
        return confirmation

    async def _write_and_send(
        self, session: AsyncSession, item: SavedItem, write_by: float | None
    ) -> tuple[Confirmation, JsonObject]:
        """Write the notice and send it as a reply to the item's share.

        Returns how the send went, and what to record about the wording.
        """
        recipient_id = await recipient_of(session, item.user_id, item.platform)
        if recipient_id is None:
            return Confirmation(ConfirmationStatus.SKIPPED, SkipReason.NO_RECIPIENT), {}
        profile_language = await language_of(session, item.user_id)
        language, choice = (
            (profile_language, LanguageChoice.USER)
            if profile_language is not None
            else (FALLBACK_LANGUAGE, LanguageChoice.FALLBACK_NO_LANGUAGE)
        )
        notice = await self._writer.write(language, item.collection, write_by=write_by)
        wording = notice.to_output(self._writer.prompts_version)
        message = OutgoingMessage(text=notice.text, reply_to_message_id=item.source_message_id)
        try:
            quoted = await send_quoting(self._messenger, recipient_id, message, item.saved_at)
        except MessengerError as error:
            logger.warning("failure_notice_send_failed", extra={"error": type(error).__name__})
            failed = Confirmation(ConfirmationStatus.FAILED, type(error).__name__, language, choice)
            return failed, wording
        if quoted.result.status is SendStatus.OUTSIDE_REPLY_WINDOW:
            closed = Confirmation(ConfirmationStatus.OUTSIDE_REPLY_WINDOW, None, language, choice)
            return closed, wording
        sent = Confirmation(ConfirmationStatus.SENT, None, language, choice, quoted.quote)
        return sent, wording


async def _hold_user(session: AsyncSession, user_id: uuid.UUID) -> bool:
    """Take the user's row `FOR KEY SHARE` until the transaction ends, like an answer's hold.

    It conflicts only with the erasure's `FOR UPDATE`, not with ingestion, the
    indexer or another hold, so the webhook never waits for a send.

    Returns:
        Whether the user exists. `False` means they were deleted.
    """
    statement = select(User.id).where(User.id == user_id).with_for_update(read=True, key_share=True)
    return (await session.execute(statement)).scalar_one_or_none() is not None
