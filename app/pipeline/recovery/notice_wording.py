"""Writes the failed-save notice in the user's language (SAV-46, decision record 0018).

When an item's indexing fails for good, the user gets one short message that
says the bot couldn't save the post and that they can share it again later;
when they named a collection for it, the same message says the post isn't in
that collection either. The text model writes it, in the user's language
(owner decision of 1 Dec 2026: the bot's messages are model-written, only the
generic error line is fixed; record 0020 on SAV-55). The model is told nothing
about why indexing failed, so no error, provider or credit can reach the user.

**Checks, in code, reading no words.** The text must not be empty, must fit
one DM, must not have been cut off, and must contain the collection's name as
the user wrote it (ignoring case) when there is one. The model may already be
what failed (an outage, no credits), so any problem, a failed or slow call
included, sends the generic error line instead: the fixed line that also needs
no model, in English for every user. The output records which was sent and
why, never the text.
"""

import asyncio
import logging
import string
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from app.agent.replies.messenger import MAX_TEXT_BYTES
from app.agent.replies.templates import EMERGENCY_ERROR_TEXT
from app.models.base import GenerationRequest, Generator, Message
from app.models.errors import ModelError

logger = logging.getLogger(__name__)

_INPUT_PLACEHOLDERS: Final = frozenset({"language", "collection"})


@dataclass(frozen=True)
class FailureNoticePrompts:
    """What the text model is told to write the notice, with a version.

    Attributes:
        version: Names this wording, e.g. `2026-12-01.1`; stored with each notice.
        system: The rules of the notice.
        input: What the model reads; `{language}` (a BCP 47 tag) and
            `{collection}`, both bare.
        missing_collection: What stands for a collection the user didn't name.
    """

    version: str
    system: str
    input: str
    missing_collection: str

    def __post_init__(self) -> None:
        """Reject blank wording and an input without exactly its placeholders.

        Raises:
            ValueError: If a field is blank, or `input` has malformed braces or
                other placeholders than `{language}` and `{collection}`.
        """
        for name in ("version", "system", "input", "missing_collection"):
            if not getattr(self, name).strip():
                raise ValueError(f"failure notice prompt {name} must not be empty")
        try:
            parsed = list(string.Formatter().parse(self.input))
        except ValueError as error:
            raise ValueError("failure notice prompt input has malformed braces") from error
        names = {name for _, name, _, _ in parsed if name is not None}
        if names != _INPUT_PLACEHOLDERS or any(spec or conv for _, _, spec, conv in parsed):
            raise ValueError(
                f"failure notice prompt input must contain exactly {sorted(_INPUT_PLACEHOLDERS)}"
            )


# Change the version with any change to the wording; the live check
# (tests/live/test_failure_notice_live.py) reads the real model's notices.
FAILURE_NOTICE_PROMPTS: Final = FailureNoticePrompts(
    version="2026-12-01.1",
    system=(
        "You write one short direct message from Savely, a bot that keeps the posts a user "
        "shares with it so they can search them later. Saving the post this message replies "
        "to failed: it is not in the user's saves. Write in the language of the given BCP 47 "
        "tag. Say plainly that you couldn't save this post, and that they can share it again "
        "later to try once more. If a collection name is given, also say that the post is not "
        "in that collection, and copy the name exactly as given. Never say or suggest that "
        "anything was saved. Never give a reason, an error, a company, a service or any "
        "technical detail. At most two short sentences, no greeting, no emoji, no quotation "
        "marks. Reply with the message only."
    ),
    input="Language: {language}\nCollection: {collection}",
    missing_collection="(none)",
)


class NoticeSource(StrEnum):
    """Who wrote the notice that was sent."""

    MODEL = "model"
    GENERIC_ERROR = "generic_error"


class NoticeProblem(StrEnum):
    """Why the model's notice was not used."""

    MODEL_ERROR = "model_error"
    TIMEOUT = "timeout"
    NO_TIME_LEFT = "no_time_left"
    CUT_OFF = "cut_off"
    EMPTY = "empty"
    TOO_LONG = "too_long"
    MISSES_COLLECTION = "misses_collection"


@dataclass(frozen=True)
class NoticeText:
    """The notice to send, and who wrote it.

    Attributes:
        text: The message.
        source: The model, or the generic error line.
        problem: Why the model's text was not used; `None` when it was.
        cost_usd: What the model call cost; `None` if not reported or not made.
    """

    text: str
    source: NoticeSource
    problem: NoticeProblem | None = None
    cost_usd: float | None = None

    def to_output(self, prompts_version: str) -> dict[str, object]:
        """Return what the confirm step records about the wording, without the text.

        Args:
            prompts_version: The version of the wording the model was given.

        Returns:
            A JSON object.
        """
        return {
            "notice_source": self.source,
            "notice_problem": self.problem,
            "notice_cost_usd": self.cost_usd,
            "prompts_version": prompts_version,
        }


class FailureNoticeWriter:
    """Asks the text model for the notice and checks it, falling back to the error line."""

    def __init__(
        self,
        generator: Generator,
        prompts: FailureNoticePrompts,
        *,
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> None:
        """Create the writer.

        Args:
            generator: The text model.
            prompts: What the model is told.
            timeout_seconds: `FAILURE_NOTICE_TIMEOUT_SECONDS`, the longest the
                call may take, the provider's retries included.
            max_output_tokens: `FAILURE_NOTICE_MAX_OUTPUT_TOKENS`.
        """
        self._generator = generator
        self._prompts = prompts
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens

    @property
    def prompts_version(self) -> str:
        """The version of the wording the model is given."""
        return self._prompts.version

    async def write(
        self, language: str, collection: str | None, *, write_by: float | None = None
    ) -> NoticeText:
        """Write the notice, or return the generic error line if the model can't.

        The model gets `FAILURE_NOTICE_TIMEOUT_SECONDS`, cut short at `write_by`,
        so the caller keeps the time it needs to send the notice whatever the
        model does. With no time left, the model isn't asked.

        Args:
            language: The language to write in, a BCP 47 tag.
            collection: The collection the user named for the post; `None` if none.
            write_by: When the wording must be ready, on the event loop's
                clock (`loop.time()`); `None` for no limit but the timeout.

        Returns:
            The notice. Never raises for a model problem.
        """
        loop = asyncio.get_running_loop()
        stop_at = loop.time() + self._timeout_seconds
        if write_by is not None:
            if write_by <= loop.time():
                return _fallback(NoticeProblem.NO_TIME_LEFT)
            stop_at = min(stop_at, write_by)
        request = GenerationRequest(
            messages=(
                Message(role="system", content=self._prompts.system),
                Message(
                    role="user",
                    content=self._prompts.input.format(
                        language=language,
                        collection=collection or self._prompts.missing_collection,
                    ),
                ),
            ),
            tool_choice="none",
            max_output_tokens=self._max_output_tokens,
        )
        try:
            async with asyncio.timeout_at(stop_at):
                result = await self._generator.generate(request)
        except TimeoutError:
            return _fallback(NoticeProblem.TIMEOUT)
        except ModelError as error:
            logger.warning("failure_notice_model_failed", extra={"error": type(error).__name__})
            return _fallback(NoticeProblem.MODEL_ERROR)
        text = result.text.strip()
        problem = _problem_of(text, result.finish_reason, collection)
        if problem is not None:
            return _fallback(problem, result.cost_usd)
        return NoticeText(text, NoticeSource.MODEL, None, result.cost_usd)


def _problem_of(text: str, finish_reason: str, collection: str | None) -> NoticeProblem | None:
    if finish_reason == "length":
        return NoticeProblem.CUT_OFF
    if not text:
        return NoticeProblem.EMPTY
    if len(text.encode()) > MAX_TEXT_BYTES:
        return NoticeProblem.TOO_LONG
    if collection is not None and collection.strip().casefold() not in text.casefold():
        return NoticeProblem.MISSES_COLLECTION
    return None


def _fallback(problem: NoticeProblem, cost_usd: float | None = None) -> NoticeText:
    """The generic error line, the one fixed message (record 0020), in English for everyone."""
    logger.warning("failure_notice_fallback", extra={"problem": problem})
    return NoticeText(EMERGENCY_ERROR_TEXT, NoticeSource.GENERIC_ERROR, problem, cost_usd)
