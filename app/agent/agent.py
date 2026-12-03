"""The response agent: understands a DM, calls tools, and writes a short answer (ARCHITECTURE §3.5).

One answer is a loop of at most `AGENT_MAX_STEPS` model calls, plus one retry
of an answer that was cut off:

1. **Tool steps.** The text model reads the conversation with the tools and
   no answer format, and calls tools or stops. Sending the format next to
   the tools made the configured model skip the tools and answer at once,
   claiming results it never searched for (SAV-38), so a tool step never
   sends it.
2. Tool calls run through `app/agent/tools.py`, which is the only way to the
   user's saves. The agent itself never queries the database.
3. **The answer step.** When the model stops calling tools, a reply that is
   already a valid answer object is taken as it is. Otherwise the model is
   asked for its answer once more, now with the answer format and with tool
   calls forbidden. The last step is always an answer step, so the loop ends
   with an answer or an explicit error.
4. The final answer is a JSON object: the user's language, a short reply in
   it, a notice when search fell back, the ids of the items to show, the ids
   of any other saves shown as extras, and `outcome`, which says whether the
   reply shows results. It is checked before it is accepted: it may list only
   items the tools returned (or the user's last results), when the turn
   searched an area it lists as results only items in that area, it must
   carry a notice when a search fell back, an answer that says it shows
   results must list them (and one that found nothing lists none), and it
   must fit in one DM. A wrong answer is sent back to the model with what was
   wrong, within the same step limit. One that lists items no tool returned,
   or whose outcome doesn't match its items, goes back to a tool step, so the
   model can search before it answers again; any other (malformed, results
   outside the area, a missing notice, too long, an unusable deletion
   question) is asked for again in the answer step, because searching again
   can't fix it and would use up the steps (SAV-55).
   Every word the user sees is the model's, in their language: the reply, the
   notice and the deletion question. There is no table of fixed wording and
   no translation call (decision record 0020). The result lines under the
   reply hold only values from the tools.
5. **A cut-off reply.** A reasoning model counts its hidden reasoning in the
   output limit. Every step sends `AGENT_REASONING_MAX_TOKENS` as the most it
   may reason, so the rest is left for the reply. A reply that still reached
   the limit with no text and no tool call (`OutputTruncatedError`), in any
   step, is asked for again in the same step, with a note to think briefly.
   An answer whose JSON was cut off (`SchemaOutputError`) is asked for again
   in the answer step, shorter and with at most `AGENT_MAX_RESULTS_PER_ANSWER`
   items. The first retry of either kind in a turn gets one call beyond the
   step limit, so a cut-off at the last step still recovers; any other uses
   the normal steps. A prose reply cut off in a tool step is dropped, not kept
   as the answer's draft. A malformed reply (`ModelResponseError`) is not
   asked again: it ends the turn with the error.
6. **Logs** hold counts and fixed reasons only, never the user's or the
   model's text: each cut-off with its finish reason and token counts, each
   refused answer with why, and the turn's total tokens and cost.

**"Delete my data".** `request_data_deletion` makes the answer the deletion
question. The model writes it in the user's language, in the answer's
`deletion` object, together with the button's label and the "done" message;
the code builds the question from those parts with the real time limit
(`app.agent.replies.deletion`). It is checked before it can be sent: its
structure in code, then whether it says the deletion can't be undone and how
many minutes the user has, by the decision model, with at least
`DELETION_WORDING_MIN_PROBABILITY`. A question that fails is written again
within the step limit and is never sent otherwise, so nothing becomes
confirmable. Only the button's fixed payload confirms, never the words. The
caller makes the question confirmable only after delivering it
(`app.agent.send.send_answer`). A successful `confirm_data_deletion` ends the
turn at once with the "done" message prepared with the question: no model call
or other tool runs after the erasure.

**Area answers (SAV-42).** When a turn searched an area, `item_ids` may
only hold items a search found in an asked area (`ToolOutcome.area_matches`).
The asked areas are those of the first step that searched one, so "Kadıköy
or Moda" searched together counts both, while a later search of another area
("İstanbul" after "Kadıköy") is a wider search: its results are not matches.
Other saves the model wants to offer, such as those of a wider search, go in
`extra_item_ids`, and the reply says they are not in the area. Extras are
shown after the matches, within the cap, and never kept for "show more".
Each result's quoted reel shows where its save is, so the grouping is visible
in every language without words of the bot's own.

**The cap.** An answer lists at most `AGENT_MAX_RESULTS_PER_ANSWER` items: the
answer format says so (`maxItems`), and so does the prompt, so the answer stays
short. The code never relies on it: only the first that many are shown. The
rest are kept in order for "show more" (`AgentAnswer.more_item_ids`): first the
items the answer listed beyond the cap, then the unshown results of the
searches the answer presents. Each item the answer lists, beyond the cap too,
belongs to the latest search that returned it, so a broad search that a
narrower one replaced adds nothing. When the answer continues the last results
without a new search ("show more"), the last results not shown yet. Each shown
item becomes a reply quoting the saved post (`app/agent/replies/answers.py`,
decision record 0004).

**Working set.** "Mark the second one as watched" needs the results the user
saw last. The caller passes them in `AgentTurn.working_set`, in the order they
were numbered, with how many were shown and the searches they came from, and
stores `AgentAnswer.working_set` and `AgentAnswer.searches` for the next turn.
The model sees the list by number and the searches with their arguments, so
"show more" lists the next ones and "only the cheap ones" repeats the search
with one more filter. Keeping it between messages is short-term memory
(`app/memory/session.py`, SAV-18).

**Profile.** The user's home area, when known, is shown to the model, so
"near home" needs no question; `set_profile` keeps it when the user tells it.

**Timing** (SAV-40). Each model call of a turn logs `agent_step_timed`: the
step's number, its kind (`tool_step` or `answer_step`), the outcome
(`tool_calls`, `reply`, or `error` with the error's class name, such as
`SchemaOutputError` for a cut-off answer) and `duration_ms`. Each tool call,
and the toolbox's own `begin_turn` and `result_cards`, logs `agent_tool_timed`
with the tool's name, or `unknown_tool` for a name that is no tool's. A tool
that returned an error to the model ends `error`. Never the arguments, the
results or the reply.
"""

import json
import logging
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeGuard

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.agent.prompts import AgentPrompts
from app.agent.replies.answers import AnswerMessages, ResultCard
from app.agent.replies.deletion import DeletionWording
from app.agent.replies.messenger import MAX_QUICK_REPLY_TITLE_CHARACTERS, MAX_TEXT_BYTES
from app.agent.tools import (
    AreaMatches,
    AvailabilityGap,
    DeletionCompletion,
    DeletionConfirmation,
    Notice,
    PlatformRecipient,
    SearchUsed,
    Toolbox,
    ToolContext,
    UserTools,
    loggable_tool_name,
)
from app.config.agent import AgentSettings
from app.logging_config import OUTCOME_ERROR, log_context, timed
from app.models.base import (
    Answer,
    Classifier,
    GenerationRequest,
    GenerationResult,
    Generator,
    Message,
    OutputSchema,
    TokenUsage,
    ToolDefinition,
    YesNoAnswer,
    YesNoQuestion,
)
from app.models.errors import OutputTruncatedError, SchemaOutputError

logger = logging.getLogger(__name__)

_ANSWER_SCHEMA_NAME = "answer"
_SECONDS_PER_MINUTE = 60
# The decision model's questions about the deletion question, by key.
_WARNS_IRREVERSIBLE = "warns_irreversible"
_STATES_TIME_LIMIT = "states_time_limit"
# Logged when a deletion question was due and the answer had no `deletion` object.
_MISSING_DELETION = "missing"
# The finish reason of a reply that hit the output limit.
_CUT_OFF_FINISH_REASON = "length"
# Timing records (`docs/development.md`, "Timing").
STEP_TIMED_EVENT = "agent_step_timed"
TOOL_TIMED_EVENT = "agent_tool_timed"
_TOOL_STEP = "tool_step"
_ANSWER_STEP = "answer_step"
_TOOL_CALLS_OUTCOME = "tool_calls"
_REPLY_OUTCOME = "reply"
_BEGIN_TURN = "begin_turn"
_RESULT_CARDS = "result_cards"


class AgentError(Exception):
    """The agent could not produce an answer. The caller sends the error message."""


class AgentStepLimitError(AgentError):
    """The model used every step without giving a valid answer.

    Attributes:
        steps: How many model calls the turn made.
        cut_offs: How many of them were cut off at the output limit.
        rejections: Why each refused answer was refused, in order, as fixed
            reason codes (`AnswerRejection`), never the answer's text.
    """

    def __init__(self, *, steps: int, cut_offs: int, rejections: Sequence[str]) -> None:
        """Create the error.

        Args:
            steps: How many model calls the turn made.
            cut_offs: How many of them were cut off at the output limit.
            rejections: The reason code of each refused answer, in order.
        """
        super().__init__(f"no valid answer within {steps} steps")
        self.steps = steps
        self.cut_offs = cut_offs
        self.rejections = tuple(rejections)


class AnswerRejection(StrEnum):
    """Why an answer was sent back to the model; logged, so never the answer's text."""

    MALFORMED = "malformed"
    UNKNOWN_ITEMS = "unknown_items"
    MISSING_NOTICE = "missing_notice"
    OUTCOME_MISMATCH = "outcome_mismatch"
    OUTSIDE_AREA = "outside_area"
    TOO_LONG = "too_long"
    DELETION_WORDING = "deletion_wording"
    DELETION_UNCLEAR = "deletion_unclear"


@dataclass(frozen=True)
class AgentTurn:
    """One message to answer.

    Attributes:
        user_id: The DM's sender, from the platform. The tools only ever read
            and change this user's saves.
        country: The sender's country from their profile (ISO 3166-1
            alpha-2); `None` if not known yet, and then the agent asks.
        text: What the user wrote.
        history: The conversation before this message, oldest first.
        working_set: The items of the user's last answer, in the order they
            were numbered, so "the second one" can be resolved.
        deletion_confirmed: This message is a tap on the deletion question's
            "Yes, delete" button: the chat worker (SAV-18) sets it only when
            `confirms_deletion(message.quick_reply_payload)` holds (record 0015,
            Q9). Without it no deletion runs, whatever the model does.
        home_area: Where the user lives, from their profile; `None` if not known.
        working_set_shown: How many of `working_set` were sent to the user;
            `None` means all of them.
        working_set_searches: The searches `working_set` came from.
        message_number: The message's number among the sender's messages, from
            ingestion. A deletion question can be confirmed only by the turn of
            the message right after it; `None` confirms none.
    """

    user_id: uuid.UUID
    country: str | None
    text: str = field(repr=False)
    history: Sequence[Message] = ()
    working_set: Sequence[uuid.UUID] = ()
    deletion_confirmed: bool = False
    home_area: str | None = field(default=None, repr=False)
    working_set_shown: int | None = None
    working_set_searches: Sequence[SearchUsed] = ()
    message_number: int | None = None


@dataclass(frozen=True)
class AgentAnswer:
    """The answer to one message.

    Attributes:
        language: The BCP 47 tag of the language the answer is in.
        messages: What to send: the intro, then the items, capped.
        notices: What the intro had to say about how results were found.
        more_item_ids: Results beyond the cap, for "show more".
        availability_gaps: Streaming availability the resolver should fetch (SAV-15).
        deletion_confirmation: Set when `messages` is the deletion question;
            plan its request with `Toolbox.deletion_request` and keep it with
            `Toolbox.keep_deletion_request` once the question was sent.
        deleted_recipients: Set when the user's data was deleted in this turn:
            where to send `messages`, read before the deletion, because the
            user's platform accounts are gone now.
        searches: The searches the results came from, for the next turn:
            this turn's searches, or the last results' searches when the
            answer lists items without a new search (e.g. "show more").
            Empty when the answer lists no items.
    """

    language: str
    messages: AnswerMessages
    notices: frozenset[Notice]
    more_item_ids: tuple[uuid.UUID, ...]
    availability_gaps: tuple[AvailabilityGap, ...]
    deletion_confirmation: DeletionConfirmation | None = None
    deleted_recipients: tuple[PlatformRecipient, ...] = ()
    searches: tuple[SearchUsed, ...] = ()

    @property
    def working_set(self) -> tuple[uuid.UUID, ...]:
        """Return every result of this answer, shown or not, in order, for the next turn."""
        shown = tuple(card.item_id for card in self.messages.results)
        return shown + self.more_item_ids


class AnswerOutcome(StrEnum):
    """What the model says its reply does, so a claim can be checked against `item_ids`.

    The model reports it in the answer, in any language the user writes, so
    the check never reads the reply's words.
    """

    RESULTS = "results"
    NO_RESULTS = "no_results"
    OTHER = "other"


class _DeletionParts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deletes: str
    warning: str
    confirm: str
    button: str
    done: str

    def wording(self) -> DeletionWording:
        return DeletionWording(
            deletes=self.deletes,
            warning=self.warning,
            confirm=self.confirm,
            button=self.button,
            done=self.done,
        )


class _FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    language: str = Field(min_length=1)
    reply: str = Field(min_length=1)
    notice: str | None
    item_ids: tuple[uuid.UUID, ...]
    extra_item_ids: tuple[uuid.UUID, ...] = ()
    outcome: AnswerOutcome
    deletion: _DeletionParts | None

    def outcome_matches_items(self) -> bool:
        if self.outcome is AnswerOutcome.RESULTS:
            return bool(self.item_ids)
        if self.outcome is AnswerOutcome.NO_RESULTS:
            return not self.item_ids
        return True

    def intro(self) -> str:
        notice = (self.notice or "").strip()
        return self.reply.strip() if not notice else f"{self.reply.strip()}\n\n{notice}"


def _answer_schema(max_results: int) -> OutputSchema:
    """The final answer's format; `item_ids` holds at most `max_results` ids."""
    return OutputSchema(
        name=_ANSWER_SCHEMA_NAME,
        schema={
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "BCP 47 tag of the reply's language.",
                },
                "reply": {"type": "string", "description": "The short reply, in that language."},
                "notice": {
                    "type": ["string", "null"],
                    "description": "Required when a tool result listed notices; otherwise null.",
                },
                "item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": max_results,
                    "description": (
                        f"At most {max_results} items to show, best first. The other "
                        "results are kept for 'show more'."
                    ),
                },
                "extra_item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": max_results,
                    "description": (
                        "Other saves shown after item_ids that do not match what the user "
                        "asked, e.g. outside the area they asked about. Usually empty."
                    ),
                },
                "outcome": {
                    "type": "string",
                    "enum": [outcome.value for outcome in AnswerOutcome],
                    "description": (
                        "results: the reply shows the items in item_ids, which is not empty. "
                        "no_results: a search found nothing that matches; item_ids is empty. "
                        "other: anything else, such as a question to the user."
                    ),
                },
                "deletion": _DELETION_SCHEMA,
            },
            "required": [
                "language",
                "reply",
                "notice",
                "item_ids",
                "extra_item_ids",
                "outcome",
                "deletion",
            ],
            "additionalProperties": False,
        },
    )


_DELETION_SCHEMA: dict[str, object] = {
    "type": ["object", "null"],
    "description": (
        "Required when a tool asked for the deletion question; otherwise null. Every part "
        "is in the user's language and has no digits."
    ),
    "properties": {
        "deletes": {
            "type": "string",
            "description": "What is deleted: all saves, their stored media, our "
            "conversation and the profile.",
        },
        "warning": {"type": "string", "description": "One sentence: it can't be undone."},
        "confirm": {
            "type": "string",
            "description": "How to confirm: tap {button} within {minutes} minutes; anything "
            "else cancels. Write {button} and {minutes} exactly once each.",
        },
        "button": {"type": "string", "description": "The confirm button's short label."},
        "done": {
            "type": "string",
            "description": "Sent after the deletion: everything is deleted, and writing "
            "again starts fresh.",
        },
    },
    "required": ["deletes", "warning", "confirm", "button", "done"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class _Rejection:
    """An answer sent back to the model: what to tell it, why, and in which step."""

    prompt: str
    reason: AnswerRejection
    needs_tools: bool


@dataclass
class _Usage:
    """What a turn's text-model calls used, for the logs."""

    calls: int = 0
    cut_offs: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, usage: TokenUsage | None, cost_usd: float | None) -> None:
        self.calls += 1
        if usage is not None:
            self.prompt_tokens += usage.prompt_tokens or 0
            self.completion_tokens += usage.completion_tokens or 0
            self.reasoning_tokens += usage.reasoning_tokens or 0
        self.cost_usd += cost_usd or 0.0

    def as_log(self) -> dict[str, object]:
        return {
            "model_calls": self.calls,
            "cut_offs": self.cut_offs,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class _Turn:
    """What one answer has gathered so far."""

    tools: UserTools
    allowed_item_ids: set[uuid.UUID]
    previous_searches: tuple[SearchUsed, ...]
    # The last results the user has not seen yet, in order, for "show more".
    previous_unshown: tuple[uuid.UUID, ...]
    searches: list[SearchUsed] = field(default_factory=list)
    # Each of this turn's searches' results, in call order, each in its own order.
    search_results: list[tuple[uuid.UUID, ...]] = field(default_factory=list)
    # The areas the user asked about: those of the first step that searched one.
    asked_areas: frozenset[str] | None = None
    # Like `search_results`, for the searches of an asked area, their results in it only.
    area_search_results: list[tuple[uuid.UUID, ...]] = field(default_factory=list)
    notices: set[Notice] = field(default_factory=set)
    availability_gaps: dict[tuple[uuid.UUID, str], AvailabilityGap] = field(default_factory=dict)
    asks_deletion_confirmation: bool = False
    usage: _Usage = field(default_factory=_Usage)
    rejections: list[AnswerRejection] = field(default_factory=list)


class ResponseAgent:
    """Answers one DM with the text model and the tools."""

    def __init__(
        self,
        *,
        generator: Generator,
        classifier: Classifier,
        toolbox: Toolbox,
        prompts: AgentPrompts,
        settings: AgentSettings,
    ) -> None:
        """Create the agent.

        Args:
            generator: The text model (DeepSeek V4.1 Flash in production).
            classifier: The decision model, which checks the deletion question.
            toolbox: The tools, bound to each sender in `answer`.
            prompts: The wording sent to the models.
            settings: The step limit, the result cap, the reply length and
                the deletion question's threshold.
        """
        self._generator = generator
        self._classifier = classifier
        self._toolbox = toolbox
        self._prompts = prompts
        self._settings = settings
        self._answer_schema = _answer_schema(settings.agent_max_results_per_answer)

    async def answer(self, turn: AgentTurn) -> AgentAnswer:
        """Answer one message.

        Args:
            turn: The message, its sender and the conversation so far.

        Returns:
            The answer to send.

        Raises:
            AgentStepLimitError: If no valid answer came within `AGENT_MAX_STEPS`
                (and the one retry of a cut-off reply).
            ModelError: If a model call failed, or a reply was malformed.
            sqlalchemy.exc.SQLAlchemyError: If the database failed behind a tool.
        """
        tools = self._toolbox.for_user(
            ToolContext(
                user_id=turn.user_id,
                country=turn.country,
                deletion_confirmed=turn.deletion_confirmed,
                message_number=turn.message_number,
            )
        )
        with timed(logger, TOOL_TIMED_EVENT, tool=_BEGIN_TURN):
            await tools.begin_turn()
        state = _Turn(
            tools=tools,
            allowed_item_ids=set(turn.working_set),
            previous_searches=tuple(turn.working_set_searches),
            previous_unshown=_unshown(turn),
        )
        messages = self._opening_messages(turn)
        definitions = tools.definitions()
        max_steps = self._settings.agent_max_steps
        limit = max_steps
        answering = False
        step = 0
        while step < limit:
            step += 1
            if step == limit and not answering:
                messages.append(Message(role="system", content=self._prompts.answer_now))
                answering = True
            try:
                result = await self._generate(
                    self._request(messages, definitions, answering=answering),
                    step=step,
                    kind=_ANSWER_STEP if answering else _TOOL_STEP,
                )
            except OutputTruncatedError as error:
                # Any step: the reasoning used the whole limit. Asked again as it was.
                state.usage.add(error.usage, error.cost_usd)
                self._log_cut_off("agent_reply_cut_off", step, answering, error)
                messages.append(Message(role="system", content=self._prompts.reply_cut_off))
                limit = _first_retry_extends(limit, max_steps, state)
                continue
            except SchemaOutputError as error:
                if not answering:
                    raise
                state.usage.add(error.usage, error.cost_usd)
                messages.append(Message(role="system", content=self._answer_cut_off()))
                limit = _first_retry_extends(limit, max_steps, state)
                self._log_cut_off("agent_answer_cut_off", step, answering, error)
                continue
            state.usage.add(result.usage, result.cost_usd)
            if result.tool_calls:
                tool_messages, completion = await self._run_tools(result, state)
                if completion is not None:
                    answer = _completed_answer(completion)
                    self._log_answer(step, answer, state)
                    return answer
                messages.extend(tool_messages)
                answering = False
                continue
            final = _parse_answer(result.structured if answering else _json_or_none(result.text))
            if final is None and not answering:
                # The model is done with the tools but wrote no answer object:
                # ask for it in the answer step, which sends the format. A draft
                # cut off at the output limit is dropped, so it isn't repeated.
                cut_off = result.finish_reason == _CUT_OFF_FINISH_REASON
                messages.extend(self._answer_step_messages("" if cut_off else result.text))
                answering = True
                continue
            rejection = await self._rejection(final, state)
            if rejection is None and final is not None:
                answer = await self._finish(final, state)
                self._log_answer(step, answer, state)
                return answer
            rejection = rejection or self._malformed()
            state.rejections.append(rejection.reason)
            logger.info(
                "agent_answer_rejected", extra={"step": step, "reason": rejection.reason.value}
            )
            messages.append(Message(role="assistant", content=result.text))
            messages.append(Message(role="system", content=rejection.prompt))
            answering = not rejection.needs_tools
        logger.warning(
            "agent_step_limit_reached",
            extra={
                "steps": step,
                "rejections": [reason.value for reason in state.rejections],
                **state.usage.as_log(),
            },
        )
        raise AgentStepLimitError(
            steps=step,
            cut_offs=state.usage.cut_offs,
            rejections=[reason.value for reason in state.rejections],
        )

    async def _generate(
        self, request: GenerationRequest, *, step: int, kind: str
    ) -> GenerationResult:
        """Ask the text model, and log how long it took and whether it called tools."""
        with timed(logger, STEP_TIMED_EVENT, step=step, kind=kind) as timer:
            result = await self._generator.generate(request)
            timer.outcome = _TOOL_CALLS_OUTCOME if result.tool_calls else _REPLY_OUTCOME
            timer.fields["tool_calls"] = len(result.tool_calls)
        return result

    def _request(
        self,
        messages: Sequence[Message],
        definitions: Sequence[ToolDefinition],
        *,
        answering: bool,
    ) -> GenerationRequest:
        """Build a tool step's request (tools, no format) or the answer step's (format, no tools).

        The answer step still lists the tools, with calls forbidden, because the
        conversation already holds tool calls and their results.
        """
        return GenerationRequest(
            messages=tuple(messages),
            output_schema=self._answer_schema if answering else None,
            tools=definitions,
            tool_choice="none" if answering else "auto",
            max_output_tokens=self._settings.agent_max_output_tokens,
            reasoning_max_tokens=self._settings.agent_reasoning_max_tokens or None,
        )

    def _answer_cut_off(self) -> str:
        return self._prompts.answer_cut_off.format(
            max_results=self._settings.agent_max_results_per_answer
        )

    def _answer_step_messages(self, draft: str) -> list[Message]:
        """Keep the model's prose reply, if any, and ask for it as an answer object."""
        messages = [Message(role="assistant", content=draft)] if draft.strip() else []
        messages.append(Message(role="system", content=self._prompts.answer_now))
        return messages

    def _opening_messages(self, turn: AgentTurn) -> list[Message]:
        system = self._prompts.system.format(
            max_results=self._settings.agent_max_results_per_answer
        )
        messages = [Message(role="system", content=system)]
        if turn.home_area is not None:
            messages.append(
                Message(
                    role="system", content=self._prompts.profile.format(home_area=turn.home_area)
                )
            )
        if turn.working_set:
            messages.extend(self._working_set_messages(turn))
        messages.extend(turn.history)
        messages.append(Message(role="user", content=turn.text))
        return messages

    def _working_set_messages(self, turn: AgentTurn) -> list[Message]:
        numbered = "\n".join(
            f"{number}. {item_id}" for number, item_id in enumerate(turn.working_set, start=1)
        )
        shown = len(turn.working_set) if turn.working_set_shown is None else turn.working_set_shown
        messages = [
            Message(
                role="system",
                content=self._prompts.working_set.format(items=numbered, shown=shown),
            )
        ]
        if turn.working_set_searches:
            searches = "\n".join(
                f"{search.tool} {json.dumps(search.arguments, ensure_ascii=False)}"
                for search in turn.working_set_searches
            )
            messages.append(
                Message(
                    role="system",
                    content=self._prompts.working_set_searches.format(searches=searches),
                )
            )
        return messages

    async def _run_tools(
        self, result: GenerationResult, state: _Turn
    ) -> tuple[list[Message], DeletionCompletion | None]:
        """Run the reply's tool calls in order; stop at once if one deleted the user."""
        messages = [Message(role="assistant", content=result.text, tool_calls=result.tool_calls)]
        area_searches: list[AreaMatches] = []
        for tool_call in result.tool_calls:
            tool = loggable_tool_name(tool_call.name)
            with log_context(tool=tool), timed(logger, TOOL_TIMED_EVENT, tool=tool) as timer:
                outcome = await state.tools.call(tool_call)
                timer.fields["offered_items"] = len(outcome.offered_item_ids)
                if outcome.is_error:
                    # The error's text goes to the model only; it may quote the user.
                    timer.outcome = OUTCOME_ERROR
            if outcome.completion is not None:
                return messages, outcome.completion
            state.allowed_item_ids.update(outcome.offered_item_ids)
            state.notices.update(outcome.notices)
            for gap in outcome.availability_gaps:
                state.availability_gaps[(gap.entity_id, gap.country)] = gap
            state.asks_deletion_confirmation |= outcome.asks_deletion_confirmation
            if outcome.search is not None:
                state.searches.append(outcome.search)
                state.search_results.append(outcome.offered_item_ids)
            if outcome.area_matches is not None:
                area_searches.append(outcome.area_matches)
            messages.append(
                Message(role="tool", content=outcome.as_json(), tool_call_id=tool_call.id)
            )
        _keep_asked_area_results(state, area_searches)
        return messages, None

    async def _rejection(self, final: _FinalAnswer | None, state: _Turn) -> _Rejection | None:
        """Check an answer; return why it is sent back, or `None` if it can be sent."""
        if final is None:
            return self._malformed()
        rejection = self._check_answer(final, state)
        if rejection is None and state.asks_deletion_confirmation:
            rejection = await self._check_deletion(final)
        return rejection

    def _malformed(self) -> _Rejection:
        return _Rejection(
            self._prompts.invalid_answer, AnswerRejection.MALFORMED, needs_tools=False
        )

    def _check_answer(self, final: _FinalAnswer, state: _Turn) -> _Rejection | None:
        """Check a well-formed final answer; return what to tell the model, or `None` if valid."""
        if not set(final.item_ids) | set(final.extra_item_ids) <= state.allowed_item_ids:
            return _Rejection(
                self._prompts.unknown_items, AnswerRejection.UNKNOWN_ITEMS, needs_tools=True
            )
        outside_area = _outside_area(final.item_ids, state)
        if outside_area:
            return _Rejection(
                self._prompts.outside_area.format(
                    item_ids=", ".join(str(item_id) for item_id in outside_area)
                ),
                AnswerRejection.OUTSIDE_AREA,
                needs_tools=False,
            )
        if state.notices and not (final.notice or "").strip():
            return _Rejection(
                self._prompts.missing_notice, AnswerRejection.MISSING_NOTICE, needs_tools=False
            )
        # The deletion question replaces the reply, so what it claims is never sent.
        if not state.asks_deletion_confirmation and not final.outcome_matches_items():
            return _Rejection(
                self._prompts.outcome_mismatch, AnswerRejection.OUTCOME_MISMATCH, needs_tools=True
            )
        if len(final.intro().encode()) > MAX_TEXT_BYTES:
            return _Rejection(
                self._prompts.answer_too_long.format(max_bytes=MAX_TEXT_BYTES),
                AnswerRejection.TOO_LONG,
                needs_tools=False,
            )
        return None

    async def _check_deletion(self, final: _FinalAnswer) -> _Rejection | None:
        """Check the deletion question: its structure in code, then its meaning.

        Raises:
            ModelError: If the decision model failed; no question is sent then.
        """
        minutes = self._confirm_minutes()
        wording = final.deletion.wording() if final.deletion is not None else None
        problem = _MISSING_DELETION if wording is None else wording.problem(minutes)
        if wording is None or problem is not None:
            logger.info("agent_deletion_wording_refused", extra={"problem": problem})
            return _Rejection(
                self._prompts.deletion_wording_invalid.format(
                    max_characters=MAX_QUICK_REPLY_TITLE_CHARACTERS
                ),
                AnswerRejection.DELETION_WORDING,
                needs_tools=False,
            )
        if await self._deletion_question_is_clear(wording.question_text(minutes), minutes):
            return None
        return _Rejection(
            self._prompts.deletion_wording_unclear.format(minutes=minutes),
            AnswerRejection.DELETION_UNCLEAR,
            needs_tools=False,
        )

    async def _deletion_question_is_clear(self, question: str, minutes: int) -> bool:
        """Ask the decision model whether the question warns and states the real time limit."""
        result = await self._classifier.decide(
            [question],
            [
                YesNoQuestion(
                    key=_WARNS_IRREVERSIBLE, instructions=self._prompts.deletion_warning_check
                ),
                YesNoQuestion(
                    key=_STATES_TIME_LIMIT,
                    instructions=self._prompts.deletion_time_limit_check.format(minutes=minutes),
                ),
            ],
        )
        answers = {
            key: result.answers.get(key) for key in (_WARNS_IRREVERSIBLE, _STATES_TIME_LIMIT)
        }
        # A check the model did not answer refuses the question, whatever the threshold.
        unanswered = sorted(key for key, answer in answers.items() if not _is_yes_no(answer))
        probabilities = {
            key: answer.probability_yes for key, answer in answers.items() if _is_yes_no(answer)
        }
        threshold = self._settings.deletion_wording_min_probability
        clear = not unanswered and all(p >= threshold for p in probabilities.values())
        # Probabilities only: the question itself is the model's text.
        logger.info(
            "agent_deletion_wording_checked",
            extra={**probabilities, "unanswered": unanswered, "clear": clear},
        )
        return clear

    async def _finish(self, final: _FinalAnswer, state: _Turn) -> AgentAnswer:
        if state.asks_deletion_confirmation and final.deletion is not None:
            return self._deletion_question(final.language, final.deletion.wording())
        with timed(logger, TOOL_TIMED_EVENT, tool=_RESULT_CARDS):
            cards = await state.tools.result_cards((*final.item_ids, *final.extra_item_ids))
        listed = set(final.item_ids)
        matches = [card for card in cards if card.item_id in listed]
        extras = [card for card in cards if card.item_id not in listed]
        cap = self._settings.agent_max_results_per_answer
        shown = (*matches[:cap], *extras[: max(cap - len(matches), 0)])
        searches = (tuple(state.searches) or state.previous_searches) if cards else ()
        return AgentAnswer(
            language=final.language,
            messages=AnswerMessages(intro=final.intro(), results=shown),
            notices=frozenset(state.notices),
            more_item_ids=_more_item_ids(shown, matches, state),
            availability_gaps=tuple(state.availability_gaps.values()),
            searches=searches,
        )

    def _deletion_question(self, language: str, wording: DeletionWording) -> AgentAnswer:
        """Ask the model's deletion question, and keep its "done" message for after the erasure."""
        question = wording.question(self._confirm_minutes())
        return AgentAnswer(
            language=language,
            messages=AnswerMessages(
                intro=question.text, results=(), intro_quick_replies=question.quick_replies
            ),
            notices=frozenset(),
            more_item_ids=(),
            availability_gaps=(),
            deletion_confirmation=DeletionConfirmation(
                language=language, done_text=wording.done_text()
            ),
        )

    def _confirm_minutes(self) -> int:
        return math.ceil(self._settings.data_deletion_confirm_seconds / _SECONDS_PER_MINUTE)

    def _log_cut_off(
        self,
        event: str,
        step: int,
        answering: bool,
        error: OutputTruncatedError | SchemaOutputError,
    ) -> None:
        """Log a cut-off reply with its finish reason and counts; never its text."""
        usage = error.usage
        logger.warning(
            event,
            extra={
                "step": step,
                "answer_step": answering,
                "finish_reason": error.finish_reason,
                "completion_tokens": usage.completion_tokens if usage else None,
                "reasoning_tokens": usage.reasoning_tokens if usage else None,
                "max_output_tokens": self._settings.agent_max_output_tokens,
                "reasoning_max_tokens": self._settings.agent_reasoning_max_tokens,
            },
        )

    def _log_answer(self, steps: int, answer: AgentAnswer, state: _Turn) -> None:
        # Counts and names only: a turn can end with the user deleted (record 0015).
        logger.info(
            "agent_answered",
            extra={
                "prompts_version": self._prompts.version,
                "steps": steps,
                "results": len(answer.messages.results),
                "more_results": len(answer.more_item_ids),
                "notices": sorted(answer.notices),
                "language": answer.language,
                "rejections": [reason.value for reason in state.rejections],
                **state.usage.as_log(),
            },
        )


def _first_retry_extends(limit: int, max_steps: int, state: _Turn) -> int:
    """Count a cut-off; the turn's first one gets one call beyond the step limit."""
    state.usage.cut_offs += 1
    return limit + 1 if limit == max_steps else limit


def _is_yes_no(answer: Answer | None) -> TypeGuard[YesNoAnswer]:
    """Tell whether the decision model answered a yes/no question at all."""
    return isinstance(answer, YesNoAnswer)


def _unshown(turn: AgentTurn) -> tuple[uuid.UUID, ...]:
    """Return the last results the user was not shown yet, in order."""
    shown = len(turn.working_set) if turn.working_set_shown is None else turn.working_set_shown
    return tuple(turn.working_set[shown:])


def _keep_asked_area_results(state: _Turn, area_searches: Sequence[AreaMatches]) -> None:
    """Keep one step's area searches that searched an asked area.

    The first step that searched an area names the asked areas. A later search
    of another area is the model widening it, so its results are never matches.
    """
    if not area_searches:
        return
    if state.asked_areas is None:
        state.asked_areas = frozenset(search.area for search in area_searches)
    state.area_search_results.extend(
        search.item_ids for search in area_searches if search.area in state.asked_areas
    )


def _outside_area(item_ids: Sequence[uuid.UUID], state: _Turn) -> list[uuid.UUID]:
    """Return the listed items no search found in the area, when the turn searched one."""
    if state.asked_areas is None:
        return []
    in_area = {item_id for results in state.area_search_results for item_id in results}
    return [item_id for item_id in item_ids if item_id not in in_area]


def _more_item_ids(
    shown: Sequence[ResultCard], matches: Sequence[ResultCard], state: _Turn
) -> tuple[uuid.UUID, ...]:
    """Return the results kept for "show more", in order; none when nothing is shown.

    First the matches the answer listed beyond the cap, then the results it did
    not show: those of the searches the answer presents, judged by every match
    it listed, beyond the cap too (`_presented_results`); or, when the turn ran
    no search and the answer continues the last results, the last results not
    shown yet. After an area search, only results in the area count, so
    extras, wider searches and the last results never come back as more
    matches.
    """
    if not shown:
        return ()
    shown_ids = [card.item_id for card in shown]
    match_ids = [card.item_id for card in matches]
    beyond_cap_ids = [item_id for item_id in match_ids if item_id not in shown_ids]
    searched = state.area_search_results or state.search_results
    pool: Sequence[uuid.UUID] = _presented_results(match_ids, searched)
    continues_last_results = bool(match_ids) and set(match_ids) <= set(state.previous_unshown)
    if not pool and not state.searches and continues_last_results:
        pool = state.previous_unshown
    candidates = beyond_cap_ids + list(pool)
    return tuple(item_id for item_id in dict.fromkeys(candidates) if item_id not in shown_ids)


def _presented_results(
    listed_ids: Sequence[uuid.UUID], search_results: Sequence[tuple[uuid.UUID, ...]]
) -> tuple[uuid.UUID, ...]:
    """Return the results of the searches the answer presents, in call order.

    Each listed item belongs to the latest search that returned it, so a broad
    search that a narrower one replaced ("everything", then "restaurants")
    adds nothing; an answer drawn from two searches keeps both.
    """
    presented: set[int] = set()
    for item_id in listed_ids:
        latest = next(
            (
                index
                for index in reversed(range(len(search_results)))
                if item_id in search_results[index]
            ),
            None,
        )
        if latest is not None:
            presented.add(latest)
    ordered = (item_id for index in sorted(presented) for item_id in search_results[index])
    return tuple(dict.fromkeys(ordered))


def _json_or_none(text: str) -> object:
    """Read a tool step's reply as JSON; `None` when it is prose."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def _parse_answer(candidate: object) -> _FinalAnswer | None:
    """Return the answer object if it follows the answer format, else `None`."""
    try:
        return _FinalAnswer.model_validate(candidate)
    except ValidationError:
        return None


def _completed_answer(completion: DeletionCompletion) -> AgentAnswer:
    """End a turn in which the user's data was deleted, with the prepared "done" message."""
    return AgentAnswer(
        language=completion.language,
        messages=AnswerMessages(intro=completion.done_text, results=()),
        notices=frozenset(),
        more_item_ids=(),
        availability_gaps=(),
        deleted_recipients=completion.recipients,
    )
