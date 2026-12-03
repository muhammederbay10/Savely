"""Builds the response agent on fake models and a test database.

The text model is a `FakeGenerator`: each test scripts the tool calls and the
final answer, so the agent's loop and the tools run for real, offline.
"""

import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.agent import AnswerOutcome, ResponseAgent
from app.agent.deletion_requests import DeletionRequests, PendingDeletion
from app.agent.prompts import AGENT_PROMPTS
from app.agent.replies.deletion import DeletionWording
from app.agent.search.retrieval import HybridRetriever
from app.agent.tools import Toolbox
from app.config.agent import AgentSettings
from app.db.deletion import ProviderAccountDeleter, UserDataEraser, UserDataOutsidePostgres
from app.models.base import (
    Answer,
    GenerationRequest,
    GenerationResult,
    Generator,
    TokenUsage,
    ToolCall,
    YesNoAnswer,
)
from app.models.errors import ModelError, OutputTruncatedError, SchemaOutputError
from app.models.fakes import FakeEmbedder, FakeGenerator
from app.pipeline.vocabulary.corrections import ItemCorrection
from app.pipeline.vocabulary.normalize import Normalizer
from app.types.registry import CONTENT_TYPES
from tests.agent.retrieval_support import build_retriever
from tests.database import TEST_EMBEDDING_DIMENSION
from tests.pipeline.harness import RULES
from tests.pipeline.support import TEST_PROMPTS as PIPELINE_PROMPTS
from tests.pipeline.support import ScriptedClassifier

TEXT_MODEL = "fake/text"
MAX_STEPS = 5
MAX_RESULTS = 5
CONFIRM_SECONDS = 600
CONFIRM_MINUTES = CONFIRM_SECONDS // 60
REVIEW_MIN_USERS = 2
OUTPUT_TOKENS = 400
REASONING_TOKENS = 150
DELETION_WORDING_MIN_PROBABILITY = 0.8
# The decision model's questions about the deletion question (`app.agent.agent`).
WARNS_IRREVERSIBLE = "warns_irreversible"
STATES_TIME_LIMIT = "states_time_limit"
TURN_TIME = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


@dataclass
class FakeClock:
    """A clock that only moves when a test moves it."""

    now: datetime = TURN_TIME

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@dataclass
class MemoryDeletionRequests(DeletionRequests):
    """Pending deletion requests in memory, with the same rules as the Redis store."""

    requests: dict[uuid.UUID, PendingDeletion] = field(default_factory=dict)
    used_up: dict[uuid.UUID, int] = field(default_factory=dict)

    async def save(self, user_id: uuid.UUID, pending: PendingDeletion, now: datetime) -> None:
        if pending.deadline <= now or self.used_up.get(user_id, 0) >= pending.awaited_message:
            return
        kept = self.requests.get(user_id)
        if kept is not None and (kept.awaited_message, kept.deadline) >= (
            pending.awaited_message,
            pending.deadline,
        ):
            return
        self.requests[user_id] = pending

    async def take(self, user_id: uuid.UUID, message_number: int) -> PendingDeletion | None:
        pending = self.requests.get(user_id)
        if pending is None or pending.awaited_message != message_number:
            return None
        self.used_up[user_id] = message_number
        return self.requests.pop(user_id)


def agent_settings(**overrides: float) -> AgentSettings:
    values: dict[str, float] = {
        "agent_max_steps": MAX_STEPS,
        "agent_max_results_per_answer": MAX_RESULTS,
        "agent_max_output_tokens": OUTPUT_TOKENS,
        "agent_reasoning_max_tokens": REASONING_TOKENS,
        "vocab_alias_review_min_users": REVIEW_MIN_USERS,
        "data_deletion_confirm_seconds": CONFIRM_SECONDS,
        "deletion_wording_min_probability": DELETION_WORDING_MIN_PROBABILITY,
    }
    return AgentSettings(_env_file=None, **{**values, **overrides})  # type: ignore[arg-type]


def tool_calls(*calls: tuple[str, Mapping[str, object]]) -> GenerationResult:
    """A model reply that only calls tools."""
    return GenerationResult(
        text="",
        structured=None,
        tool_calls=tuple(
            ToolCall(id=f"call-{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(calls)
        ),
        finish_reason="tool_calls",
        model=TEXT_MODEL,
    )


def final_answer(
    language: str,
    reply: str,
    item_ids: Sequence[uuid.UUID] = (),
    notice: str | None = None,
    outcome: AnswerOutcome | None = None,
    deletion: Mapping[str, str] | None = None,
) -> GenerationResult:
    """A model reply with the final answer.

    Without an `outcome`, it is `results` when items are listed and
    `no_results` when none are.
    """
    if outcome is None:
        outcome = AnswerOutcome.RESULTS if item_ids else AnswerOutcome.NO_RESULTS
    structured = {
        "language": language,
        "reply": reply,
        "notice": notice,
        "item_ids": [str(item_id) for item_id in item_ids],
        "outcome": outcome.value,
        "deletion": None if deletion is None else dict(deletion),
    }
    return structured_reply(structured)


def deletion_parts(language: str) -> dict[str, str]:
    """The deletion question's parts as the model writes them in `language`; all synthetic."""
    return {
        "deletes": f"{language}: all your saves, their media, our chat and your profile go.",
        "warning": f"{language}: this can't be undone.",
        "confirm": f"{language}: tap «{{button}}» within {{minutes}} minutes; else it stops.",
        "button": f"{language}: yes, delete",
        "done": f"{language}: everything is deleted; write again to start fresh.",
    }


def deletion_answer(language: str, **changed: str) -> GenerationResult:
    """The model's final answer after `request_data_deletion`, with its deletion question."""
    return final_answer(
        language, f"{language}: …", deletion={**deletion_parts(language), **changed}
    )


def deletion_wording(language: str) -> DeletionWording:
    """`deletion_parts` as the agent reads them."""
    return DeletionWording(**deletion_parts(language))


def reasoning_exhausted() -> OutputTruncatedError:
    """What the client raises when the hidden reasoning used the whole output limit."""
    return OutputTruncatedError(
        operation="generate",
        model=TEXT_MODEL,
        finish_reason="length",
        usage=TokenUsage(
            prompt_tokens=900, completion_tokens=OUTPUT_TOKENS, reasoning_tokens=OUTPUT_TOKENS
        ),
        cost_usd=0.0002,
    )


def clear_deletion_wording(probability: float = 0.95) -> dict[str, Answer]:
    """The decision model's answers that find the warning and the time limit."""
    return {
        WARNS_IRREVERSIBLE: YesNoAnswer(probability_yes=probability, confidence=None),
        STATES_TIME_LIMIT: YesNoAnswer(probability_yes=probability, confidence=None),
    }


def text_reply(text: str, finish_reason: str = "stop") -> GenerationResult:
    """A model reply in prose, with no tool calls and no answer object."""
    return GenerationResult(
        text=text, structured=None, tool_calls=(), finish_reason=finish_reason, model=TEXT_MODEL
    )


def cut_off_answer() -> SchemaOutputError:
    """What the model client raises when the answer step's JSON was cut off at the output limit."""
    return SchemaOutputError(
        f"generate with {TEXT_MODEL} did not return a JSON object for schema 'answer'",
        operation="generate",
        model=TEXT_MODEL,
    )


def partial_json_cut_off() -> SchemaOutputError:
    """What the client raises when the answer's JSON was cut off at the limit, with its counts."""
    return SchemaOutputError(
        f"generate with {TEXT_MODEL} did not return a JSON object for schema 'answer'",
        operation="generate",
        model=TEXT_MODEL,
        finish_reason="length",
        usage=TokenUsage(prompt_tokens=700, completion_tokens=OUTPUT_TOKENS, reasoning_tokens=250),
        cost_usd=0.0003,
    )


def structured_reply(structured: Mapping[str, object]) -> GenerationResult:
    return GenerationResult(
        text=json.dumps(structured, ensure_ascii=False),
        structured=structured,
        tool_calls=(),
        finish_reason="stop",
        model=TEXT_MODEL,
    )


def tool_results(request: GenerationRequest) -> list[dict[str, object]]:
    """The JSON of every tool result the model was shown in a request."""
    return [
        json.loads(str(message.content)) for message in request.messages if message.role == "tool"
    ]


@dataclass
class AgentUnderTest:
    agent: ResponseAgent
    generator: FakeGenerator
    classifier: ScriptedClassifier
    toolbox: Toolbox


def build_agent(
    sessions: async_sessionmaker[AsyncSession],
    script: Sequence[GenerationResult | ModelError],
    *,
    retriever: HybridRetriever | None = None,
    classifier: ScriptedClassifier | None = None,
    deletion_requests: DeletionRequests | None = None,
    outside_postgres: Sequence[UserDataOutsidePostgres] = (),
    provider_accounts: ProviderAccountDeleter | None = None,
    clock: Callable[[], datetime] | None = None,
    wrap_generator: Callable[[FakeGenerator], Generator] | None = None,
    settings_object: AgentSettings | None = None,
    **settings: float,
) -> AgentUnderTest:
    """The agent with real tools on the test database and a scripted text model.

    The decision model finds every deletion question clear unless the test
    passes a `classifier` of its own.
    """
    generator = FakeGenerator(script)
    vocabulary_classifier = classifier or ScriptedClassifier(extra_answers=clear_deletion_wording())
    toolbox = build_toolbox(
        sessions,
        retriever=retriever or build_retriever(),
        classifier=vocabulary_classifier,
        deletion_requests=deletion_requests or MemoryDeletionRequests(),
        outside_postgres=outside_postgres,
        provider_accounts=provider_accounts,
        clock=clock or FakeClock(),
    )
    agent = ResponseAgent(
        generator=wrap_generator(generator) if wrap_generator else generator,
        classifier=vocabulary_classifier,
        toolbox=toolbox,
        prompts=AGENT_PROMPTS,
        settings=settings_object or agent_settings(**settings),
    )
    return AgentUnderTest(
        agent=agent, generator=generator, classifier=vocabulary_classifier, toolbox=toolbox
    )


def build_toolbox(
    sessions: async_sessionmaker[AsyncSession],
    *,
    retriever: HybridRetriever,
    classifier: ScriptedClassifier,
    deletion_requests: DeletionRequests,
    outside_postgres: Sequence[UserDataOutsidePostgres] = (),
    provider_accounts: ProviderAccountDeleter | None = None,
    clock: Callable[[], datetime],
) -> Toolbox:
    """The real tools on the test database, with offline vocabulary corrections."""
    normalizer = Normalizer(
        sessions,
        classifier,
        FakeEmbedder(dimensions=TEST_EMBEDDING_DIMENSION),
        PIPELINE_PROMPTS,
        RULES,
    )
    return Toolbox(
        sessions=sessions,
        retriever=retriever,
        corrections=ItemCorrection(
            sessions,
            normalizer,
            CONTENT_TYPES,
            alias_min_probability=RULES.alias_min_probability,
            review_min_users=REVIEW_MIN_USERS,
        ),
        registry=CONTENT_TYPES,
        deletion_requests=deletion_requests,
        eraser=UserDataEraser(sessions, outside_postgres, provider_accounts),
        deletion_window=timedelta(seconds=CONFIRM_SECONDS),
        now=clock,
    )
