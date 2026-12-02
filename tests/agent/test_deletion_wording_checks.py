"""The response agent checks the model's deletion question before it can be sent (SAV-55).

The text model writes the question in the user's language (decision record
0020). The code checks its structure, and the decision model whether it says
the deletion can't be undone and how many minutes the user has. A question
that fails is written again within the step limit and never sent otherwise.
Both models are scripted fakes.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every name and id is synthetic.
"""

import logging
from collections.abc import AsyncIterator, Sequence

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.agent import AgentStepLimitError, AgentTurn
from app.agent.prompts import AGENT_PROMPTS
from app.agent.tools import REQUEST_DATA_DELETION_TOOL
from app.models.base import ContentPart, DecisionResult, Question, YesNoAnswer, YesNoQuestion
from app.models.errors import ModelUnavailableError
from tests.agent.agent_support import (
    CONFIRM_MINUTES,
    DELETION_WORDING_MIN_PROBABILITY,
    MAX_STEPS,
    STATES_TIME_LIMIT,
    WARNS_IRREVERSIBLE,
    agent_settings,
    build_agent,
    clear_deletion_wording,
    deletion_answer,
    deletion_wording,
    final_answer,
    tool_calls,
)
from tests.agent.retrieval_support import Saves, seed_saves
from tests.pipeline.support import ScriptedClassifier

REQUEST = tool_calls((REQUEST_DATA_DELETION_TOOL, {}))


@pytest.fixture
async def saves(session_factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[Saves]:
    async with session_factory() as session, session.begin():
        saves = await seed_saves(session)
    yield saves


def turn(saves: Saves, text: str = "lösch meine Daten") -> AgentTurn:
    return AgentTurn(user_id=saves.user.id, country="DE", text=text)


def correction(under_test_requests: list[object], index: int) -> str:
    request = under_test_requests[index]
    return str(request.messages[-1].content)  # type: ignore[attr-defined]


async def test_the_decision_model_reads_the_question_with_the_real_time_limit(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    under_test = build_agent(session_factory, [REQUEST, deletion_answer("de")])

    answer = await under_test.agent.answer(turn(saves))

    ((state, questions),) = under_test.classifier.calls
    assert state == (deletion_wording("de").question_text(CONFIRM_MINUTES),)
    assert str(CONFIRM_MINUTES) in str(state[0])
    assert [question.key for question in questions] == [WARNS_IRREVERSIBLE, STATES_TIME_LIMIT]
    time_limit = questions[1]
    assert isinstance(time_limit, YesNoQuestion)
    assert f"{CONFIRM_MINUTES} minutes" in time_limit.instructions
    assert answer.deletion_confirmation is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"confirm": "Tippe bald auf {button}."},
        {"warning": "Nach 5 Minuten ist alles weg."},
        {"button": "Ja, wirklich alles löschen bitte"},
        {"done": ""},
    ],
    ids=["no time limit", "own number", "long button", "no done message"],
)
async def test_a_question_that_breaks_its_structure_is_written_again_without_a_search(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves, changes: dict[str, str]
) -> None:
    under_test = build_agent(
        session_factory, [REQUEST, deletion_answer("de", **changes), deletion_answer("de")]
    )

    answer = await under_test.agent.answer(turn(saves))

    assert answer.messages.intro == deletion_wording("de").question_text(CONFIRM_MINUTES)
    retry = under_test.generator.requests[2]
    assert retry.output_schema is not None and retry.tool_choice == "none"
    assert "`deletion`" in correction(under_test.generator.requests, 2)
    # Only the accepted question went to the decision model.
    assert len(under_test.classifier.calls) == 1


async def test_an_answer_without_a_deletion_question_is_written_again(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    under_test = build_agent(
        session_factory, [REQUEST, final_answer("de", "Okay."), deletion_answer("de")]
    )

    answer = await under_test.agent.answer(turn(saves))

    assert answer.deletion_confirmation is not None
    assert "`deletion`" in correction(under_test.generator.requests, 2)


@pytest.mark.parametrize("unclear", [WARNS_IRREVERSIBLE, STATES_TIME_LIMIT])
async def test_a_question_the_decision_model_finds_unclear_is_written_again(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves, unclear: str
) -> None:
    answers = clear_deletion_wording()
    below = DELETION_WORDING_MIN_PROBABILITY - 0.01
    answers[unclear] = YesNoAnswer(probability_yes=below, confidence=None)
    classifier = ScriptedClassifier(extra_answers=answers)
    under_test = build_agent(
        session_factory,
        [REQUEST, *[deletion_answer("de")] * (MAX_STEPS - 1)],
        classifier=classifier,
    )

    with pytest.raises(AgentStepLimitError) as raised:
        await under_test.agent.answer(turn(saves))

    # Never sent: every try was refused, and the turn ends with the error message.
    assert raised.value.rejections == ("deletion_unclear",) * (MAX_STEPS - 1)
    unclear_prompt = AGENT_PROMPTS.deletion_wording_unclear.format(minutes=CONFIRM_MINUTES)
    assert correction(under_test.generator.requests, 2) == unclear_prompt


async def test_a_question_at_the_threshold_is_clear(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    classifier = ScriptedClassifier(
        extra_answers=clear_deletion_wording(DELETION_WORDING_MIN_PROBABILITY)
    )
    under_test = build_agent(
        session_factory, [REQUEST, deletion_answer("de")], classifier=classifier
    )

    answer = await under_test.agent.answer(turn(saves))

    assert answer.deletion_confirmation is not None


async def test_an_unanswered_check_counts_as_unclear(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    classifier = ScriptedClassifier(
        extra_answers=clear_deletion_wording(), unanswered={STATES_TIME_LIMIT}
    )
    under_test = build_agent(
        session_factory,
        [REQUEST, *[deletion_answer("de")] * (MAX_STEPS - 1)],
        classifier=classifier,
    )

    with pytest.raises(AgentStepLimitError):
        await under_test.agent.answer(turn(saves))


async def test_a_failing_decision_model_sends_no_question(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    outage = ModelUnavailableError("synthetic outage", operation="decide", model="fake/decision")

    class FailingClassifier(ScriptedClassifier):
        async def decide(
            self, state: Sequence[ContentPart], questions: Sequence[Question]
        ) -> DecisionResult:
            raise outage

    under_test = build_agent(
        session_factory, [REQUEST, deletion_answer("de")], classifier=FailingClassifier()
    )

    with pytest.raises(ModelUnavailableError) as raised:
        await under_test.agent.answer(turn(saves))

    assert raised.value is outage


async def test_the_checks_log_reasons_and_probabilities_but_no_text(
    session_factory: async_sessionmaker[AsyncSession],
    saves: Saves,
    caplog: pytest.LogCaptureFixture,
) -> None:
    under_test = build_agent(
        session_factory,
        [REQUEST, deletion_answer("de", confirm="ohne Platzhalter"), deletion_answer("de")],
    )

    with caplog.at_level(logging.INFO, logger="app.agent.agent"):
        await under_test.agent.answer(turn(saves))

    (refused,) = [r for r in caplog.records if r.message == "agent_deletion_wording_refused"]
    assert refused.__dict__["problem"] == "bad_placeholders"
    (checked,) = [r for r in caplog.records if r.message == "agent_deletion_wording_checked"]
    assert checked.__dict__["clear"] is True
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    for text in deletion_wording("de").__dict__.values():
        assert text not in logged
    assert "ohne Platzhalter" not in logged


class EmptyClassifier(ScriptedClassifier):
    """A decision model whose result has no answer for any question."""

    async def decide(
        self, state: Sequence[ContentPart], questions: Sequence[Question]
    ) -> DecisionResult:
        self.calls.append((tuple(state), tuple(questions)))
        return DecisionResult(answers={}, model="fake/decision", cost_usd=None)


@pytest.mark.parametrize("threshold", [0.0, 0.01])
@pytest.mark.parametrize(
    "classifier_type",
    [ScriptedClassifier, EmptyClassifier],
    ids=["unanswered", "missing"],
)
async def test_a_question_the_decision_model_did_not_judge_is_refused_at_any_threshold(
    session_factory: async_sessionmaker[AsyncSession],
    saves: Saves,
    classifier_type: type[ScriptedClassifier],
    threshold: float,
) -> None:
    # SAV-55 review: at a threshold of 0, a question with no warning and no
    # deadline passed because both unanswered checks counted as 0 >= 0. The
    # settings now refuse 0; the agent refuses unanswered checks even so.
    classifier = classifier_type()
    settings = agent_settings().model_copy(update={"deletion_wording_min_probability": threshold})
    unsafe = deletion_answer("de", warning="Okay.", confirm="Tippe {button}, {minutes} egal.")
    under_test = build_agent(
        session_factory,
        [REQUEST, *[unsafe] * (MAX_STEPS - 1)],
        classifier=classifier,
        settings_object=settings,
    )

    with pytest.raises(AgentStepLimitError) as raised:
        await under_test.agent.answer(turn(saves))

    assert raised.value.rejections == ("deletion_unclear",) * (MAX_STEPS - 1)
    assert len(classifier.calls) == MAX_STEPS - 1
