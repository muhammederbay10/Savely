"""Hidden reasoning that uses up the output limit, in any step (SAV-55).

In the live session of 30 Nov 2026 the text model spent the whole
`AGENT_MAX_OUTPUT_TOKENS` on hidden reasoning, on a normal tool step too:
`finish_reason` `length`, no text and no tool call. The client reports that as
`OutputTruncatedError`; the agent asks again, within its bounded steps, and a
malformed reply stays an error of its own.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
Every name and id is synthetic.
"""

import logging
from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.agent import AgentStepLimitError, AgentTurn
from app.agent.prompts import AGENT_PROMPTS
from app.agent.tools import SEARCH_ITEMS_TOOL
from app.models.base import GenerationRequest
from app.models.errors import ModelResponseError
from tests.agent.agent_support import (
    MAX_STEPS,
    OUTPUT_TOKENS,
    REASONING_TOKENS,
    build_agent,
    final_answer,
    partial_json_cut_off,
    reasoning_exhausted,
    tool_calls,
)
from tests.agent.retrieval_support import Saves, seed_saves
from tests.live.test_response_agent_live import env_example_agent_settings

SEARCH_EVERYTHING = tool_calls((SEARCH_ITEMS_TOOL, {}))
UNCLEAR_MESSAGE = "Gave a synthetic thing"


@pytest.fixture
async def saves(session_factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[Saves]:
    async with session_factory() as session, session.begin():
        saves = await seed_saves(session)
    yield saves


def turn(saves: Saves, text: str = UNCLEAR_MESSAGE) -> AgentTurn:
    return AgentTurn(user_id=saves.user.id, country="US", text=text)


def is_tool_step(request: GenerationRequest) -> bool:
    return request.output_schema is None and request.tool_choice == "auto"


def asked_again(request: GenerationRequest) -> bool:
    return any(
        message.role == "system" and message.content == AGENT_PROMPTS.reply_cut_off
        for message in request.messages
    )


async def test_a_tool_step_cut_off_by_its_reasoning_is_asked_again(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [reasoning_exhausted(), SEARCH_EVERYTHING, final_answer("en", "Your latest save:", [car])],
    )

    answer = await under_test.agent.answer(turn(saves))

    assert [card.item_id for card in answer.messages.results] == [car]
    first, retry, _ = under_test.generator.requests
    assert is_tool_step(first) and is_tool_step(retry)
    assert not asked_again(first)
    assert asked_again(retry)


async def test_an_answer_step_cut_off_by_its_reasoning_is_asked_again(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [
            SEARCH_EVERYTHING,
            tool_calls(),
            reasoning_exhausted(),
            final_answer("en", "Your latest save:", [car]),
        ],
        agent_max_steps=3,
    )

    answer = await under_test.agent.answer(turn(saves, "what did I save?"))

    assert [card.item_id for card in answer.messages.results] == [car]
    # The cut-off came at the last step, the answer step; its retry is one call beyond.
    assert len(under_test.generator.requests) == 4
    assert under_test.generator.requests[-1].output_schema is not None
    assert asked_again(under_test.generator.requests[-1])


async def test_cut_off_replies_stay_within_the_step_limit_and_its_one_retry(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    under_test = build_agent(session_factory, [reasoning_exhausted()] * (MAX_STEPS + 1))

    with pytest.raises(AgentStepLimitError):
        await under_test.agent.answer(turn(saves))

    assert len(under_test.generator.requests) == MAX_STEPS + 1


async def test_every_step_sends_the_output_limit_and_the_reasoning_budget(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory, [SEARCH_EVERYTHING, final_answer("en", "Your latest save:", [car])]
    )

    await under_test.agent.answer(turn(saves, "what did I save?"))

    assert [
        (request.max_output_tokens, request.reasoning_max_tokens)
        for request in under_test.generator.requests
    ] == [(OUTPUT_TOKENS, REASONING_TOKENS)] * 2


async def test_no_reasoning_budget_is_sent_when_it_is_off(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [SEARCH_EVERYTHING, final_answer("en", "Your latest save:", [car])],
        agent_reasoning_max_tokens=0,
    )

    await under_test.agent.answer(turn(saves, "what did I save?"))

    assert [request.reasoning_max_tokens for request in under_test.generator.requests] == [
        None,
        None,
    ]


async def test_a_malformed_reply_is_still_an_error_and_not_asked_again(
    session_factory: async_sessionmaker[AsyncSession], saves: Saves
) -> None:
    malformed = ModelResponseError(
        "generate with fake/text failed: the reply's message has no text and no tool calls",
        operation="generate",
        model="fake/text",
    )
    under_test = build_agent(session_factory, [malformed])

    with pytest.raises(ModelResponseError) as raised:
        await under_test.agent.answer(turn(saves))

    assert raised.value is malformed
    assert len(under_test.generator.requests) == 1


async def test_a_cut_off_is_logged_with_counts_and_no_text(
    session_factory: async_sessionmaker[AsyncSession],
    saves: Saves,
    caplog: pytest.LogCaptureFixture,
) -> None:
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [reasoning_exhausted(), SEARCH_EVERYTHING, final_answer("en", "Your latest save:", [car])],
    )

    with caplog.at_level(logging.INFO, logger="app.agent.agent"):
        await under_test.agent.answer(turn(saves))

    (cut_off,) = [record for record in caplog.records if record.message == "agent_reply_cut_off"]
    assert cut_off.__dict__["step"] == 1
    assert cut_off.__dict__["answer_step"] is False
    assert cut_off.__dict__["finish_reason"] == "length"
    assert cut_off.__dict__["completion_tokens"] == OUTPUT_TOKENS
    assert cut_off.__dict__["reasoning_tokens"] == OUTPUT_TOKENS
    (answered,) = [record for record in caplog.records if record.message == "agent_answered"]
    assert answered.__dict__["cut_offs"] == 1
    assert answered.__dict__["completion_tokens"] >= OUTPUT_TOKENS
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    assert UNCLEAR_MESSAGE not in logged
    assert "Your latest save:" not in logged


async def test_partial_json_cut_off_is_logged_and_counted_once_with_its_usage(
    session_factory: async_sessionmaker[AsyncSession],
    saves: Saves,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # SAV-55 review: an answer whose JSON was cut off at the limit lost its finish
    # reason, tokens and charge, so the turn's totals left out its expensive call.
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [
            SEARCH_EVERYTHING,
            tool_calls(),
            partial_json_cut_off(),
            final_answer("en", "Your latest save:", [car]),
        ],
    )

    with caplog.at_level(logging.INFO, logger="app.agent.agent"):
        await under_test.agent.answer(turn(saves, "what did I save?"))

    (cut_off,) = [r for r in caplog.records if r.message == "agent_answer_cut_off"]
    assert cut_off.__dict__["step"] == 3
    assert cut_off.__dict__["finish_reason"] == "length"
    assert cut_off.__dict__["completion_tokens"] == OUTPUT_TOKENS
    assert cut_off.__dict__["reasoning_tokens"] == 250
    (answered,) = [r for r in caplog.records if r.message == "agent_answered"]
    assert answered.__dict__["model_calls"] == 4
    assert answered.__dict__["cut_offs"] == 1
    assert answered.__dict__["completion_tokens"] == OUTPUT_TOKENS
    assert answered.__dict__["reasoning_tokens"] == 250
    assert answered.__dict__["prompt_tokens"] == 700
    assert answered.__dict__["cost_usd"] == pytest.approx(0.0003)
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    assert "Your latest save:" not in logged


async def test_the_live_checks_environment_overrides_reach_the_requests(
    session_factory: async_sessionmaker[AsyncSession],
    saves: Saves,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The no-budget comparison of the live check: `AGENT_REASONING_MAX_TOKENS=0`
    # in the environment must send no reasoning budget at all.
    monkeypatch.setenv("AGENT_REASONING_MAX_TOKENS", "0")
    monkeypatch.setenv("DELETION_WORDING_MIN_PROBABILITY", "0.99")
    effective = env_example_agent_settings()
    car = saves.items["car"].id
    under_test = build_agent(
        session_factory,
        [SEARCH_EVERYTHING, final_answer("en", "Your latest save:", [car])],
        agent_max_output_tokens=effective.agent_max_output_tokens,
        agent_reasoning_max_tokens=effective.agent_reasoning_max_tokens,
        deletion_wording_min_probability=effective.deletion_wording_min_probability,
    )

    await under_test.agent.answer(turn(saves, "what did I save?"))

    assert [
        (request.max_output_tokens, request.reasoning_max_tokens)
        for request in under_test.generator.requests
    ] == [(effective.agent_max_output_tokens, None)] * 2
