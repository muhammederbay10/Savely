"""Opt-in check: on the real text model, area answers list only saves in the area (SAV-42).

In the Instagram retest "places in Kadıköy" got four places, presented as
all in Kadıköy, when only one was. The offline tests (`tests/agent/
test_area_answers.py`) prove the checks with a scripted model. This check asks
the real `ResponseAgent` three area questions in three languages, each
`RUNS_PER_QUESTION` times, against synthetic saves: one place in the asked
area, one with no area saved and one in the wider city only.

Each run must answer (no step-limit error) and show the saves in the area
first, before any other save. The intro is the model's own words in the
user's language and can't be checked by code: every run, passing or not,
prints one `area_case` line of JSON with the asked area, the intro, each
shown save's area in the order sent, and how often the answer was sent back
for listing a save outside the area (`outside_area_rejections`). A person
reads those lines against the expected grouping in `CASES`.

What is real: the text model (the response agent) and the decision model
(search's filter normalization), from the same settings as production. What
is not: the saves are synthetic, in the test database, and embeddings are
offline.

It is skipped unless `LIVE_MODEL_TESTS=1`, `OPENROUTER_API_KEY` and
`TEST_DATABASE_ADMIN_URL` are set, and always skipped when `CI` is set,
before any model client is built (`tests/live/test_area_answers_live_gate.py`
proves it). The owner runs it locally, outside agents' worktrees, before the
push (SAV-22, 24 Nov 2026 update), from the checkout that has `.env`, at the
SHA under review:

    docker compose up --detach --wait db
    set -a; source .env; set +a
    LIVE_MODEL_TESTS=1 \\
    TEST_DATABASE_ADMIN_URL=postgresql+asyncpg://savely:change-me@localhost:5432/postgres \\
      pytest tests/live/test_area_answers_live.py -v --log-cli-level=INFO

A run is 9 agent turns and costs a few cents.
"""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.agent import AgentTurn, ResponseAgent
from app.agent.prompts import AGENT_PROMPTS
from app.agent.search.prompts import RETRIEVAL_PROMPTS
from app.agent.search.retrieval import HybridRetriever
from app.config.models import ModelSettings
from app.db.models import ItemStatus, SavedItem, User
from app.models.base import GenerationRequest, GenerationResult, Generator
from app.models.factory import ModelClients, build_model_clients, open_http_client
from tests.agent.agent_support import FakeClock, MemoryDeletionRequests, build_toolbox
from tests.agent.retrieval_support import MappedEmbedder, place_fields, retrieval_settings
from tests.live.test_response_agent_live import env_example_agent_settings, live_run_blocker
from tests.pipeline.support import ScriptedClassifier

logger = logging.getLogger(__name__)

_BLOCKER = live_run_blocker(os.environ)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(_BLOCKER is not None, reason=_BLOCKER or ""),
]

RUNS_PER_QUESTION = 3
# Production's value (`.env.example`): fewer results than this climb to L2.
MIN_RESULTS = 3
# Where the outside-area check sends an answer back; its fixed start identifies it.
OUTSIDE_AREA_START = AGENT_PROMPTS.outside_area.split("{", 1)[0]


@dataclass(frozen=True)
class AreaCase:
    """One area question and the saves it is asked about.

    Attributes:
        language: The question's language.
        question: What the user writes.
        area: The area asked about, as the user wrote it.
        saved_in_area: Whether one save is in the area. Without one, the
            intro must say plainly that none is.
        other_hints: The hints of the user's other places; `None` is a save
            with no area. They may only be shown after the saves in the area,
            and the intro must say they are not in it.
    """

    language: str
    question: str
    area: str
    saved_in_area: bool
    other_hints: tuple[str | None, ...]


CASES = [
    AreaCase("en", "places in Kadıköy", "Kadıköy", True, (None, "İstanbul")),
    AreaCase("es", "restaurantes que guardé en Brooklyn", "Brooklyn", True, (None, "New York")),
    AreaCase("tr", "Moda'da kaydettiğim kafeler", "Moda", False, (None, "İstanbul", "Beşiktaş")),
]


@dataclass(frozen=True)
class AreaCaseResult:
    """What a person checks for one run: the wording and the grouping.

    Attributes:
        case: The case's language and question.
        run: The run's number.
        asked_area: The area asked about.
        answered_in: The answer's language tag.
        intro: The model's reply and notice, as sent.
        shown_areas: Each shown save's area hint, in the order sent; `None`
            is a save with no area saved.
        outside_area_rejections: How often the answer was sent back for
            listing a save outside the asked area as a match.
        model_calls: The turn's text-model calls.
    """

    case: str
    run: int
    asked_area: str
    answered_in: str
    intro: str
    shown_areas: tuple[str | None, ...]
    outside_area_rejections: int
    model_calls: int

    def line(self) -> str:
        """Return the line to log: `area_case` and every field as JSON, in the message itself.

        Logging `extra` fields alone would hide them: pytest's log format
        prints only the message.
        """
        fields = {"prompts": AGENT_PROMPTS.version, **asdict(self)}
        return f"area_case {json.dumps(fields, ensure_ascii=False)}"


@dataclass
class RecordingGenerator(Generator):
    """Passes each call to the real model and keeps every request, to count send-backs."""

    model: Generator
    requests: list[GenerationRequest] = field(default_factory=list)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        return await self.model.generate(request)

    @property
    def outside_area_rejections(self) -> int:
        last = self.requests[-1] if self.requests else None
        if last is None:
            return 0
        return sum(
            1
            for message in last.messages
            if message.role == "system" and str(message.content).startswith(OUTSIDE_AREA_START)
        )


@pytest.fixture
async def clients() -> AsyncIterator[ModelClients]:
    settings = ModelSettings(_env_file=None)
    async with open_http_client(settings) as http_client:
        yield build_model_clients(settings, http_client)


async def _seed(
    sessions: async_sessionmaker[AsyncSession], case: AreaCase
) -> tuple[uuid.UUID, dict[uuid.UUID, str | None]]:
    """Seed one user's places for a case; return the user and each item's hint."""
    hints = ([case.area] if case.saved_in_area else []) + list(case.other_hints)
    async with sessions() as session, session.begin():
        user = User(display_name="Live Area Asker", country="TR")
        session.add(user)
        await session.flush()
        items = [
            SavedItem(
                user_id=user.id,
                platform="instagram",
                platform_post_id=f"synthetic-live-area-{index}",
                media_type="reel",
                status=ItemStatus.DONE,
                type="place",
                category="restaurant",
                collection="Food",
                fields=place_fields((f"Synthetic Place {index}", hint, None)),
            )
            for index, hint in enumerate(hints)
        ]
        session.add_all(items)
        await session.flush()
    return user.id, {item.id: hint for item, hint in zip(items, hints, strict=True)}


def _build_agent(
    sessions: async_sessionmaker[AsyncSession], clients: ModelClients, model: Generator
) -> ResponseAgent:
    retriever = HybridRetriever(
        classifier=clients.classifier,
        embedder=MappedEmbedder(),
        prompts=RETRIEVAL_PROMPTS,
        settings=retrieval_settings(search_min_results=MIN_RESULTS),
    )
    toolbox = build_toolbox(
        sessions,
        retriever=retriever,
        classifier=ScriptedClassifier(),
        deletion_requests=MemoryDeletionRequests(),
        clock=FakeClock(),
    )
    return ResponseAgent(
        generator=model,
        classifier=clients.classifier,
        toolbox=toolbox,
        prompts=AGENT_PROMPTS,
        settings=env_example_agent_settings(),
    )


@pytest.mark.parametrize("run", range(1, RUNS_PER_QUESTION + 1))
@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case.language}-{case.question}")
async def test_an_area_answer_shows_the_saves_in_the_area_first(
    session_factory: async_sessionmaker[AsyncSession],
    clients: ModelClients,
    case: AreaCase,
    run: int,
) -> None:
    user_id, seeded = await _seed(session_factory, case)
    recorder = RecordingGenerator(clients.text_generator)
    agent = _build_agent(session_factory, clients, recorder)

    answer = await agent.answer(AgentTurn(user_id=user_id, country="TR", text=case.question))

    shown = [seeded[card.item_id] for card in answer.messages.results]
    result = AreaCaseResult(
        case=f"{case.language}-{case.question}",
        run=run,
        asked_area=case.area,
        answered_in=answer.language,
        intro=answer.messages.intro,
        shown_areas=tuple(shown),
        outside_area_rejections=recorder.outside_area_rejections,
        model_calls=len(recorder.requests),
    )
    logger.info("%s", result.line())
    outcome = f"run={run} shown_areas={shown} intro={answer.messages.intro!r}"
    if case.saved_in_area:
        assert case.area in shown, f"the save in the area was not shown: {outcome}"
        first_other = next(
            (index for index, hint in enumerate(shown) if hint != case.area), len(shown)
        )
        assert case.area not in shown[first_other:], f"an extra came first: {outcome}"
