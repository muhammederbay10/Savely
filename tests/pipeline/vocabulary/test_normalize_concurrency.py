"""Normalizing the open values of one item at the same time (SAV-65).

The model calls of different values overlap, bounded by
`VOCAB_NORMALIZE_CONCURRENCY`; the embeddings are one call; and the result is
the one a value-by-value run gives. The decision model here waits, with a time
limit, until enough calls are in flight, so the tests that need overlap fail
when the values are decided one after the other.

These tests need Postgres with PostGIS and pgvector (see `tests/database.py`).
"""

import asyncio
import gc
import uuid
import warnings
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.db.models import AliasStatus, Vocabulary, VocabularyAlias
from app.models.base import ContentPart, DecisionResult, Question
from app.models.errors import ModelUnavailableError
from app.pipeline.costs import CallCosts
from app.pipeline.vocabulary import store as vocabulary
from app.pipeline.vocabulary.normalize import (
    MATCH_QUESTION_KEY,
    PRIVACY_QUESTION_KEY,
    NormalizeOutcome,
    Normalizer,
)
from app.pipeline.vocabulary.open_values import OpenValue
from tests.pipeline.harness import RULES, Pipeline
from tests.pipeline.support import TEST_PROMPTS, ScriptedClassifier

# How long a call waits for the others. Far above what they need, so only
# calls that never overlap make it run out.
MEETING_SECONDS = 5.0
# How long an overlapping call stays in flight, so that more could pile up.
OVERLAP_SECONDS = 0.05
TAG = "tag"
CUISINE = "cuisine"
CATEGORY = "category"


@dataclass
class MeetingClassifier:
    """A decision model whose calls answer once `meet` of them are in flight.

    Attributes:
        inner: Gives the answers.
        meet: How many calls must be in flight before any answers.
        fail_on: Wording whose privacy gate fails with an outage.
        stall_on: Wording whose privacy gate never answers.
        cancelled: Wording whose call was cancelled while it waited.
        in_flight: Calls running now.
        most_in_flight: The most calls that ran at once.
    """

    inner: ScriptedClassifier
    meet: int = 1
    fail_on: str | None = None
    stall_on: str | None = None
    cancelled: list[str] = field(default_factory=list)
    in_flight: int = 0
    most_in_flight: int = 0
    _met: asyncio.Event = field(default_factory=asyncio.Event)

    async def decide(
        self, state: Sequence[ContentPart], questions: Sequence[Question]
    ) -> DecisionResult:
        # The vocabulary input is "<field>\n<wording>" (`TEST_PROMPTS`).
        wording = str(state[0]).split("\n", 1)[1]
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            if self.in_flight >= self.meet:
                self._met.set()
            await asyncio.wait_for(self._met.wait(), MEETING_SECONDS)
            await asyncio.sleep(OVERLAP_SECONDS)
            if self.fail_on is not None and self.fail_on in wording:
                raise ModelUnavailableError(
                    "synthetic outage", operation="decide", model="fake/decision"
                )
            if self.stall_on is not None and self.stall_on in wording:
                await asyncio.Event().wait()
            return await self.inner.decide(state, questions)
        except asyncio.CancelledError:
            self.cancelled.append(wording)
            raise
        finally:
            self.in_flight -= 1


@pytest.fixture
def pipeline(session_factory: async_sessionmaker[AsyncSession], tmp_path: Path) -> Pipeline:
    return Pipeline(sessions=session_factory, media_root=tmp_path / "media")


def open_value(vocabulary_field: str, wording: str, path: str) -> OpenValue:
    return OpenValue(path, vocabulary_field, wording, nested=False)


def normalizer(
    pipeline: Pipeline, classifier: MeetingClassifier, *, concurrency: int = 4
) -> Normalizer:
    rules = replace(RULES, normalize_concurrency=concurrency)
    return Normalizer(pipeline.sessions, classifier, pipeline.embedder, TEST_PROMPTS, rules)


async def add_value(pipeline: Pipeline, vocabulary_field: str, value: str) -> uuid.UUID:
    vector = list((await pipeline.embedder.embed([value])).vectors[0])
    async with pipeline.sessions() as session, session.begin():
        return await vocabulary.add_value(session, vocabulary_field, value, vector)


async def test_the_privacy_gates_of_different_values_run_at_the_same_time(
    pipeline: Pipeline,
) -> None:
    classifier = MeetingClassifier(pipeline.classifier, meet=3)
    values = [
        open_value(CATEGORY, "street food", "category"),
        open_value(TAG, "night market", "tags.0"),
        open_value(CUISINE, "thai", "entities.0.cuisine"),
    ]

    result = await normalizer(pipeline, classifier).normalize(values)

    assert classifier.most_in_flight == 3
    assert {value.outcome for value in result.values.values()} == {NormalizeOutcome.NEW}


async def test_no_more_values_are_decided_at_once_than_the_setting_allows(
    pipeline: Pipeline,
) -> None:
    classifier = MeetingClassifier(pipeline.classifier, meet=2)
    values = [open_value(CATEGORY, f"synthetic topic {index}", f"v{index}") for index in range(5)]

    await normalizer(pipeline, classifier, concurrency=2).normalize(values)

    assert classifier.most_in_flight == 2


async def test_all_wording_that_passed_the_gate_is_embedded_in_one_call(
    pipeline: Pipeline,
) -> None:
    await add_value(pipeline, CUISINE, "korean")
    pipeline.embedder.calls.clear()
    values = [
        open_value(TAG, "Night Market", "tags.0"),
        open_value(CUISINE, "Korean", "entities.0.cuisine"),
        open_value(TAG, "@synthetic.handle", "tags.1"),
        open_value(CATEGORY, "Street Food", "category"),
        open_value(TAG, "  night market", "tags.2"),
    ]

    result = await normalizer(pipeline, MeetingClassifier(pipeline.classifier)).normalize(values)

    # The exact hit and the private handle are never embedded; the repeat is decided once.
    assert pipeline.embedder.calls == [("night market", "street food")]
    assert result.costs.calls == 3
    assert result.values["tags.1"].outcome is NormalizeOutcome.PRIVATE
    assert result.values["tags.0"] == result.values["tags.2"]


async def test_a_failed_decision_stops_the_others_and_raises_the_model_error(
    pipeline: Pipeline,
) -> None:
    classifier = MeetingClassifier(
        pipeline.classifier, meet=2, stall_on="slow topic", fail_on="failing topic"
    )
    values = [
        open_value(CATEGORY, "slow topic", "category"),
        open_value(TAG, "failing topic", "tags.0"),
    ]

    with pytest.raises(ModelUnavailableError):
        await asyncio.wait_for(
            normalizer(pipeline, classifier).normalize(values), MEETING_SECONDS * 2
        )

    assert classifier.cancelled == ["slow topic"]
    assert pipeline.embedder.calls == []


def count_gate_calls(normalizer: Normalizer) -> tuple[list[str], list[str]]:
    """Record each privacy-gate call when it is made and when it starts running."""
    made: list[str] = []
    started: list[str] = []
    gate = normalizer._passes_privacy_gate

    def counted(
        vocabulary_field: str, wording: str
    ) -> Coroutine[None, None, tuple[bool, CallCosts]]:
        made.append(wording)

        async def run() -> tuple[bool, CallCosts]:
            started.append(wording)
            return await gate(vocabulary_field, wording)

        return run()

    normalizer._passes_privacy_gate = counted  # type: ignore[method-assign]
    return made, started


@pytest.mark.parametrize("stop", ["outage", "deadline"])
async def test_values_stopped_while_waiting_for_a_slot_leave_no_call_or_task_behind(
    pipeline: Pipeline, stop: str
) -> None:
    # One slot, five values: the rest wait for the slot when the first call fails
    # or the caller's deadline passes.
    first = "first topic"
    classifier = MeetingClassifier(
        pipeline.classifier,
        fail_on=first if stop == "outage" else None,
        stall_on=first if stop == "deadline" else None,
    )
    values = [open_value(CATEGORY, first, "category")] + [
        open_value(TAG, f"queued topic {index}", f"tags.{index}") for index in range(4)
    ]
    one_slot = normalizer(pipeline, classifier, concurrency=1)
    made, started = count_gate_calls(one_slot)
    tasks_before = asyncio.all_tasks()
    expected = ModelUnavailableError if stop == "outage" else TimeoutError

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raised = False
        try:
            await asyncio.wait_for(
                one_slot.normalize(values),
                OVERLAP_SECONDS * 4 if stop == "deadline" else MEETING_SECONDS,
            )
        except expected:
            # Not kept with `as`: its traceback would keep unstarted calls alive past the check.
            raised = True
        gc.collect()

    assert raised
    # Every gate call that was made also started: none waited, unstarted, for a slot.
    assert made == started
    assert len(made) < len(values)
    never_awaited = [
        str(warning.message) for warning in caught if "never awaited" in str(warning.message)
    ]
    assert never_awaited == []
    assert asyncio.all_tasks() - tasks_before == set()
    assert classifier.most_in_flight == 1
    assert pipeline.embedder.calls == []


async def test_the_values_of_one_field_stay_in_order_so_a_new_value_can_be_matched_next(
    pipeline: Pipeline,
) -> None:
    pipeline.classifier.matches = {"coffee shop": "coffee"}
    values = [
        open_value(TAG, "Coffee", "tags.0"),
        open_value(TAG, "coffee shop", "tags.1"),
        open_value(CATEGORY, "cafe", "category"),
    ]

    result = await normalizer(pipeline, MeetingClassifier(pipeline.classifier)).normalize(values)

    first, second = result.values["tags.0"], result.values["tags.1"]
    assert (first.value, first.outcome) == ("coffee", NormalizeOutcome.NEW)
    assert (second.value, second.outcome) == ("coffee", NormalizeOutcome.MATCHED)
    assert second.vocabulary_id == first.vocabulary_id


async def test_an_item_gets_the_same_values_as_when_they_are_decided_one_at_a_time(
    pipeline: Pipeline,
) -> None:
    # Expected results of the value-by-value normalizer, for every kind of outcome.
    korean_id = await add_value(pipeline, CUISINE, "korean")
    async with pipeline.sessions() as session, session.begin():
        alias = VocabularyAlias(vocabulary_id=korean_id, alias="kbbq", status=AliasStatus.VERIFIED)
        session.add(alias)
        await session.flush()
        kbbq_alias_id = alias.id
    pipeline.classifier.matches = {"coffee shop": "coffee", "Korean food": "korean"}
    pipeline.classifier.generic_probability = {"secret supper club": 0.4}
    values = [
        open_value(CUISINE, "Korean", "entities.0.cuisine"),
        open_value(CUISINE, "KBBQ", "entities.1.cuisine"),
        open_value(CUISINE, "Korean food", "entities.2.cuisine"),
        open_value(TAG, "Coffee", "tags.0"),
        open_value(TAG, "coffee shop", "tags.1"),
        open_value(TAG, "call 0532 000 00 00", "tags.2"),
        open_value(TAG, "coffee", "tags.3"),
        open_value(CATEGORY, "secret supper club", "category"),
    ]

    result = await normalizer(pipeline, MeetingClassifier(pipeline.classifier)).normalize(values)

    outcomes = {path: (value.value, value.outcome) for path, value in sorted(result.values.items())}
    assert outcomes == {
        "category": ("secret supper club", NormalizeOutcome.PRIVATE),
        "entities.0.cuisine": ("korean", NormalizeOutcome.EXACT_VALUE),
        "entities.1.cuisine": ("korean", NormalizeOutcome.EXACT_ALIAS),
        "entities.2.cuisine": ("korean", NormalizeOutcome.MATCHED),
        "tags.0": ("coffee", NormalizeOutcome.NEW),
        "tags.1": ("coffee", NormalizeOutcome.MATCHED),
        "tags.2": ("call 0532 000 00 00", NormalizeOutcome.PRIVATE),
        "tags.3": ("coffee", NormalizeOutcome.NEW),
    }
    assert result.values["entities.1.cuisine"].alias_id == kbbq_alias_id
    assert result.values["entities.2.cuisine"].vocabulary_id == korean_id
    # Gates for 4 wordings (the phone number fails the code checks), 2 match questions.
    asked = pipeline.classifier.asked_keys()
    assert (asked.count(PRIVACY_QUESTION_KEY), asked.count(MATCH_QUESTION_KEY)) == (4, 2)
    async with pipeline.sessions() as session:
        aliases = await session.execute(
            select(VocabularyAlias.alias, VocabularyAlias.status).order_by(VocabularyAlias.alias)
        )
        assert aliases.all() == [
            ("coffee shop", AliasStatus.CANDIDATE),
            ("kbbq", AliasStatus.VERIFIED),
            ("korean food", AliasStatus.CANDIDATE),
        ]


# --- Two jobs that add the same new value at once ---------------------------------


async def a_backend_waits_for_a_lock(engine: AsyncEngine) -> None:
    """Return once another connection of the test database waits for a row lock.

    Postgres is polled; there is no event to wait for in this process.
    """
    query = text(
        "SELECT count(*) FROM pg_stat_activity "
        "WHERE datname = current_database() AND wait_event_type = 'Lock'"
    )
    async with engine.connect() as connection:
        for _ in range(int(MEETING_SECONDS / OVERLAP_SECONDS)):
            if (await connection.execute(query)).scalar_one():
                return
            await asyncio.sleep(OVERLAP_SECONDS)
    raise AssertionError("no connection waited for the row lock")


async def test_two_jobs_adding_the_same_new_value_at_once_both_get_it(
    committed_pipeline: Pipeline, committed_engine: AsyncEngine
) -> None:
    sessions = committed_pipeline.sessions
    value = f"synthetic race {uuid.uuid4().hex}"
    vector = list((await committed_pipeline.embedder.embed([value])).vectors[0])

    async def add_in_own_transaction() -> uuid.UUID:
        async with sessions() as session, session.begin():
            return await vocabulary.add_value(session, TAG, value, vector)

    async with sessions() as first, first.begin():
        first_id = await vocabulary.add_value(first, TAG, value, vector)
        second = asyncio.create_task(add_in_own_transaction())
        # The second insert waits for the first transaction's new row.
        await asyncio.wait_for(a_backend_waits_for_a_lock(committed_engine), MEETING_SECONDS)
        assert not second.done()
    second_id = await asyncio.wait_for(second, MEETING_SECONDS)

    assert second_id == first_id
    async with sessions() as session:
        rows = await session.execute(
            select(func.count())
            .select_from(Vocabulary)
            .where(Vocabulary.field == TAG, Vocabulary.value == value)
        )
        assert rows.scalar_one() == 1


async def test_two_items_normalized_at_once_share_the_new_value_they_both_add(
    committed_pipeline: Pipeline,
) -> None:
    # Letters only: a run of digits could look like a phone number and stay private.
    wording = "synthetic shared " + "".join(
        chr(ord("a") + int(digit, 16)) for digit in uuid.uuid4().hex[:8]
    )
    classifier = MeetingClassifier(committed_pipeline.classifier, meet=2)
    first, second = (
        normalizer(committed_pipeline, classifier),
        normalizer(committed_pipeline, classifier),
    )

    results = await asyncio.gather(
        first.normalize([open_value(TAG, wording, "tags.0")]),
        second.normalize([open_value(TAG, wording, "tags.0")]),
    )

    assert classifier.most_in_flight == 2
    assert [result.values["tags.0"].outcome for result in results] == [NormalizeOutcome.NEW] * 2
    ids = {result.values["tags.0"].vocabulary_id for result in results}
    assert len(ids) == 1 and None not in ids
    async with committed_pipeline.sessions() as session:
        rows = await session.execute(
            select(func.count())
            .select_from(Vocabulary)
            .where(Vocabulary.field == TAG, Vocabulary.value == wording)
        )
        assert rows.scalar_one() == 1
