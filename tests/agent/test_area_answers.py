"""An area question lists only saves in that area; any others are marked extras (SAV-42).

In the Instagram retest the area search for "places in Kadıköy" found one
save. The model then ran a wider search and listed four places, "best match
first", as if all were in Kadıköy: one had no area saved and one was in
"İstanbul". Search results now say which items are in the area the search
asked for, each result shows where its save is, and the answer is checked:
when a turn searched an area, only items in it may be listed as matches, and
any others go in `extra_item_ids`, shown after them.

The text model is scripted (`FakeGenerator`), so these tests check the tools,
the answer checks and what is sent, not the model's wording. Every name and
place is synthetic. They need Postgres with PostGIS and pgvector.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.agent import AgentTurn, AnswerOutcome
from app.agent.prompts import AGENT_PROMPTS
from app.agent.search.retrieval import HybridRetriever
from app.agent.tools import SEARCH_ITEMS_TOOL, Notice
from app.db.models import Entity, ItemEntity, ItemStatus, SavedItem, User
from app.db.types import GeoPoint
from app.models.base import (
    ContentPart,
    DecisionResult,
    GenerationRequest,
    GenerationResult,
    Question,
)
from tests.agent.agent_support import (
    AgentUnderTest,
    build_agent,
    structured_reply,
    tool_calls,
    tool_results,
)
from tests.agent.retrieval_support import (
    NOW,
    MappedEmbedder,
    PickingClassifier,
    build_retriever,
    place_fields,
    retrieval_settings,
)

# Production's value (`.env.example`): fewer results than this climb to L2.
MIN_RESULTS = 3
KADIKOY = "Kadıköy"
AREA_SEARCH = {"type": "place", "filters": {"area": KADIKOY}}
WIDER_SEARCH = {"type": "place"}
MODA = GeoPoint(latitude=40.9869, longitude=29.0254)
NISANTASI = GeoPoint(latitude=41.0522, longitude=28.9930)


@dataclass
class AreaSaves:
    user: User
    in_area: SavedItem
    no_area: SavedItem
    city_only: SavedItem
    other_users_in_area: SavedItem


def _place_item(user: User, name: str, fields: dict[str, object], **values: object) -> SavedItem:
    defaults: dict[str, object] = {
        "user_id": user.id,
        "platform": "instagram",
        "platform_post_id": f"synthetic-area-{user.id.hex[:8]}-{name}",
        "media_type": "reel",
        "source_message_id": f"synthetic-mid-{name}",
        "type": "place",
        "category": "restaurant",
        "collection": "Food",
        "fields": fields,
        "status": ItemStatus.DONE,
        "saved_at": NOW,
    }
    return SavedItem(**{**defaults, **values})


@pytest.fixture
async def area_saves(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AreaSaves]:
    """The retest's shape: one save in Kadıköy, one with no area, one in the city only."""
    async with session_factory() as session, session.begin():
        user = User(display_name="Area Asker", country="TR")
        other = User(display_name="Someone Else", country="TR")
        session.add_all([user, other])
        await session.flush()
        saves = AreaSaves(
            user=user,
            in_area=_place_item(
                user, "corner", place_fields(("Synthetic Corner Kitchen", KADIKOY, "korean"))
            ),
            no_area=_place_item(user, "pizza", place_fields(("Synthetic White Slice", None, None))),
            city_only=_place_item(
                user,
                "doner",
                place_fields(
                    ("Synthetic Döner One", "İstanbul", "döner"),
                    ("Synthetic Döner Two", "İstanbul", "döner"),
                ),
                category="döner list",
            ),
            other_users_in_area=_place_item(
                other, "theirs", place_fields(("Synthetic Their Place", KADIKOY, None))
            ),
        )
        session.add_all([saves.in_area, saves.no_area, saves.city_only, saves.other_users_in_area])
    yield saves


def _turn(saves: AreaSaves, text: str) -> AgentTurn:
    return AgentTurn(user_id=saves.user.id, country=saves.user.country, text=text)


def _answer(
    reply: str,
    item_ids: Sequence[uuid.UUID],
    extra_item_ids: Sequence[uuid.UUID] = (),
    *,
    outcome: AnswerOutcome,
    notice: str | None = None,
) -> GenerationResult:
    return structured_reply(
        {
            "language": "en",
            "reply": reply,
            "notice": notice,
            "item_ids": [str(item_id) for item_id in item_ids],
            "extra_item_ids": [str(item_id) for item_id in extra_item_ids],
            "outcome": outcome.value,
            "deletion": None,
        }
    )


def _results(request: GenerationRequest, search: int = 0) -> list[dict[str, object]]:
    found = tool_results(request)[search]["results"]
    assert isinstance(found, list)
    return found


def _system_messages(request: GenerationRequest) -> list[str]:
    return [str(message.content) for message in request.messages if message.role == "system"]


def _outside_area(*item_ids: uuid.UUID) -> str:
    return AGENT_PROMPTS.outside_area.format(item_ids=", ".join(str(i) for i in item_ids))


def _retriever_like_production() -> HybridRetriever:
    return build_retriever(settings=retrieval_settings(search_min_results=MIN_RESULTS))


async def test_area_results_say_whether_each_item_is_in_the_area_and_where_it_is(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH), (SEARCH_ITEMS_TOOL, WIDER_SEARCH)),
            _answer("1 place in Kadıköy.", [area_saves.in_area.id], outcome=AnswerOutcome.RESULTS),
        ],
        retriever=_retriever_like_production(),
    )

    await under_test.agent.answer(_turn(area_saves, "places in Kadıköy"))

    request = under_test.generator.requests[1]
    area_results = _results(request, 0)
    assert [(r["item_id"], r["area"], r["in_area"]) for r in area_results] == [
        (str(area_saves.in_area.id), KADIKOY, True)
    ]
    wider = {r["item_id"]: (r["area"], "in_area" in r) for r in _results(request, 1)}
    assert wider == {
        str(area_saves.in_area.id): (KADIKOY, False),
        str(area_saves.no_area.id): (None, False),
        str(area_saves.city_only.id): ("İstanbul", False),
    }
    assert str(area_saves.other_users_in_area.id) not in wider


async def test_a_wider_search_listed_as_area_matches_is_sent_back_and_extras_come_after(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    in_area, no_area, city_only = (
        area_saves.in_area.id,
        area_saves.no_area.id,
        area_saves.city_only.id,
    )
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH)),
            # Few found, so the model searches wider, as in the retest.
            tool_calls((SEARCH_ITEMS_TOOL, WIDER_SEARCH)),
            _answer(
                "4 places in Kadıköy, best first.",
                [in_area, no_area, city_only],
                outcome=AnswerOutcome.RESULTS,
            ),
            _answer(
                "I found 1 in Kadıköy. These 2 are not in Kadıköy: one has no area saved, "
                "the other is in İstanbul.",
                [in_area],
                [no_area, city_only],
                outcome=AnswerOutcome.RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Kadıköy"))

    assert _outside_area(no_area, city_only) in _system_messages(under_test.generator.requests[3])
    assert [card.item_id for card in answer.messages.results] == [in_area, no_area, city_only]
    assert [card.area for card in answer.messages.results] == [KADIKOY, None, "İstanbul"]
    # Extras never come back as more matches for "show more".
    assert answer.more_item_ids == ()


async def test_no_match_in_the_area_is_said_plainly_with_extras_only_as_extras(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    no_area, city_only = area_saves.no_area.id, area_saves.city_only.id
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "Moda"}})),
            tool_calls((SEARCH_ITEMS_TOOL, WIDER_SEARCH)),
            _answer("2 places in Moda.", [no_area, city_only], outcome=AnswerOutcome.RESULTS),
            _answer(
                "None of your saves is in Moda. Two others, not in Moda:",
                [],
                [no_area, city_only],
                outcome=AnswerOutcome.NO_RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Moda"))

    area_search = tool_results(under_test.generator.requests[1])[0]
    assert area_search["found"] == 0
    assert _outside_area(no_area, city_only) in _system_messages(under_test.generator.requests[3])
    assert [card.item_id for card in answer.messages.results] == [no_area, city_only]
    assert answer.messages.intro.startswith("None of your saves is in Moda.")
    assert answer.more_item_ids == ()


async def test_a_zero_match_answer_without_extras_sends_no_results(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "Moda"}})),
            _answer("None of your saves is in Moda.", [], outcome=AnswerOutcome.NO_RESULTS),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Moda"))

    assert answer.messages.results == ()
    assert answer.messages.intro == "None of your saves is in Moda."
    assert len(under_test.generator.requests) == 2


async def test_matches_beyond_the_cap_stay_for_show_more_but_extras_do_not(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    async with session_factory() as session, session.begin():
        more_in_area = [
            _place_item(
                area_saves.user,
                f"more-{index}",
                place_fields((f"Synthetic {index}", KADIKOY, None)),
            )
            for index in range(3)
        ]
        session.add_all(more_in_area)
    matches = [area_saves.in_area.id, *(item.id for item in more_in_area)]
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH), (SEARCH_ITEMS_TOOL, WIDER_SEARCH)),
            _answer(
                "4 in Kadıköy; one more has no area saved.",
                matches[:3],
                [area_saves.no_area.id],
                outcome=AnswerOutcome.RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
        agent_max_results_per_answer=3,
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Kadıköy"))

    # The matches fill the cap; the extra waits for no "show more".
    assert {card.item_id for card in answer.messages.results} == set(matches[:3])
    assert set(answer.more_item_ids) == set(matches) - set(matches[:3])


async def test_an_l2_result_outside_the_area_is_an_extra(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    async with session_factory() as session, session.begin():
        moda = Entity(
            type="place",
            source="google_places",
            external_id="synthetic-moda",
            name="Synthetic Moda Place",
            location=MODA,
            country="Türkiye",
            city="İstanbul",
            district=KADIKOY,
        )
        nisantasi = Entity(
            type="place",
            source="google_places",
            external_id="synthetic-nisantasi",
            name="Synthetic Nişantaşı Place",
            location=NISANTASI,
            country="Türkiye",
            city="İstanbul",
            district="Şişli",
        )
        session.add_all([moda, nisantasi])
        linked_in_area = _place_item(
            area_saves.user, "linked-moda", place_fields(("Synthetic Moda Place", None, "korean"))
        )
        linked_in_city = _place_item(
            area_saves.user,
            "linked-sisli",
            place_fields(("Synthetic Nişantaşı Place", None, "korean")),
        )
        session.add_all([linked_in_area, linked_in_city])
        await session.flush()
        session.add_all(
            [
                ItemEntity(saved_item_id=linked_in_area.id, entity_id=moda.id),
                ItemEntity(saved_item_id=linked_in_city.id, entity_id=nisantasi.id),
            ]
        )
    # Strict: Kadıköy and a cuisine nobody saved, so L2 relaxes it: drops the
    # cuisine, widens linked places to their city and keeps hints as written.
    search = {"type": "place", "filters": {"area": KADIKOY, "cuisine": "ramen"}}
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, search)),
            _answer(
                "Ramen in Kadıköy: none, but these are close.",
                [linked_in_city.id],
                notice="Some results match less exactly.",
                outcome=AnswerOutcome.RESULTS,
            ),
            _answer(
                "No ramen place in Kadıköy. Other places in Kadıköy, and one elsewhere in "
                "İstanbul:",
                [linked_in_area.id, area_saves.in_area.id],
                [linked_in_city.id],
                notice="Some results match less exactly.",
                outcome=AnswerOutcome.RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "ramen in Kadıköy"))

    result = tool_results(under_test.generator.requests[1])[0]
    assert result["notices"] == [Notice.BROADER_RESULTS]
    in_area = {
        r["item_id"]: (r["in_area"], r["area"]) for r in _results(under_test.generator.requests[1])
    }
    assert in_area == {
        str(linked_in_area.id): (True, KADIKOY),
        str(area_saves.in_area.id): (True, KADIKOY),
        str(linked_in_city.id): (False, "Şişli"),
    }
    assert _outside_area(linked_in_city.id) in _system_messages(under_test.generator.requests[2])
    assert [card.item_id for card in answer.messages.results] == [
        linked_in_area.id,
        area_saves.in_area.id,
        linked_in_city.id,
    ]


async def test_a_turn_without_an_area_search_lists_any_result(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    ids = [area_saves.in_area.id, area_saves.no_area.id, area_saves.city_only.id]
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, WIDER_SEARCH)),
            _answer("Your 3 saved places:", ids, outcome=AnswerOutcome.RESULTS),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "my saved places"))

    assert {card.item_id for card in answer.messages.results} == set(ids)
    assert len(under_test.generator.requests) == 2


async def test_a_city_search_the_model_adds_later_is_never_an_area_match(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    in_area, city_only = area_saves.in_area.id, area_saves.city_only.id
    city_search = {"type": "place", "filters": {"area": "İstanbul"}}
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH)),
            # The retest's widening: the model searches the city by itself.
            tool_calls((SEARCH_ITEMS_TOOL, city_search)),
            _answer("2 places in Kadıköy.", [in_area, city_only], outcome=AnswerOutcome.RESULTS),
            _answer(
                "I found 1 in Kadıköy. This one is elsewhere in İstanbul:",
                [in_area],
                [city_only],
                outcome=AnswerOutcome.RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Kadıköy"))

    # The city search alone can't tell: its result is in İstanbul.
    city_results = _results(under_test.generator.requests[2], 1)
    assert [(r["item_id"], r["in_area"]) for r in city_results] == [(str(city_only), True)]
    assert _outside_area(city_only) in _system_messages(under_test.generator.requests[3])
    assert [card.item_id for card in answer.messages.results] == [in_area, city_only]
    assert answer.more_item_ids == ()


async def test_areas_the_user_named_together_are_all_asked(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    async with session_factory() as session, session.begin():
        moda = _place_item(
            area_saves.user, "moda", place_fields(("Synthetic Moda Café", "Moda", None))
        )
        session.add(moda)
    in_area = area_saves.in_area.id
    under_test = build_agent(
        session_factory,
        [
            tool_calls(
                (SEARCH_ITEMS_TOOL, AREA_SEARCH),
                (SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "Moda"}}),
            ),
            _answer(
                "1 in Kadıköy and 1 in Moda.", [in_area, moda.id], outcome=AnswerOutcome.RESULTS
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Kadıköy or Moda"))

    assert [card.item_id for card in answer.messages.results] == [in_area, moda.id]
    assert len(under_test.generator.requests) == 2


async def test_a_new_area_search_never_carries_the_last_results_into_show_more(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    # The last answer showed one save; two others waited for "show more".
    shown_before, waiting_a, waiting_b = (
        area_saves.in_area.id,
        area_saves.no_area.id,
        area_saves.city_only.id,
    )
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "Moda"}})),
            _answer(
                "None of your saves is in Moda. This one has no area saved:",
                [],
                [waiting_a],
                outcome=AnswerOutcome.NO_RESULTS,
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(
        AgentTurn(
            user_id=area_saves.user.id,
            country=area_saves.user.country,
            text="places in Moda",
            working_set=(shown_before, waiting_a, waiting_b),
            working_set_shown=1,
        )
    )

    assert [card.item_id for card in answer.messages.results] == [waiting_a]
    assert answer.more_item_ids == ()


async def test_show_more_without_a_new_search_still_continues_the_last_results(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    shown_before, next_one, after_that = (
        area_saves.in_area.id,
        area_saves.no_area.id,
        area_saves.city_only.id,
    )
    under_test = build_agent(
        session_factory,
        [_answer("The next one:", [next_one], outcome=AnswerOutcome.RESULTS)],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(
        AgentTurn(
            user_id=area_saves.user.id,
            country=area_saves.user.country,
            text="show more",
            working_set=(shown_before, next_one, after_that),
            working_set_shown=1,
        )
    )

    assert [card.item_id for card in answer.messages.results] == [next_one]
    assert answer.more_item_ids == (after_that,)


@pytest.mark.parametrize("status", [ItemStatus.ENRICHING, ItemStatus.FAILED])
async def test_a_save_not_fully_indexed_is_never_in_the_area(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves, status: ItemStatus
) -> None:
    # Indexing stopped after extraction: the fields and caption name Kadıköy already.
    async with session_factory() as session, session.begin():
        partial = _place_item(
            area_saves.user,
            f"partial-{status}",
            place_fields(("Synthetic Half Done", KADIKOY, None)),
            caption="Synthetic lasagna place in Kadıköy",
            status=status,
        )
        session.add(partial)
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH)),
            _answer(
                "2 places in Kadıköy.",
                [area_saves.in_area.id, partial.id],
                outcome=AnswerOutcome.RESULTS,
                notice="Some results match less exactly.",
            ),
            _answer(
                "1 place in Kadıköy; one more is still being saved.",
                [area_saves.in_area.id],
                [partial.id],
                outcome=AnswerOutcome.RESULTS,
                notice="Some results match less exactly.",
            ),
        ],
        retriever=_retriever_like_production(),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in Kadıköy"))

    found = {
        r["item_id"]: (r["still_indexing"], r["in_area"])
        for r in _results(under_test.generator.requests[1])
    }
    assert found[str(partial.id)] == (True, False)
    assert found[str(area_saves.in_area.id)] == (False, True)
    assert _outside_area(partial.id) in _system_messages(under_test.generator.requests[2])
    assert [card.item_id for card in answer.messages.results] == [area_saves.in_area.id, partial.id]


# An area search that runs out of its time budget (SAV-42, review 01a235f3): it
# found nothing it could confirm, yet it still names the area the user asked
# about, so a later wider search can't supply that area's matches.
TIMEOUT_BUDGET_SECONDS = 0.2
SLOW_SECONDS = 1.0
INCOMPLETE = "Some results may be missing."
CITY_SEARCH = {"type": "place", "filters": {"area": "İstanbul"}}


class SlowClassifier(PickingClassifier):
    """The decision model, taking longer than the search's whole time budget."""

    async def decide(
        self, state: Sequence[ContentPart], questions: Sequence[Question]
    ) -> DecisionResult:
        await asyncio.sleep(SLOW_SECONDS)
        return await super().decide(state, questions)


def _retriever_that_times_out(
    embedder: MappedEmbedder | None = None, classifier: PickingClassifier | None = None
) -> HybridRetriever:
    return build_retriever(
        classifier=classifier or PickingClassifier(),
        embedder=embedder or MappedEmbedder(),
        settings=retrieval_settings(
            search_min_results=MIN_RESULTS, search_time_budget_seconds=TIMEOUT_BUDGET_SECONDS
        ),
    )


def _slow_first_strict_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first strict query outlast the budget; later searches answer at once."""
    find_strict = HybridRetriever._find_strict
    slowed: list[bool] = []

    async def slow_first(self: HybridRetriever, *args: object) -> object:
        if not slowed:
            slowed.append(True)
            await asyncio.sleep(SLOW_SECONDS)
        return await find_strict(self, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(HybridRetriever, "_find_strict", slow_first)


def _found_by(saves: AreaSaves, wider: dict[str, object]) -> list[uuid.UUID]:
    """What the later search returns: every place, or only the city's."""
    if wider is CITY_SEARCH:
        return [saves.city_only.id]
    return [saves.in_area.id, saves.city_only.id]


def _claims_kadikoy_then_extras(
    first_search: dict[str, object], wider: dict[str, object], found: Sequence[uuid.UUID]
) -> list[GenerationResult]:
    return [
        tool_calls((SEARCH_ITEMS_TOOL, first_search)),
        tool_calls((SEARCH_ITEMS_TOOL, wider)),
        # The retest's false grouping, after the area search timed out.
        _answer(
            f"{len(found)} places in Kadıköy.",
            found,
            outcome=AnswerOutcome.RESULTS,
            notice=INCOMPLETE,
        ),
        _answer(
            "I couldn't confirm any place in Kadıköy in time. Others:",
            [],
            found,
            outcome=AnswerOutcome.NO_RESULTS,
            notice=INCOMPLETE,
        ),
    ]


async def _assert_the_false_grouping_was_refused(
    under_test: AgentUnderTest, saves: AreaSaves, question: str, found: Sequence[uuid.UUID]
) -> None:
    answer = await under_test.agent.answer(_turn(saves, question))

    requests = under_test.generator.requests
    timed_out = tool_results(requests[1])[0]
    assert (timed_out["found"], timed_out["notices"]) == (0, [Notice.MAY_BE_INCOMPLETE])
    assert _outside_area(*found) in _system_messages(requests[3])
    assert [card.item_id for card in answer.messages.results] == list(found)
    assert answer.more_item_ids == ()


@pytest.mark.parametrize("wider", [WIDER_SEARCH, CITY_SEARCH], ids=["unrestricted", "city"])
async def test_an_area_search_timed_out_while_embedding_still_bounds_the_matches(
    session_factory: async_sessionmaker[AsyncSession],
    area_saves: AreaSaves,
    wider: dict[str, object],
) -> None:
    """The Reviewer's reproduction: the query text's embedding outlasts the budget."""
    found = _found_by(area_saves, wider)
    under_test = build_agent(
        session_factory,
        _claims_kadikoy_then_extras({**AREA_SEARCH, "text": "restaurants"}, wider, found),
        retriever=_retriever_that_times_out(MappedEmbedder(delay_seconds=SLOW_SECONDS)),
    )

    await _assert_the_false_grouping_was_refused(
        under_test, area_saves, "restaurants in Kadıköy", found
    )


@pytest.mark.parametrize("wider", [WIDER_SEARCH, CITY_SEARCH], ids=["unrestricted", "city"])
async def test_an_area_search_timed_out_before_normalization_still_bounds_the_matches(
    session_factory: async_sessionmaker[AsyncSession],
    area_saves: AreaSaves,
    wider: dict[str, object],
) -> None:
    # "kadikoy" is no stored spelling, so normalization asks the decision model,
    # which answers after the budget has run out.
    found = _found_by(area_saves, wider)
    under_test = build_agent(
        session_factory,
        _claims_kadikoy_then_extras(
            {"type": "place", "filters": {"area": "kadikoy"}}, wider, found
        ),
        retriever=_retriever_that_times_out(classifier=SlowClassifier()),
    )

    await _assert_the_false_grouping_was_refused(under_test, area_saves, "places in kadikoy", found)


@pytest.mark.parametrize("wider", [WIDER_SEARCH, CITY_SEARCH], ids=["unrestricted", "city"])
async def test_an_area_search_timed_out_before_strict_retrieval_still_bounds_the_matches(
    session_factory: async_sessionmaker[AsyncSession],
    area_saves: AreaSaves,
    wider: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = _retriever_that_times_out()
    _slow_first_strict_query(monkeypatch)
    found = _found_by(area_saves, wider)
    under_test = build_agent(
        session_factory,
        _claims_kadikoy_then_extras(AREA_SEARCH, wider, found),
        retriever=retriever,
    )

    await _assert_the_false_grouping_was_refused(under_test, area_saves, "places in Kadıköy", found)


async def test_the_same_area_searched_again_after_a_timeout_still_gives_matches(
    session_factory: async_sessionmaker[AsyncSession], area_saves: AreaSaves
) -> None:
    # The first search times out embedding its text; the second asks for the same
    # area in another spelling, with no text, and finds the save in it.
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {**AREA_SEARCH, "text": "restaurants"})),
            tool_calls((SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "KADIKÖY"}})),
            _answer(
                "1 place in Kadıköy.",
                [area_saves.in_area.id],
                outcome=AnswerOutcome.RESULTS,
                notice=INCOMPLETE,
            ),
        ],
        retriever=_retriever_that_times_out(MappedEmbedder(delay_seconds=SLOW_SECONDS)),
    )

    answer = await under_test.agent.answer(_turn(area_saves, "restaurants in Kadıköy"))

    assert [card.item_id for card in answer.messages.results] == [area_saves.in_area.id]
    assert len(under_test.generator.requests) == 3


async def test_a_retry_in_the_normalized_spelling_after_a_strict_timeout_gives_matches(
    session_factory: async_sessionmaker[AsyncSession],
    area_saves: AreaSaves,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review 01a235fe: "kadikoy" normalized to "Kadıköy" before the strict query timed
    out, so the retry for "Kadıköy" searches the same area and its save is a match."""
    retriever = _retriever_that_times_out(
        classifier=PickingClassifier(picks={("area", "kadikoy"): KADIKOY})
    )
    _slow_first_strict_query(monkeypatch)
    under_test = build_agent(
        session_factory,
        [
            tool_calls((SEARCH_ITEMS_TOOL, {"type": "place", "filters": {"area": "kadikoy"}})),
            tool_calls((SEARCH_ITEMS_TOOL, AREA_SEARCH)),
            _answer(
                "1 place in Kadıköy.",
                [area_saves.in_area.id],
                outcome=AnswerOutcome.RESULTS,
                notice=INCOMPLETE,
            ),
        ],
        retriever=retriever,
    )

    answer = await under_test.agent.answer(_turn(area_saves, "places in kadikoy"))

    first, retry = tool_results(under_test.generator.requests[2])
    assert first["notices"] == [Notice.MAY_BE_INCOMPLETE]
    assert first["matched_wording"] == [{"wrote": "kadikoy", "matched": KADIKOY}]
    retry_results = retry["results"]
    assert isinstance(retry_results, list)
    assert [(r["item_id"], r["in_area"]) for r in retry_results] == [
        (str(area_saves.in_area.id), True)
    ]
    assert [card.item_id for card in answer.messages.results] == [area_saves.in_area.id]
    assert len(under_test.generator.requests) == 3
