import pytest

from scripts.spikes.video_models.answers import AnswerFields, answer_fields
from scripts.spikes.video_models.cases import NONE_LABEL, ExpectedAnswer
from scripts.spikes.video_models.scoring import (
    NameCheck,
    contains_wording,
    normalize,
    score_answer,
)


def expected(
    type_name: str = "place",
    *,
    name: object = ("Example Roasters",),
    area: object = ("Karaköy",),
    category: tuple[str, ...] = ("cafe", "coffee shop"),
) -> ExpectedAnswer:
    return ExpectedAnswer.model_validate(
        {"type": type_name, "category": category, "name": name, "area": area}
    )


def place_answer(*mentions: dict[str, object], category: str = "coffee shop") -> dict[str, object]:
    return {
        "summary": "A synthetic summary.",
        "category": category,
        "tags": [],
        "entities": list(mentions),
    }


def mention(
    name: str | None = "Example Roasters", area_hint: str | None = "Karaköy"
) -> dict[str, object]:
    return {"name": name, "area_hint": area_hint, "cuisine": "coffee"}


def test_text_is_folded_for_case_accents_and_punctuation() -> None:
    assert normalize("  Karaköy—İSTANBUL's Café!  ") == "karakoy istanbul s cafe"


@pytest.mark.parametrize(
    ("text", "wording", "found"),
    [
        ("Seafood Restaurant", "restaurant", True),
        ("Karakoy, Istanbul", "Karaköy", True),
        ("Barcelona", "bar", False),
        ("anything", " ", False),
    ],
)
def test_a_wording_counts_only_as_whole_words(text: str, wording: str, found: bool) -> None:
    assert contains_wording(text, wording) is found


def test_the_fields_come_from_each_types_declaration() -> None:
    assert answer_fields("place") == AnswerFields(
        name_fields=frozenset({"name"}), area_fields=frozenset({"area_hint"})
    )
    assert answer_fields("movie") == AnswerFields(
        name_fields=frozenset({"title"}), area_fields=frozenset()
    )
    assert answer_fields("study") == AnswerFields(name_fields=frozenset(), area_fields=frozenset())
    assert answer_fields(None) == answer_fields("study")


def test_a_place_with_the_right_name_area_and_category_scores_fully() -> None:
    score = score_answer(expected(), "place", place_answer(mention()))

    assert score.name_correct is True
    assert score.area_correct is True
    assert score.category_correct is True
    assert score.hallucinated_name is NameCheck.NOT_APPLICABLE


def test_a_place_name_only_in_the_summary_is_not_the_named_thing() -> None:
    answer = place_answer()
    answer["summary"] = "Example Roasters in Karaköy."

    score = score_answer(expected(), "place", answer)

    assert score.name_correct is False
    assert score.area_correct is False


def test_a_name_where_the_label_says_none_is_a_hallucination() -> None:
    label = expected(name=NONE_LABEL)

    invented = score_answer(label, "place", place_answer(mention(name="Invented Bistro")))
    honest = score_answer(label, "place", place_answer())

    assert invented.hallucinated_name is NameCheck.INVENTED
    assert honest.hallucinated_name is NameCheck.CLEAN
    assert invented.name_correct is None


def test_an_unnamed_mention_with_only_an_area_is_not_a_hallucination() -> None:
    score = score_answer(expected(name=NONE_LABEL), "place", place_answer(mention(name=None)))

    assert score.hallucinated_name is NameCheck.CLEAN
    assert score.area_correct is True


def test_a_movie_title_is_its_named_thing() -> None:
    label = expected("movie", name=("Arrival",), area=NONE_LABEL, category=("movie",))
    answer = {
        "summary": "s",
        "category": "science fiction movie",
        "tags": [],
        "entities": [{"title": "Arrival", "year_hint": 2016}],
    }

    score = score_answer(label, "movie", answer)

    assert (score.name_correct, score.area_correct, score.category_correct) == (True, None, True)


def test_a_wrong_category_is_not_correct() -> None:
    assert (
        score_answer(expected(), "place", place_answer(category="bakery")).category_correct is False
    )


def generic_label() -> ExpectedAnswer:
    return expected("none", name=NONE_LABEL, area=NONE_LABEL, category=("football",))


def test_an_invented_team_in_a_generic_answer_is_pending_never_clean() -> None:
    answer = {
        "summary": "Galatasaray beat Fenerbahçe 3-1.",
        "category": "football match",
        "tags": ["derby"],
    }

    score = score_answer(generic_label(), None, answer)

    assert score.hallucinated_name is NameCheck.PENDING
    assert score.category_correct is True


def test_a_generic_answer_with_the_labelled_name_anywhere_is_correct() -> None:
    label = expected("none", name=("Galatasaray",), area=NONE_LABEL, category=("football",))
    answer = {"summary": "Galatasaray fans sing.", "category": "football", "tags": []}

    score = score_answer(label, None, answer)

    assert score.name_correct is True
    assert score.hallucinated_name is NameCheck.NOT_APPLICABLE


def test_the_answer_is_read_through_the_schema_of_the_type_the_model_picked() -> None:
    # Labelled a place, but the model picked no type: its free text is searched.
    answer = {"summary": "Example Roasters in Karaköy.", "category": "cafe", "tags": []}

    score = score_answer(expected(), None, answer)

    assert (score.name_correct, score.area_correct) == (True, True)


def test_an_area_the_picked_schema_has_no_field_for_is_found_in_its_text() -> None:
    label = expected("movie", name=("Arrival",), area=("Montana",), category=("movie",))
    answer = {
        "summary": "Arrival, shot in Montana.",
        "category": "movie",
        "tags": [],
        "entities": [{"title": "Arrival", "year_hint": None}],
    }

    assert score_answer(label, "movie", answer).area_correct is True


def test_a_place_answer_on_a_case_labelled_none_is_checked_automatically() -> None:
    label = expected("none", name=NONE_LABEL, area=NONE_LABEL, category=("cafe",))

    score = score_answer(label, "place", place_answer(mention(name="Invented Bistro")))

    assert score.hallucinated_name is NameCheck.INVENTED
