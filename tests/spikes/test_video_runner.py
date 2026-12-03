import base64
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.agent.replies.templates import FALLBACK_LANGUAGE
from app.models.base import ChoiceQuestion
from app.models.factory import open_http_client
from app.models.fakes import FakeClassifier
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.classify import PostClassifier
from app.pipeline.steps.extract import PostText
from app.types.registry import CONTENT_TYPES
from scripts.spikes.model_choices.budget import SpendCapExceededError, SpendLedger
from scripts.spikes.video_models.cases import NONE_LABEL, VideoCase
from scripts.spikes.video_models.media import prepare_media
from scripts.spikes.video_models.production import (
    candidate_model_settings,
    production_pipeline_settings,
)
from scripts.spikes.video_models.report import summarize
from scripts.spikes.video_models.runner import (
    CALLS_PER_ATTEMPT,
    TYPE_SCHEMA_NAME,
    Attempt,
    AttemptOutcome,
    ChargeSource,
    ComparisonSetup,
    Step,
    build_generators,
    estimate_call_usd,
    post_text,
    run_comparison,
    type_options,
)
from scripts.spikes.video_models.scoring import NameCheck
from scripts.spikes.video_models.settings import (
    CANDIDATE_MODELS,
    FRAMES_PER_VIDEO,
    IMAGE_TOKENS,
    TOKENS_PER_MILLION,
    VIDEO_TOKENS_PER_SECOND,
    CandidateModel,
    MediaInput,
)
from tests.pipeline.support import assert_type_schema_with_reply_fields
from tests.spikes.video_support import (
    FRAME_BYTES,
    PLACE_ANSWER,
    PRIVATE_CAPTION,
    REPLY_COST,
    TYPE_COST,
    VIDEO_SECONDS,
    Answer,
    FakeMediaReader,
    FakeOpenRouter,
    case_line,
    fixture_reply,
    write_media,
)

VIDEO_MODEL = CANDIDATE_MODELS[0]
# No candidate takes frames since DeepSeek was dropped; the frames path is checked with this one.
FRAMES_MODEL = CandidateModel("test/frames-only", MediaInput.FRAMES, False, 0.60, 2.40)
GENEROUS_CAP = 100.0
FAKE_KEY = "sk-test-not-a-real-key"
PIPELINE = production_pipeline_settings()
NAMED = ("Example Roasters",)
INVALID_CHARGE = 0.04


def labelled_case(
    tmp_path: Path,
    index: int = 0,
    *,
    type_name: str = "place",
    name: object = NAMED,
    area: object = ("Kadıköy",),
    category: object = ("cafe", "coffee shop"),
) -> VideoCase:
    return VideoCase.model_validate(
        case_line(
            write_media(tmp_path / "media", f"case-{index}.mp4"),
            case_id=f"case-{index}",
            type_name=type_name,
            name=name,
            area=area,
            category=category,
        )
    )


async def compare(
    tmp_path: Path,
    fake: FakeOpenRouter,
    models: Sequence[CandidateModel],
    *,
    cases: Sequence[VideoCase] | None = None,
    runs: int = 1,
    ledger: SpendLedger | None = None,
) -> list[Attempt]:
    case_list = list(cases) if cases is not None else [labelled_case(tmp_path)]
    media = list(await prepare_media(case_list, FakeMediaReader(), models))
    attempts: list[Attempt] = []
    key_settings = candidate_model_settings(FAKE_KEY, models[0].model_id)
    async with open_http_client(key_settings, fake.transport()) as http_client:
        setup = ComparisonSetup(
            generators=build_generators(http_client, models, FAKE_KEY),
            store=LocalMediaStore(tmp_path / "never-used"),
            temperature=PIPELINE.extraction_temperature,
            max_output_tokens=PIPELINE.extraction_max_output_tokens,
        )
        await run_comparison(
            setup,
            models,
            case_list,
            media,
            runs,
            ledger or SpendLedger(cap_usd=GENEROUS_CAP, spent_before_usd=0.0),
            attempts,
        )
    return attempts


def media_parts(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [part for part in body["messages"][1]["content"] if part["type"] != "text"]


def post_text_part(body: dict[str, Any]) -> dict[str, Any]:
    (text,) = [part for part in body["messages"][1]["content"] if part["type"] == "text"]
    return dict(text)


EXPECTED_POST_TEXT = PIPELINE_PROMPTS.extraction_input.format(
    note_language=FALLBACK_LANGUAGE,
    collection="Food",
    caption=PRIVATE_CAPTION,
    transcript=PIPELINE_PROMPTS.missing_value,
)


def test_post_text_asks_the_note_in_the_language_production_falls_back_to() -> None:
    text = post_text(PostText(caption="synthetic caption", collection=None, transcript="words"))

    assert text == PIPELINE_PROMPTS.extraction_input.format(
        note_language=FALLBACK_LANGUAGE,
        collection=PIPELINE_PROMPTS.missing_value,
        caption="synthetic caption",
        transcript="words",
    )


async def test_the_type_step_asks_productions_type_question_with_the_post_and_media(
    tmp_path: Path,
) -> None:
    fake = FakeOpenRouter()

    await compare(tmp_path, fake, [VIDEO_MODEL])

    (body,) = fake.type_bodies()
    assert body["model"] == VIDEO_MODEL.model_id
    assert body["messages"][0] == {
        "role": "system",
        "content": PIPELINE_PROMPTS.classify_type_question,
    }
    assert post_text_part(body) == {"type": "text", "text": EXPECTED_POST_TEXT}
    (video,) = media_parts(body)
    assert video["video_url"]["url"] == (
        "data:video/mp4;base64," + base64.b64encode(b"synthetic video").decode()
    )
    schema = body["response_format"]["json_schema"]
    assert (schema["name"], schema["strict"]) == (TYPE_SCHEMA_NAME, True)
    assert schema["schema"]["properties"]["type"]["enum"] == list(type_options())
    assert (body["temperature"], body["max_tokens"]) == (
        PIPELINE.extraction_temperature,
        PIPELINE.extraction_max_output_tokens,
    )


async def test_the_type_options_and_question_are_the_ones_production_asks() -> None:
    classifier = FakeClassifier()
    production = PostClassifier(
        classifier, CONTENT_TYPES, PIPELINE_PROMPTS, is_list_min_probability=0.5
    )

    await production.classify([], caption=None, collection=None)

    (_, questions) = classifier.calls[0]
    (type_question,) = [question for question in questions if isinstance(question, ChoiceQuestion)]
    assert dict(type_question.options) == type_options()
    assert type_question.instructions == PIPELINE_PROMPTS.classify_type_question


@pytest.mark.parametrize("picked", ["place", "movie", "study", NONE_LABEL])
async def test_the_extraction_step_is_productions_request_for_the_type_the_model_picked(
    tmp_path: Path, picked: str
) -> None:
    fake = FakeOpenRouter(lambda request, body: fixture_reply(PLACE_ANSWER), type_answer=picked)

    await compare(tmp_path, fake, [VIDEO_MODEL])

    (body,) = fake.extraction_bodies()
    type_name = None if picked == NONE_LABEL else picked
    assert body["messages"][0] == {
        "role": "system",
        "content": PIPELINE_PROMPTS.extraction_system + "\n\n" + PIPELINE_PROMPTS.escalation_system,
    }
    assert post_text_part(body) == {"type": "text", "text": EXPECTED_POST_TEXT}
    schema = body["response_format"]["json_schema"]["schema"]
    assert_type_schema_with_reply_fields(schema, CONTENT_TYPES.extraction_schema(type_name))


async def test_the_label_never_reaches_a_request(tmp_path: Path) -> None:
    named_place = labelled_case(tmp_path, category=("cafe",))
    untyped = labelled_case(
        tmp_path, type_name="none", name=NONE_LABEL, area=NONE_LABEL, category=("x",)
    )
    first, second = FakeOpenRouter(), FakeOpenRouter()

    await compare(tmp_path, first, [VIDEO_MODEL], cases=[named_place])
    await compare(tmp_path, second, [VIDEO_MODEL], cases=[untyped])

    assert first.bodies == second.bodies
    assert "Example Roasters" not in str(first.bodies)


async def test_an_image_only_model_gets_the_frames_in_both_steps(tmp_path: Path) -> None:
    fake = FakeOpenRouter()

    await compare(tmp_path, fake, [FRAMES_MODEL])

    for body in fake.bodies:
        parts = media_parts(body)
        assert len(parts) == FRAMES_PER_VIDEO
        assert {part["image_url"]["url"] for part in parts} == {
            "data:image/jpeg;base64," + base64.b64encode(FRAME_BYTES).decode()
        }


async def test_an_answer_is_scored_with_its_type_charges_and_providers(tmp_path: Path) -> None:
    ledger = SpendLedger(cap_usd=GENEROUS_CAP, spent_before_usd=0.0)

    (attempt,) = await compare(tmp_path, FakeOpenRouter(), [VIDEO_MODEL], ledger=ledger)

    assert attempt.outcome is AttemptOutcome.ANSWERED
    assert attempt.inferred_type == "place"
    assert [call.step for call in attempt.calls] == [Step.TYPE, Step.EXTRACTION]
    assert {call.provider for call in attempt.calls} == {"Google AI Studio"}
    assert attempt.calls[1].served_model == "google/gemini-3.5-flash-lite-20260721"
    assert attempt.charge is ChargeSource.MEASURED
    assert attempt.cost_usd == pytest.approx(TYPE_COST + REPLY_COST)
    assert attempt.score is not None
    assert (attempt.score.name_correct, attempt.score.area_correct) == (True, True)
    assert ledger.returned_usd == pytest.approx(TYPE_COST + REPLY_COST)
    assert ledger.unconfirmed_usd == 0.0


async def test_a_generic_answer_is_scored_in_its_free_text(tmp_path: Path) -> None:
    case = labelled_case(
        tmp_path, type_name="none", name=("Galatasaray",), area=NONE_LABEL, category=("football",)
    )
    answer = {"summary": "Galatasaray fans in a stadium.", "category": "football", "tags": []}
    fake = FakeOpenRouter(lambda request, body: fixture_reply(answer), type_answer=NONE_LABEL)

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL], cases=[case])

    assert attempt.inferred_type == NONE_LABEL
    assert attempt.score is not None
    assert (attempt.score.name_correct, attempt.score.category_correct) == (True, True)


async def test_every_case_goes_to_every_model_in_every_run_in_two_calls(tmp_path: Path) -> None:
    fake = FakeOpenRouter()
    cases = [labelled_case(tmp_path, index) for index in range(2)]

    attempts = await compare(tmp_path, fake, CANDIDATE_MODELS, cases=cases, runs=3)

    keys = {(attempt.case_id, attempt.model_id, attempt.run) for attempt in attempts}
    assert len(attempts) == len(keys) == 2 * len(CANDIDATE_MODELS) * 3
    assert len(fake.requests) == len(attempts) * CALLS_PER_ATTEMPT


async def test_a_type_that_is_not_an_option_ends_the_attempt_as_invalid(tmp_path: Path) -> None:
    fake = FakeOpenRouter(type_reply=lambda request, body: fixture_reply({"type": "sport"}))

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL])

    assert attempt.outcome is AttemptOutcome.INVALID_OUTPUT
    assert attempt.failed_step is Step.TYPE
    assert attempt.inferred_type is None
    assert fake.extraction_bodies() == []
    assert attempt.calls[0].charge is ChargeSource.MEASURED


async def test_a_failed_call_is_an_error_and_is_not_retried(tmp_path: Path) -> None:
    fake = FakeOpenRouter(
        type_reply=lambda request, body: httpx.Response(503, json={"error": {"code": 503}})
    )
    ledger = SpendLedger(cap_usd=GENEROUS_CAP, spent_before_usd=0.0)

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL], ledger=ledger)

    assert len(fake.requests) == 1
    assert fake.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"
    assert attempt.outcome is AttemptOutcome.ERROR
    assert attempt.failed_step is Step.TYPE
    assert attempt.error is not None
    assert "HTTP 503" in attempt.error
    assert attempt.charge is ChargeSource.ESTIMATE
    assert ledger.unconfirmed_usd > 0


async def test_a_failed_extraction_keeps_the_type_the_model_picked(tmp_path: Path) -> None:
    fake = FakeOpenRouter(lambda request, body: httpx.Response(503, json={"error": {"code": 503}}))

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL])

    assert attempt.outcome is AttemptOutcome.ERROR
    assert attempt.failed_step is Step.EXTRACTION
    assert attempt.inferred_type == "place"
    assert [call.charge for call in attempt.calls] == [
        ChargeSource.MEASURED,
        ChargeSource.ESTIMATE,
    ]


async def test_a_reply_without_a_charge_is_unknown(tmp_path: Path) -> None:
    fake = FakeOpenRouter(lambda request, body: fixture_reply(cost=None))

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL])

    assert attempt.outcome is AttemptOutcome.ANSWERED
    assert attempt.charge is ChargeSource.UNKNOWN
    assert attempt.cost_usd is None


@pytest.mark.parametrize(
    ("content", "charge", "measured_attempts", "at_estimate"),
    [
        ({"summary": "s", "category": "c"}, ChargeSource.MEASURED, 3, 0),
        ("not JSON", ChargeSource.ESTIMATE, 0, 3),
        ("", ChargeSource.ESTIMATE, 0, 3),
    ],
    ids=["schema-invalid-json", "not-json", "empty"],
)
async def test_an_all_invalid_run_reaches_the_ledger_and_the_cost_summary(
    tmp_path: Path,
    content: object,
    charge: ChargeSource,
    measured_attempts: int,
    at_estimate: int,
) -> None:
    fake = FakeOpenRouter(lambda request, body: fixture_reply(content, cost=INVALID_CHARGE))
    ledger = SpendLedger(cap_usd=GENEROUS_CAP, spent_before_usd=0.0)
    case = labelled_case(tmp_path)
    (media,) = await prepare_media([case], FakeMediaReader(), [VIDEO_MODEL])
    estimate = estimate_call_usd(VIDEO_MODEL, case, media, PIPELINE.extraction_max_output_tokens)

    attempts = await compare(tmp_path, fake, [VIDEO_MODEL], cases=[case], runs=3, ledger=ledger)
    summary = summarize(VIDEO_MODEL.model_id, [case], attempts)

    assert {attempt.outcome for attempt in attempts} == {AttemptOutcome.INVALID_OUTPUT}
    assert {attempt.failed_step for attempt in attempts} == {Step.EXTRACTION}
    assert {attempt.calls[1].charge for attempt in attempts} == {charge}
    assert summary.estimated_charges == at_estimate
    # The type was right, but an attempt that ends invalid earns no type credit.
    assert summary.type_correct.count == 0
    assert {attempt.inferred_type for attempt in attempts} == {"place"}
    if measured_attempts:
        assert summary.mean_cost_usd == pytest.approx(TYPE_COST + INVALID_CHARGE)
        assert ledger.returned_usd == pytest.approx(3 * (TYPE_COST + INVALID_CHARGE))
        assert ledger.unconfirmed_usd == 0.0
    else:
        assert summary.mean_cost_usd is None
        assert ledger.returned_usd == pytest.approx(3 * TYPE_COST)
        assert ledger.unconfirmed_usd == pytest.approx(3 * estimate)


async def test_a_call_that_could_pass_the_cap_is_never_sent(tmp_path: Path) -> None:
    fake = FakeOpenRouter()
    ledger = SpendLedger(cap_usd=1e-9, spent_before_usd=0.0)

    with pytest.raises(ExceptionGroup) as raised:
        await compare(tmp_path, fake, [VIDEO_MODEL], ledger=ledger)

    assert raised.group_contains(SpendCapExceededError)
    assert fake.requests == []


async def test_estimates_follow_the_media_the_model_sees_and_ignore_the_label(
    tmp_path: Path,
) -> None:
    case = labelled_case(tmp_path)
    other_label = labelled_case(tmp_path, type_name="none", name=NONE_LABEL, area=NONE_LABEL)
    max_tokens = PIPELINE.extraction_max_output_tokens
    video = CandidateModel("a/video", MediaInput.VIDEO, True, 1.0, 0.0)
    frames = CandidateModel("a/frames", MediaInput.FRAMES, False, 1.0, 0.0)
    output_only = CandidateModel("a/output", MediaInput.VIDEO, True, 0.0, 1.0)
    (media,) = await prepare_media([case], FakeMediaReader(), [video, frames])

    media_difference = estimate_call_usd(video, case, media, max_tokens) - estimate_call_usd(
        frames, case, media, max_tokens
    )

    assert media_difference == pytest.approx(
        2
        * (VIDEO_SECONDS * VIDEO_TOKENS_PER_SECOND - FRAMES_PER_VIDEO * IMAGE_TOKENS)
        / TOKENS_PER_MILLION
    )
    assert estimate_call_usd(output_only, case, media, max_tokens) == pytest.approx(
        2 * max_tokens / TOKENS_PER_MILLION
    )
    assert estimate_call_usd(video, case, media, max_tokens) == estimate_call_usd(
        video, other_label, media, max_tokens
    )


async def test_a_name_check_on_a_generic_answer_waits_for_a_person(tmp_path: Path) -> None:
    case = labelled_case(
        tmp_path, type_name="none", name=NONE_LABEL, area=NONE_LABEL, category=("music",)
    )
    answer = {"summary": "A crowd sings along.", "category": "concert", "tags": []}
    fake = FakeOpenRouter(lambda request, body: fixture_reply(answer), type_answer=NONE_LABEL)

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL], cases=[case])

    assert attempt.score is not None
    assert attempt.score.hallucinated_name is NameCheck.PENDING


@pytest.mark.parametrize(
    "extraction_reply",
    [
        lambda request, body: fixture_reply({"summary": "s", "category": "c"}),
        lambda request, body: httpx.Response(503, json={"error": {"code": 503}}),
    ],
    ids=["invalid-extraction", "http-failure"],
)
async def test_a_right_type_before_a_failed_extraction_earns_no_type_credit(
    tmp_path: Path, extraction_reply: Answer
) -> None:
    case = labelled_case(tmp_path)

    attempts = await compare(
        tmp_path, FakeOpenRouter(extraction_reply), [VIDEO_MODEL], cases=[case], runs=3
    )
    summary = summarize(VIDEO_MODEL.model_id, [case], attempts)

    assert {attempt.inferred_type for attempt in attempts} == {"place"}
    assert {attempt.failed_step for attempt in attempts} == {Step.EXTRACTION}
    assert summary.type_correct.count == 0


async def test_a_type_answer_with_an_extra_field_is_invalid_and_ends_the_attempt(
    tmp_path: Path,
) -> None:
    fake = FakeOpenRouter(
        type_reply=lambda request, body: fixture_reply(
            {"type": "place", "extra": "schema-invalid"}, cost=TYPE_COST
        )
    )
    ledger = SpendLedger(cap_usd=GENEROUS_CAP, spent_before_usd=0.0)

    (attempt,) = await compare(tmp_path, fake, [VIDEO_MODEL], ledger=ledger)

    assert attempt.outcome is AttemptOutcome.INVALID_OUTPUT
    assert attempt.failed_step is Step.TYPE
    assert attempt.inferred_type is None
    assert fake.extraction_bodies() == []
    assert len(fake.requests) == 1
    assert [(call.step, call.charge, call.cost_usd) for call in attempt.calls] == [
        (Step.TYPE, ChargeSource.MEASURED, TYPE_COST)
    ]
    assert ledger.returned_usd == pytest.approx(TYPE_COST)
    assert ledger.unconfirmed_usd == 0.0
