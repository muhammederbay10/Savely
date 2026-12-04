"""The failed-save notice is the model's, checked in code, or the generic error line (SAV-46).

No database and no network: the text model is a fake. Every text is synthetic.
"""

import asyncio
from dataclasses import replace

import pytest

from app.agent.replies.messenger import MAX_TEXT_BYTES
from app.agent.replies.templates import EMERGENCY_ERROR_TEXT
from app.models.base import GenerationRequest, GenerationResult
from app.models.errors import ModelCreditsError, ModelUnavailableError
from app.pipeline.recovery.failure_notice import FailureNotifier
from app.pipeline.recovery.notice_wording import (
    FAILURE_NOTICE_PROMPTS,
    FailureNoticeWriter,
    NoticeProblem,
    NoticeSource,
)
from tests.pipeline.notices import NoticeModel, notice_reply, notice_text

TIMEOUT_SECONDS = 0.2
MAX_OUTPUT_TOKENS = 400
GENERIC_ERROR = EMERGENCY_ERROR_TEXT


def writer(model: object, timeout_seconds: float = TIMEOUT_SECONDS) -> FailureNoticeWriter:
    return FailureNoticeWriter(
        model,  # type: ignore[arg-type]
        FAILURE_NOTICE_PROMPTS,
        timeout_seconds=timeout_seconds,
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )


async def test_the_model_writes_the_notice_in_the_given_language_with_the_collection() -> None:
    model = NoticeModel()

    notice = await writer(model).write("ja", "旅行")

    assert (notice.text, notice.source, notice.problem) == (
        notice_text("ja", "旅行"),
        NoticeSource.MODEL,
        None,
    )
    (request,) = model.requests
    assert request.messages[-1].content == "Language: ja\nCollection: 旅行"
    assert (request.max_output_tokens, request.tool_choice) == (MAX_OUTPUT_TOKENS, "none")


async def test_the_models_text_is_trimmed() -> None:
    notice = await writer(NoticeModel([notice_reply("  Could not save it.\n")])).write("en", None)

    assert notice.text == "Could not save it."


@pytest.mark.parametrize(
    "error",
    [
        ModelCreditsError("generate failed: HTTP 402", operation="generate", model="fake/notice"),
        ModelUnavailableError("synthetic outage", operation="generate", model="fake/notice"),
    ],
)
async def test_a_failed_model_call_sends_the_generic_error_line(error: Exception) -> None:
    notice = await writer(NoticeModel([error])).write("tr", "Filmler")  # type: ignore[list-item]

    assert (notice.text, notice.source, notice.problem) == (
        GENERIC_ERROR,
        NoticeSource.GENERIC_ERROR,
        NoticeProblem.MODEL_ERROR,
    )


class SlowModel(NoticeModel):
    async def generate(self, request: GenerationRequest) -> GenerationResult:
        await asyncio.sleep(TIMEOUT_SECONDS * 10)
        return await super().generate(request)


async def test_a_model_slower_than_the_timeout_sends_the_generic_error_line() -> None:
    notice = await writer(SlowModel()).write("tr", None)

    assert (notice.text, notice.problem) == (GENERIC_ERROR, NoticeProblem.TIMEOUT)


@pytest.mark.parametrize(
    ("reply", "collection", "problem"),
    [
        (notice_reply("Could not save", finish_reason="length"), None, NoticeProblem.CUT_OFF),
        (notice_reply("   "), None, NoticeProblem.EMPTY),
        (notice_reply("x" * (MAX_TEXT_BYTES + 1)), None, NoticeProblem.TOO_LONG),
        (notice_reply("Could not save this post."), "Food", NoticeProblem.MISSES_COLLECTION),
    ],
    ids=["cut-off", "empty", "too-long", "misses-collection"],
)
async def test_an_unusable_notice_sends_the_generic_error_line(
    reply: GenerationResult, collection: str | None, problem: NoticeProblem
) -> None:
    notice = await writer(NoticeModel([reply])).write("en", collection)

    assert (notice.text, notice.source, notice.problem) == (
        GENERIC_ERROR,
        NoticeSource.GENERIC_ERROR,
        problem,
    )
    assert notice.cost_usd == reply.cost_usd


async def test_the_collection_may_be_written_in_another_case() -> None:
    reply = notice_reply("No pude guardar esta publicación; tampoco está en RECETAS.")

    notice = await writer(NoticeModel([reply])).write("es", "Recetas")

    assert notice.source is NoticeSource.MODEL


async def test_the_output_records_who_wrote_the_notice_but_never_its_text() -> None:
    notice = await writer(NoticeModel([notice_reply("synthetic secret wording")])).write("en", None)

    recorded = notice.to_output(FAILURE_NOTICE_PROMPTS.version)

    assert "synthetic secret wording" not in str(recorded)
    assert recorded == {
        "notice_source": NoticeSource.MODEL,
        "notice_problem": None,
        "notice_cost_usd": notice.cost_usd,
        "prompts_version": FAILURE_NOTICE_PROMPTS.version,
    }


@pytest.mark.parametrize(
    "template",
    [
        "Language: {language}",
        "Language: {language}\nCollection: {collection}\n{extra}",
        "Language: {language!r}\nCollection: {collection}",
        "Language: {language\nCollection: {collection}",
    ],
)
def test_an_input_without_exactly_its_placeholders_is_refused(template: str) -> None:
    with pytest.raises(ValueError, match="input"):
        replace(FAILURE_NOTICE_PROMPTS, input=template)


def test_blank_wording_is_refused() -> None:
    with pytest.raises(ValueError, match="system"):
        replace(FAILURE_NOTICE_PROMPTS, system="  ")


async def test_with_no_time_left_before_the_callers_deadline_the_model_is_not_asked() -> None:
    model = NoticeModel()
    past = asyncio.get_running_loop().time()

    notice = await writer(model).write("tr", None, write_by=past)

    assert (notice.text, notice.problem) == (GENERIC_ERROR, NoticeProblem.NO_TIME_LEFT)
    assert model.requests == []


async def test_the_callers_deadline_cuts_a_slow_model_short_of_its_own_timeout() -> None:
    loop = asyncio.get_running_loop()
    started = loop.time()
    write_by = started + TIMEOUT_SECONDS / 4

    notice = await writer(SlowModel(), timeout_seconds=TIMEOUT_SECONDS).write(
        "tr", None, write_by=write_by
    )

    assert (notice.text, notice.problem) == (GENERIC_ERROR, NoticeProblem.TIMEOUT)
    assert loop.time() - started < TIMEOUT_SECONDS


@pytest.mark.parametrize("reserve", [0.0, -1.0])
def test_a_notifier_must_keep_some_time_for_sending(reserve: float) -> None:
    with pytest.raises(ValueError, match="send_reserve_seconds"):
        FailureNotifier(
            None,  # type: ignore[arg-type]
            NoticeModel(),  # type: ignore[arg-type]
            writer(NoticeModel()),
            send_reserve_seconds=reserve,
        )
