"""Sends every case to every candidate: first the type, then production's extraction for it.

Production decides a post's type with the decision model, then extracts it, and
calls the video model only when the text named nothing (`docs/ARCHITECTURE.md`
§3.3). The comparison asks each candidate to do both, so it covers every kind
of post, and never shows it the label:

1. **The type step.** The candidate gets production's type question
   (`classify_type_question`) as the system message, the post's collection,
   caption and transcript (production's `extraction_input` wording) and the
   media, and answers with one of production's options: every registered type
   with its description, or "none of these" (`classify_none_option`). A test
   keeps these equal to what `PostClassifier` asks.
2. **The extraction step.** Production's escalation request for the type the
   candidate picked: `Extractor.ask_escalation_model`, the same wording, the
   type's schema and the same settings as `extract`, for any type.

The label is read only after both steps, to score. The candidates are built by
`app.models.factory` with production's settings (`production.py`), with one
attempt and no retry, so every failure shows. A step that fails ends the
attempt; the extraction step is sent only after a usable type.

The order is run by run, case by case, model by model, so a slow hour or a
provider's bad minute is spread over every model. `CONCURRENT_REQUESTS`
attempts are in flight at the same time.

**Costs.** Each call sets its worst-case estimate aside in the spending ledger
before it is sent, and replaces it with the charge OpenRouter reports. Each
call records where its cost comes from (`ChargeSource`): `MEASURED` from the
reply's `usage.cost`, `UNKNOWN` for a reply without one, `ESTIMATE` when no
reply reached the spike. The last covers a reply that is not JSON at all: the
provider client rejects it with its usage, so the ledger keeps its estimate.
Muhammed accepted that on 2 Dec 2026; OpenRouter's dashboard has the real total.
"""

import asyncio
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import httpx

from app.agent.replies.templates import FALLBACK_LANGUAGE
from app.models.base import (
    GenerationRequest,
    GenerationResult,
    Generator,
    Image,
    Message,
    OutputSchema,
    Video,
)
from app.models.errors import ModelError, ModelResponseError
from app.models.factory import build_model_clients
from app.pipeline.media.storage import MediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.classify import NONE_OF_THESE
from app.pipeline.steps.extract import Extractor, PostText
from app.types.registry import CONTENT_TYPES
from scripts.spikes.model_choices.budget import Reservation, SpendLedger
from scripts.spikes.video_models.cases import MediaKind, VideoCase
from scripts.spikes.video_models.media import PreparedMedia
from scripts.spikes.video_models.production import candidate_model_settings
from scripts.spikes.video_models.scoring import AnswerScore, score_answer
from scripts.spikes.video_models.settings import (
    CONCURRENT_REQUESTS,
    ESTIMATE_SAFETY_FACTOR,
    FRAMES_PER_VIDEO,
    IMAGE_TOKENS,
    TEXT_CHARACTERS_PER_TOKEN,
    TOKENS_PER_MILLION,
    VIDEO_TOKENS_PER_SECOND,
    CandidateModel,
    MediaInput,
)

logger = logging.getLogger(__name__)

_LATENCY_DECIMALS = 3
TYPE_SCHEMA_NAME = "saved_post_type"
TYPE_FIELD = "type"
# The calls of one attempt: the type step, then the extraction step.
CALLS_PER_ATTEMPT = 2


class Step(StrEnum):
    """The calls of one attempt, in order."""

    TYPE = "type"
    EXTRACTION = "extraction"


class ChargeSource(StrEnum):
    """Where a call's cost comes from.

    Attributes:
        MEASURED: OpenRouter's `usage.cost` on the reply.
        UNKNOWN: A reply came back without a usable `usage.cost`.
        ESTIMATE: No reply reached the spike: the call failed, or the provider
            client rejected a reply that was not JSON, and its usage with it.
            The ledger keeps the call's estimate.
    """

    MEASURED = "measured"
    UNKNOWN = "unknown"
    ESTIMATE = "estimate"


class AttemptOutcome(StrEnum):
    """How one attempt ended.

    Attributes:
        ANSWERED: Both steps gave a usable answer.
        INVALID_OUTPUT: A reply came back, but it was empty, not JSON, broke the
            schema, or named a type that is not an option.
        ERROR: A call failed: an HTTP error, a timeout, or no response.
    """

    ANSWERED = "answered"
    INVALID_OUTPUT = "invalid_output"
    ERROR = "error"


@dataclass(frozen=True)
class CallRecord:
    """One call of an attempt.

    Attributes:
        step: Which step.
        latency_seconds: From sending the request to the reply or the failure.
        cost_usd: What OpenRouter charged; `None` unless `charge` is `MEASURED`.
        charge: Where the cost comes from.
        served_model: The model id OpenRouter reported, such as a dated id.
        provider: The upstream provider OpenRouter's routing metadata names.
    """

    step: Step
    latency_seconds: float
    cost_usd: float | None
    charge: ChargeSource
    served_model: str | None
    provider: str | None


@dataclass(frozen=True)
class Attempt:
    """One case sent to one model once: the type step and, after a usable type, the extraction.

    Attributes:
        case_id: The case.
        model_id: The candidate model that was asked.
        run: Which of the runs, from 1.
        outcome: How it ended.
        failed_step: The step that failed, unless the attempt was answered.
        inferred_type: The type the candidate picked, or "none"; `None` if the
            type step gave no usable answer.
        calls: The calls that were sent, in order.
        error: The error's class and message for a failure. These messages
            hold fixed words, the model id and a status, never content.
        answer: The schema-valid extraction, for `ANSWERED`.
        score: The answer's score against the label, for `ANSWERED`.
    """

    case_id: str
    model_id: str
    run: int
    outcome: AttemptOutcome
    failed_step: Step | None
    inferred_type: str | None
    calls: tuple[CallRecord, ...]
    error: str | None
    answer: dict[str, object] | None
    score: AnswerScore | None

    @property
    def latency_seconds(self) -> float:
        """Return the time of all its calls together."""
        return round(sum(call.latency_seconds for call in self.calls), _LATENCY_DECIMALS)

    @property
    def charge(self) -> ChargeSource:
        """Return `MEASURED` if every call was, else `ESTIMATE` if any call is, else `UNKNOWN`."""
        sources = {call.charge for call in self.calls}
        if sources <= {ChargeSource.MEASURED}:
            return ChargeSource.MEASURED
        if ChargeSource.ESTIMATE in sources:
            return ChargeSource.ESTIMATE
        return ChargeSource.UNKNOWN

    @property
    def cost_usd(self) -> float | None:
        """Return the charge of all its calls, when every one was measured."""
        if self.charge is not ChargeSource.MEASURED:
            return None
        return sum(call.cost_usd or 0.0 for call in self.calls)


class RecordingGenerator(Generator):
    """Passes one request to a candidate and keeps its reply and how long it took.

    Attributes:
        reply: The candidate's reply, once it answered.
        latency_seconds: How long the call took, answered or failed.
    """

    def __init__(self, candidate: Generator) -> None:
        """Wrap a candidate.

        Args:
            candidate: The candidate's client.
        """
        self._candidate = candidate
        self.reply: GenerationResult | None = None
        self.latency_seconds = 0.0

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Send the request to the candidate, timing it.

        Args:
            request: The request.

        Returns:
            The candidate's reply.

        Raises:
            ModelError: If the candidate's call failed.
        """
        started = time.perf_counter()
        try:
            self.reply = await self._candidate.generate(request)
        finally:
            self.latency_seconds = round(time.perf_counter() - started, _LATENCY_DECIMALS)
        return self.reply

    def record(self, step: Step) -> CallRecord:
        """Return what this call cost and who served it.

        Args:
            step: Which step the call was.

        Returns:
            The call's record.
        """
        reply = self.reply
        if reply is None:
            charge = ChargeSource.ESTIMATE
        elif reply.cost_usd is None:
            charge = ChargeSource.UNKNOWN
        else:
            charge = ChargeSource.MEASURED
        return CallRecord(
            step=step,
            latency_seconds=self.latency_seconds,
            cost_usd=reply.cost_usd if reply is not None else None,
            charge=charge,
            served_model=reply.model if reply is not None else None,
            provider=reply.provider if reply is not None else None,
        )


class TypeAnswerError(ModelResponseError):
    """The type step's reply named no option."""


@dataclass(frozen=True)
class ComparisonSetup:
    """What every attempt of a live run shares.

    Attributes:
        generators: Each candidate's client, by model id.
        store: The extract step's media store. Never used: the extraction step
            gets its media directly.
        temperature: Production's extraction temperature, for both steps.
        max_output_tokens: Production's extraction output limit, for both steps.
    """

    generators: Mapping[str, Generator]
    store: MediaStore
    temperature: float
    max_output_tokens: int


@dataclass(frozen=True)
class _Request:
    case: VideoCase
    media: PreparedMedia
    model: CandidateModel
    run: int


def type_options() -> dict[str, str]:
    """Return production's type options: every registered type, then "none of these".

    Returns:
        Each option's key and what it covers, as `PostClassifier` asks them.
    """
    options = {content_type.name: content_type.description for content_type in CONTENT_TYPES.all()}
    options[NONE_OF_THESE] = PIPELINE_PROMPTS.classify_none_option
    return options


def type_request(
    post: PostText, media: Sequence[Video | Image], *, temperature: float, max_output_tokens: int
) -> GenerationRequest:
    """Build the type step's request: production's type question, the post and its media.

    Args:
        post: The post's text, as the extraction step reads it.
        media: The video, image or frames.
        temperature: Sampling temperature.
        max_output_tokens: Upper limit on the reply's length.

    Returns:
        A request whose reply is a JSON object with one field, the chosen option.
    """
    options = type_options()
    schema = {
        "type": "object",
        "properties": {
            TYPE_FIELD: {
                "type": "string",
                "enum": list(options),
                "description": "\n".join(f"{key}: {text}" for key, text in options.items()),
            }
        },
        "required": [TYPE_FIELD],
        "additionalProperties": False,
    }
    return GenerationRequest(
        messages=[
            Message(role="system", content=PIPELINE_PROMPTS.classify_type_question),
            Message(role="user", content=[post_text(post), *media]),
        ],
        output_schema=OutputSchema(name=TYPE_SCHEMA_NAME, schema=schema),
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


def post_text(post: PostText) -> str:
    """Return the post's collection, caption and transcript in production's wording.

    The cases record no user language, so the save note is asked in
    `FALLBACK_LANGUAGE`, as production asks it for a user whose language is
    not known yet; the extraction step sends `note_language=None` for the same.
    """
    missing = PIPELINE_PROMPTS.missing_value
    return PIPELINE_PROMPTS.extraction_input.format(
        note_language=FALLBACK_LANGUAGE,
        collection=post.collection or missing,
        caption=post.caption or missing,
        transcript=post.transcript or missing,
    )


def estimate_call_usd(
    model: CandidateModel, case: VideoCase, media: PreparedMedia, max_output_tokens: int
) -> float:
    """Return the most one call is expected to cost, on the generous side.

    The same bound serves both steps: the media's tokens (by length for a
    video, per frame, one picture for an image), all the wording of both steps,
    the post's text and the largest schema, plus the full output limit, at the
    model's most expensive endpoint, then the safety factor. It reads nothing
    of the label.

    Args:
        model: The candidate.
        case: The case, for its text.
        media: The case's media.
        max_output_tokens: Production's output limit.

    Returns:
        The estimate in US dollars.
    """
    text = (
        PIPELINE_PROMPTS.classify_type_question,
        *type_options().values(),
        PIPELINE_PROMPTS.extraction_system,
        PIPELINE_PROMPTS.escalation_system,
        post_text(PostText(caption=case.caption, collection=case.collection, transcript=None)),
        case.transcript or "",
    )
    characters = sum(len(part) for part in text) + _largest_schema_characters()
    input_tokens = characters / TEXT_CHARACTERS_PER_TOKEN + _media_tokens(model, media)
    usd = (
        input_tokens * model.input_usd_per_million
        + max_output_tokens * model.output_usd_per_million
    ) / TOKENS_PER_MILLION
    return usd * ESTIMATE_SAFETY_FACTOR


def _largest_schema_characters() -> int:
    type_names: list[str | None] = [content_type.name for content_type in CONTENT_TYPES.all()]
    return max(
        len(json.dumps(CONTENT_TYPES.extraction_schema(type_name).model_json_schema()))
        for type_name in [*type_names, None]
    )


def _media_tokens(model: CandidateModel, media: PreparedMedia) -> float:
    if media.kind is MediaKind.IMAGE:
        return IMAGE_TOKENS
    if model.media_input is MediaInput.FRAMES:
        return FRAMES_PER_VIDEO * IMAGE_TOKENS
    return (media.duration_seconds or 0.0) * VIDEO_TOKENS_PER_SECOND


def build_generators(
    http_client: httpx.AsyncClient, models: Sequence[CandidateModel], api_key: str
) -> dict[str, Generator]:
    """Create each candidate's client as production creates `ESCALATION_MODEL`'s.

    Args:
        http_client: A client from `app.models.factory.open_http_client`.
        models: The candidates.
        api_key: The OpenRouter key.

    Returns:
        The escalation client of each candidate, by model id.
    """
    return {
        model.model_id: build_model_clients(
            candidate_model_settings(api_key, model.model_id), http_client
        ).escalation_generator
        for model in models
    }


async def run_comparison(
    setup: ComparisonSetup,
    models: Sequence[CandidateModel],
    cases: Sequence[VideoCase],
    media: Sequence[PreparedMedia],
    runs: int,
    ledger: SpendLedger,
    attempts: list[Attempt],
) -> None:
    """Send every case to every model `runs` times, adding each attempt as it finishes.

    Args:
        setup: The candidates' clients and production's settings.
        models: The candidates, in report order.
        cases: The cases.
        media: Each case's prepared media, in the same order as `cases`.
        runs: How often each case goes to each model.
        ledger: Sets each call's estimate aside before it is sent.
        attempts: Where finished attempts are added, so a run that stops early
            keeps what it measured.

    Raises:
        ExceptionGroup: Holding `SpendCapExceededError` if a call would pass
            the cap. The attempts still in flight are then cancelled.
    """
    slots = asyncio.Semaphore(CONCURRENT_REQUESTS)

    async def send(request: _Request) -> None:
        async with slots:
            attempts.append(await _attempt(setup, request, ledger))

    async with asyncio.TaskGroup() as group:
        for run in range(1, runs + 1):
            for case, prepared in zip(cases, media, strict=True):
                for model in models:
                    group.create_task(send(_Request(case, prepared, model, run)))


async def _attempt(setup: ComparisonSetup, request: _Request, ledger: SpendLedger) -> Attempt:
    case, model = request.case, request.model
    post = PostText(caption=case.caption, collection=case.collection, transcript=case.transcript)
    parts = request.media.parts_for(model.media_input)
    estimate = estimate_call_usd(model, case, request.media, setup.max_output_tokens)
    generator = setup.generators[model.model_id]
    calls: list[CallRecord] = []
    inferred: str | None = None
    try:
        inferred = await _ask_type(generator, post, parts, setup, ledger, estimate, calls)
        answer = await _ask_extraction(
            generator, inferred, post, parts, setup, ledger, estimate, calls
        )
    except ModelResponseError as error:
        attempt = _failed(request, AttemptOutcome.INVALID_OUTPUT, inferred, calls, error)
    except ModelError as error:
        attempt = _failed(request, AttemptOutcome.ERROR, inferred, calls, error)
    else:
        attempt = Attempt(
            case_id=case.id,
            model_id=model.model_id,
            run=request.run,
            outcome=AttemptOutcome.ANSWERED,
            failed_step=None,
            inferred_type=inferred,
            calls=tuple(calls),
            error=None,
            answer=answer,
            score=score_answer(case.expected, _type_name(inferred), answer),
        )
    logger.info(
        "attempt_finished",
        extra={
            "case": case.id,
            "model": model.model_id,
            "run": request.run,
            "outcome": attempt.outcome,
            "latency_seconds": attempt.latency_seconds,
            "charge": attempt.charge,
        },
    )
    return attempt


async def _ask_type(
    generator: Generator,
    post: PostText,
    parts: Sequence[Video | Image],
    setup: ComparisonSetup,
    ledger: SpendLedger,
    estimate: float,
    calls: list[CallRecord],
) -> str:
    recorder = RecordingGenerator(generator)
    reservation = ledger.reserve(estimate)
    try:
        reply = await recorder.generate(
            type_request(
                post,
                parts,
                temperature=setup.temperature,
                max_output_tokens=setup.max_output_tokens,
            )
        )
    finally:
        _settle(recorder, Step.TYPE, ledger, reservation, calls)
    return _chosen_type(reply)


def _chosen_type(reply: GenerationResult) -> str:
    """Return the option a type reply picked, if the whole reply follows the type schema.

    The schema is one required field and no other (`additionalProperties: false`),
    so a reply with any other field is invalid, as is a value that is no option.

    Raises:
        TypeAnswerError: If the reply is not exactly `{"type": <an option>}`.
    """
    structured = reply.structured or {}
    chosen = structured.get(TYPE_FIELD)
    if set(structured) != {TYPE_FIELD} or not isinstance(chosen, str):
        problem = "does not follow the type schema"
    elif chosen not in type_options():
        problem = "answered no type option"
    else:
        return chosen
    raise TypeAnswerError(
        f"generate with {reply.model} {problem}", operation="generate", model=reply.model
    )


async def _ask_extraction(
    generator: Generator,
    inferred: str,
    post: PostText,
    parts: Sequence[Video | Image],
    setup: ComparisonSetup,
    ledger: SpendLedger,
    estimate: float,
    calls: list[CallRecord],
) -> dict[str, object]:
    recorder = RecordingGenerator(generator)
    # Only the escalation request is sent; the text model and the store are never used.
    extractor = Extractor(
        recorder,
        recorder,
        CONTENT_TYPES,
        PIPELINE_PROMPTS,
        setup.store,
        temperature=setup.temperature,
        max_output_tokens=setup.max_output_tokens,
    )
    reservation = ledger.reserve(estimate)
    try:
        extraction, _, _ = await extractor.ask_escalation_model(
            _type_name(inferred), post, list(parts), note_language=None
        )
    finally:
        _settle(recorder, Step.EXTRACTION, ledger, reservation, calls)
    return extraction.model_dump(mode="json")


def _settle(
    recorder: RecordingGenerator,
    step: Step,
    ledger: SpendLedger,
    reservation: Reservation,
    calls: list[CallRecord],
) -> None:
    record = recorder.record(step)
    calls.append(record)
    ledger.settle(reservation, record.cost_usd)


def _type_name(inferred: str) -> str | None:
    return None if inferred == NONE_OF_THESE else inferred


def _failed(
    request: _Request,
    outcome: AttemptOutcome,
    inferred: str | None,
    calls: list[CallRecord],
    error: ModelError,
) -> Attempt:
    return Attempt(
        case_id=request.case.id,
        model_id=request.model.model_id,
        run=request.run,
        outcome=outcome,
        failed_step=calls[-1].step if calls else Step.TYPE,
        inferred_type=inferred,
        calls=tuple(calls),
        error=f"{type(error).__name__}: {error}",
        answer=None,
        score=None,
    )
