"""Opt-in check: one real extraction on the undated text model id passes the provider pin (SAV-50).

On 24 Nov 2026 every extraction on `TEXT_MODEL=deepseek/deepseek-v4.1-flash`
was refused, because OpenRouter's routing metadata named the served model by
its dated id (`...-20260910`). This check runs the real extract step once, with
the text model, provider slug and provider name of `.env.example`, whatever
the shell's `TEXT_MODEL` says, so a local `.env` with the dated id cannot hide
a failure. The key, URLs, timeouts and retries come from the environment.

It sends one invented caption, needs no database and costs a fraction of a
cent. The place in the caption is invented, so the extraction names an entity
and no escalation runs: exactly one text-model call. If the reply names the
dated id, the client also reads the model's public record
(`GET /api/v1/model/{id}`) once, to check its `canonical_slug`.

Evidence: one `dated_model_pin_evidence` log line, and, when
`LIVE_EVIDENCE_PATH` is set, the same JSON in that file. It holds the run's
provenance (time, checked-out commit, case, language, configured model and
pin) and, per OpenRouter answer, only routing ids and statuses: the chat
completion's `model`, `object` and routing metadata (`requested`, `strategy`,
`summary`, `attempt`, endpoints and attempts), and the model record's `id`
and `canonical_slug`. Never the reply's content, usage or generation id, and
never the key. `tests/fixtures/openrouter/dated_model/README.md` says how the
recorded fixture is derived from it.

It is skipped unless `LIVE_MODEL_TESTS=1` and `OPENROUTER_API_KEY` are set,
and always skipped when `CI` is set; the skip is decided at import, before any
client is built (`tests/live/test_dated_model_pin_live_gate.py` proves it).
The owner runs it locally, outside agent worktrees, before the push
(SAV-22, 24 Nov 2026 update). From the main checkout at the reviewed SHA:

    set -a; source .env; set +a
    LIVE_MODEL_TESTS=1 LIVE_EVIDENCE_PATH=$HOME/sav-50-live-evidence.json \
      pytest tests/live/test_dated_model_pin_live.py -v --log-cli-level=INFO
"""

import asyncio
import json
import logging
import os
import subprocess
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import httpx
import pytest

from app.config.models import ModelSettings
from app.models.base import GenerationRequest, GenerationResult, Generator
from app.models.errors import ModelError
from app.models.factory import ModelClients, build_model_clients, open_http_client
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.extract import Escalation, ExtractionResult, Extractor, PostText
from app.pipeline.steps.fetch import StoredMedia, UnavailableReason
from app.types.registry import CONTENT_TYPES

OPT_IN_VARIABLE: Final = "LIVE_MODEL_TESTS"
API_KEY_VARIABLE: Final = "OPENROUTER_API_KEY"
# Set by GitHub Actions and most CI services. Any value but these counts as CI.
CI_VARIABLE: Final = "CI"
NOT_CI_VALUES: Final = frozenset({"", "0", "false"})


def live_run_blocker(environ: Mapping[str, str]) -> str | None:
    """Return why the live check may not run in this environment, or `None` if it may."""
    if environ.get(CI_VARIABLE, "").strip().casefold() not in NOT_CI_VALUES:
        return f"the live dated model pin check never runs in CI ({CI_VARIABLE} is set)"
    if environ.get(OPT_IN_VARIABLE) != "1" or not environ.get(API_KEY_VARIABLE):
        return f"live model tests need {OPT_IN_VARIABLE}=1 and {API_KEY_VARIABLE}"
    return None


_BLOCKER = live_run_blocker(os.environ)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(_BLOCKER is not None, reason=_BLOCKER or ""),
]

logger = logging.getLogger(__name__)

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
ENV_EXAMPLE: Final = REPO_ROOT / ".env.example"
# The pin as a fresh setup configures it, and the extract step's own limits.
SETTINGS_FROM_ENV_EXAMPLE: Final = (
    "TEXT_MODEL",
    "TEXT_MODEL_PROVIDER",
    "TEXT_MODEL_PROVIDER_NAME",
    "EXTRACTION_TEMPERATURE",
    "EXTRACTION_MAX_OUTPUT_TOKENS",
)
PLACE_TYPE: Final = "place"
INVENTED_POST: Final = PostText(
    caption="Dinner at Example Noodle Bar on 5th Street: the best ramen downtown.",
    collection="Food",
    transcript=None,
)
NO_MEDIA: Final = StoredMedia.unavailable(UnavailableReason.NO_MEDIA_LINK)
METADATA_FIELD: Final = "openrouter_metadata"
KEPT_METADATA_FIELDS: Final = ("requested", "strategy", "summary", "attempt")
MODEL_RECORD_PATH_PREFIX: Final = "/api/v1/model/"
# Optional: where to write the evidence as JSON, outside any agent worktree.
EVIDENCE_PATH_VARIABLE: Final = "LIVE_EVIDENCE_PATH"
EVIDENCE_CASE: Final = "extract a place from an invented caption, no media"
EVIDENCE_LANGUAGE: Final = "en"


def env_example_values() -> dict[str, str]:
    """Return the settings of `SETTINGS_FROM_ENV_EXAMPLE` as `.env.example` writes them.

    Raises:
        KeyError: If `.env.example` lacks one of them.
    """
    values: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() in SETTINGS_FROM_ENV_EXAMPLE:
            values[name.strip()] = value.strip()
    return {name: values[name] for name in SETTINGS_FROM_ENV_EXAMPLE}


def env_example_model_settings() -> ModelSettings:
    """Return the environment's model settings with `.env.example`'s text model and pin."""
    values = env_example_values()
    return ModelSettings(
        _env_file=None,
        text_model=values["TEXT_MODEL"],
        text_model_provider=values["TEXT_MODEL_PROVIDER"],
        text_model_provider_name=values["TEXT_MODEL_PROVIDER_NAME"],
    )


def anonymized_exchange(method: str, path: str, status: int, body: object) -> dict[str, object]:
    """Keep only what a fixture needs from one OpenRouter answer, and nothing personal.

    For a chat completion: the top-level `model` and `object`, and the routing
    metadata's `requested`, `strategy`, `summary`, `attempt`, and each
    endpoint's and attempt's provider, model and selected flag or status. For
    a model record: its `id` and `canonical_slug`. Never the reply's choices,
    usage, generation id or any other field.

    Args:
        method: The request's HTTP method.
        path: The request's URL path, without query or host.
        status: The answer's HTTP status.
        body: The answer's parsed JSON, or `None`.

    Returns:
        The kept fields.
    """
    exchange: dict[str, object] = {"method": method, "path": path, "status": status}
    if not isinstance(body, dict):
        return exchange
    if path.startswith(MODEL_RECORD_PATH_PREFIX):
        record = body.get("data")
        if isinstance(record, dict):
            exchange["data"] = {key: record.get(key) for key in ("id", "canonical_slug")}
        return exchange
    exchange.update({key: body.get(key) for key in ("model", "object")})
    metadata = body.get(METADATA_FIELD)
    if isinstance(metadata, dict):
        exchange[METADATA_FIELD] = _anonymized_metadata(metadata)
    return exchange


def _anonymized_metadata(metadata: dict[str, object]) -> dict[str, object]:
    endpoints = metadata.get("endpoints")
    available = endpoints.get("available") if isinstance(endpoints, dict) else None
    attempts = metadata.get("attempts")
    kept: dict[str, object] = {key: metadata.get(key) for key in KEPT_METADATA_FIELDS}
    kept["endpoints"] = {
        "available": [
            {key: entry.get(key) for key in ("provider", "model", "selected")}
            for entry in (available if isinstance(available, list) else [])
            if isinstance(entry, dict)
        ]
    }
    if isinstance(attempts, list):
        kept["attempts"] = [
            {key: entry.get(key) for key in ("provider", "model", "status")}
            for entry in attempts
            if isinstance(entry, dict)
        ]
    return kept


@dataclass
class RoutingRecorder:
    """An HTTP response hook that keeps the anonymized fields of every OpenRouter answer."""

    exchanges: list[dict[str, object]] = field(default_factory=list)

    async def __call__(self, response: httpx.Response) -> None:
        await response.aread()
        try:
            body = response.json()
        except ValueError:
            body = None
        request = response.request
        self.exchanges.append(
            anonymized_exchange(request.method, request.url.path, response.status_code, body)
        )


def checked_out_commit() -> str | None:
    """Return the checked-out commit, for the evidence's provenance; `None` outside Git."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            check=True,
            cwd=REPO_ROOT,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def evidence_document(
    values: dict[str, str],
    exchanges: list[dict[str, object]],
    outcome: str,
    commit: str | None,
) -> dict[str, object]:
    """Return the evidence of one run: where it came from, and the kept OpenRouter fields."""
    return {
        "provenance": {
            "ticket": "SAV-50",
            "captured_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "tested_commit": commit,
            "case": EVIDENCE_CASE,
            "language": EVIDENCE_LANGUAGE,
            "configured_model": values["TEXT_MODEL"],
            "configured_provider": values["TEXT_MODEL_PROVIDER"],
            "configured_provider_name": values["TEXT_MODEL_PROVIDER_NAME"],
            "kept_fields": "routing ids and statuses only; no reply content, usage or ids",
        },
        "exchanges": exchanges,
        "outcome": outcome,
    }


def _outcome(error: BaseException | None) -> str:
    if error is None:
        return "passed"
    # Model errors never quote request or response content (app/models/errors.py),
    # and `assert_accepted` names only counts and ids.
    detail = f": {error}" if isinstance(error, ModelError | AssertionError) else ""
    return f"failed with {type(error).__name__}{detail}"


@dataclass
class CountingGenerator(Generator):
    """Passes each call to the real model and keeps its replies."""

    model: Generator
    replies: list[GenerationResult] = field(default_factory=list)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        reply = await self.model.generate(request)
        self.replies.append(reply)
        return reply


@pytest.fixture
def recorder() -> RoutingRecorder:
    return RoutingRecorder()


@pytest.fixture
async def clients(recorder: RoutingRecorder) -> AsyncIterator[ModelClients]:
    settings = env_example_model_settings()
    async with open_http_client(settings) as http_client:
        http_client.event_hooks = {"response": [recorder]}
        yield build_model_clients(settings, http_client)


async def run_live_extraction(
    clients: ModelClients,
    recorder: RoutingRecorder,
    media_directory: Path,
    evidence_path: Path | None,
) -> None:
    """Run the extraction, check every acceptance condition, then record the evidence.

    The outcome is decided only after every check, inside the same protected
    block, so the evidence never says `passed` when pytest fails. A failure is
    recorded and then raised again.

    Args:
        clients: The model clients; the text model is the one checked.
        recorder: The HTTP hook that kept the anonymized OpenRouter answers.
        media_directory: An empty folder for the extract step's media store.
        evidence_path: Where to write the evidence as JSON, if anywhere.

    Raises:
        AssertionError: If an acceptance condition does not hold.
        ModelError: If the extraction failed, for example on the provider pin.
    """
    values = env_example_values()
    text_model = CountingGenerator(clients.text_generator)
    extractor = Extractor(
        text_model,
        clients.escalation_generator,
        CONTENT_TYPES,
        PIPELINE_PROMPTS,
        LocalMediaStore(media_directory),
        temperature=float(values["EXTRACTION_TEMPERATURE"]),
        max_output_tokens=int(values["EXTRACTION_MAX_OUTPUT_TOKENS"]),
    )
    error: BaseException | None = None
    try:
        result = await extractor.extract(PLACE_TYPE, INVENTED_POST, NO_MEDIA, note_language=None)
        assert_accepted(text_model.replies, result, values["TEXT_MODEL_PROVIDER_NAME"])
    except BaseException as raised:
        error = raised
        raise
    finally:
        await record_evidence(values, recorder.exchanges, _outcome(error), evidence_path)


def assert_accepted(
    replies: list[GenerationResult], result: ExtractionResult, provider_name: str
) -> None:
    """Check the acceptance conditions, naming only counts and ids when one fails."""
    text_model_calls = len(replies)
    assert text_model_calls == 1, "expected exactly one text-model call"
    served_by = replies[0].provider
    assert served_by is not None, "the reply names no serving provider"
    assert served_by.casefold() == provider_name.casefold(), "another provider served the reply"
    escalation = result.escalation
    assert escalation in {Escalation.NOT_NEEDED, Escalation.NO_MEDIA}, "the escalation ran"


async def record_evidence(
    values: dict[str, str],
    exchanges: list[dict[str, object]],
    outcome: str,
    evidence_path: Path | None,
) -> None:
    """Log the evidence and write it to `evidence_path`, if given."""
    commit = await asyncio.to_thread(checked_out_commit)
    evidence = json.dumps(
        evidence_document(values, exchanges, outcome, commit), ensure_ascii=False, indent=2
    )
    logger.info("dated_model_pin_evidence %s", evidence)
    if evidence_path is not None:
        await asyncio.to_thread(evidence_path.write_text, evidence + "\n", encoding="utf-8")


async def test_one_extraction_on_the_undated_text_model_passes_the_provider_pin(
    clients: ModelClients, recorder: RoutingRecorder, tmp_path: Path
) -> None:
    evidence_path = os.environ.get(EVIDENCE_PATH_VARIABLE)
    await run_live_extraction(
        clients, recorder, tmp_path, Path(evidence_path) if evidence_path else None
    )
