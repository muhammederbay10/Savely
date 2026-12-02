"""Command line for the SAV-61 video model comparison.

Without `--live` nothing is sent and no key is needed: the cases are checked,
every video is measured (and its frames sampled if a candidate takes frames),
and the plan is logged (how many requests, and the most they could cost). With
`--live` every case goes to every candidate `RUNS_PER_CASE` times, and `report.md` and
`report.json` are written to a folder outside the repository. With
`--rescore`, a finished `report.json` is scored again with a person's name
judgments (`judgments.py`), and new reports are written; nothing is sent and
no key is needed.

Everything that can stop a live run is checked before the first request: the
amounts, the key, the plan against the cap, and that both reports can be
written. Once requests have been sent, the reports and the spending are
written even if the run breaks.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError

from app.logging_config import configure_logging
from app.models.factory import open_http_client
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from scripts.spikes.model_choices.budget import (
    InvalidAmountError,
    SpendCapExceededError,
    SpendLedger,
    is_valid_amount,
)
from scripts.spikes.video_models.cases import (
    CaseFileError,
    VideoCase,
    load_cases,
)
from scripts.spikes.video_models.judgments import (
    JudgmentError,
    apply_judgments,
    load_judgments,
)
from scripts.spikes.video_models.media import (
    FfmpegMediaReader,
    MediaPreparationError,
    MediaReader,
    PreparedMedia,
    prepare_media,
)
from scripts.spikes.video_models.production import (
    candidate_model_settings,
    production_pipeline_settings,
)
from scripts.spikes.video_models.report import RunInfo, render_report, summarize
from scripts.spikes.video_models.runner import (
    CALLS_PER_ATTEMPT,
    Attempt,
    ComparisonSetup,
    build_generators,
    estimate_call_usd,
    run_comparison,
)
from scripts.spikes.video_models.settings import (
    API_KEY_ENVIRONMENT_VARIABLE,
    CANDIDATE_MODELS,
    CI_ENVIRONMENT_VARIABLE,
    DEFAULT_FFMPEG_PATH,
    DEFAULT_FFPROBE_PATH,
    MEDIA_TOOL_STOP_TIMEOUT_SECONDS,
    MEDIA_TOOL_TIMEOUT_SECONDS,
    REPOSITORY_ROOT,
    RUNS_PER_CASE,
    CandidateModel,
)

logger = logging.getLogger(__name__)

MARKDOWN_REPORT_NAME = "report.md"
JSON_REPORT_NAME = "report.json"
RUN_STARTED_NOTE = "The run started; this file is replaced by the report when it ends.\n"
EXIT_OK = 0
EXIT_FAILED = 1


class UsageError(ValueError):
    """Raised when the command line asks for something the spike does not allow."""


class ReportNotWrittenError(RuntimeError):
    """Raised when a live run finished but a report could not be saved."""


@dataclass(frozen=True)
class Plan:
    """What a live run would send.

    Attributes:
        requests: The most calls: cases x models x runs x two steps.
        worst_case_usd: The sum of every request's estimate.
        worst_case_usd_by_model: The same sum for each model.
    """

    requests: int
    worst_case_usd: float
    worst_case_usd_by_model: dict[str, float]


@dataclass
class Measurements:
    """Results collected during a live run; partly filled if the run stops early.

    Attributes:
        attempts: Every finished request.
        stopped_at_spend_cap: The ledger refused a request mid-run.
        finished: The run reached its end; false if it broke part-way.
    """

    attempts: list[Attempt] = field(default_factory=list)
    stopped_at_spend_cap: bool = False
    finished: bool = False


@dataclass(frozen=True)
class _ReportPaths:
    markdown: Path
    json: Path


def main(
    arguments: Sequence[str],
    transport: httpx.AsyncBaseTransport | None = None,
    media_reader: MediaReader | None = None,
) -> int:
    """Run the spike.

    Args:
        arguments: Command-line arguments without the program name.
        transport: A replacement HTTP transport; tests pass a mock here.
        media_reader: A replacement for ffprobe and ffmpeg; tests pass a fake here.

    Returns:
        The process exit code: 0 on success, 1 when the run was refused or failed.
    """
    options = _parse(arguments)
    configure_logging("INFO", sys.stdout)
    try:
        _check_amounts(options)
        cases = load_cases(_outside_repository(options.cases), REPOSITORY_ROOT)
        if options.rescore is not None:
            paths = _rescore(options, cases)
            logger.info(
                "report_written", extra={"markdown": str(paths.markdown), "json": str(paths.json)}
            )
            return EXIT_OK
        if options.judgments is not None:
            raise UsageError("--judgments only applies with --rescore")
        reader = media_reader or FfmpegMediaReader(
            ffmpeg_path=options.ffmpeg,
            ffprobe_path=options.ffprobe,
            timeout_seconds=MEDIA_TOOL_TIMEOUT_SECONDS,
            stop_timeout_seconds=MEDIA_TOOL_STOP_TIMEOUT_SECONDS,
        )
        media = asyncio.run(prepare_media(cases, reader, CANDIDATE_MODELS))
        plan = build_plan(CANDIDATE_MODELS, cases, media, RUNS_PER_CASE)
        logger.info("plan", extra=asdict(plan))
        if not options.live:
            logger.info("dry_run_finished", extra={"hint": "add --live to send the requests"})
            return EXIT_OK
        paths = _run_live(options, cases, media, plan, transport)
    except (
        CaseFileError,
        JudgmentError,
        MediaPreparationError,
        UsageError,
        InvalidAmountError,
        SpendCapExceededError,
    ) as error:
        logger.error("run_refused", extra={"reason": str(error)})
        return EXIT_FAILED
    except ReportNotWrittenError as error:
        logger.error("report_not_written", extra={"reason": str(error)})
        return EXIT_FAILED
    logger.info("report_written", extra={"markdown": str(paths.markdown), "json": str(paths.json)})
    return EXIT_OK


def _parse(arguments: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.spikes.video_models",
        description="SAV-61: compare video models for the escalation through OpenRouter.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="JSON Lines file of labelled cases, outside the repository",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="new folder outside the repository for report.md and report.json (with --live)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="send real, paid requests to OpenRouter; without it nothing is sent",
    )
    parser.add_argument(
        "--spent-so-far",
        type=float,
        help="US dollars already charged for SAV-61 in earlier runs (needed with --live)",
    )
    parser.add_argument(
        "--spend-cap",
        type=float,
        help="cumulative limit in US dollars that Muhammed approved on SAV-61 (needed with --live)",
    )
    parser.add_argument(
        "--rescore",
        type=Path,
        help="a finished report.json to score again with --judgments; sends nothing",
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        help="JSON Lines file of name judgments, outside the repository (with --rescore)",
    )
    parser.add_argument("--ffmpeg", default=DEFAULT_FFMPEG_PATH, help="the ffmpeg program")
    parser.add_argument("--ffprobe", default=DEFAULT_FFPROBE_PATH, help="the ffprobe program")
    return parser.parse_args(arguments)


def _check_amounts(options: argparse.Namespace) -> None:
    """Refuse amounts that are not real dollars, before anything else happens.

    `float("nan")` and `float("inf")` parse as numbers, but a NaN makes every
    cap comparison false, so they are rejected here as well as in the ledger.
    """
    if options.spent_so_far is not None and not is_valid_amount(options.spent_so_far):
        raise UsageError("--spent-so-far must be a finite number, zero or more")
    if options.spend_cap is not None and (
        not is_valid_amount(options.spend_cap) or options.spend_cap == 0
    ):
        raise UsageError("--spend-cap must be a finite number above 0")


def build_plan(
    models: Sequence[CandidateModel],
    cases: Sequence[VideoCase],
    media: Sequence[PreparedMedia],
    runs: int,
) -> Plan:
    """Count the calls of a live run and add up their estimates.

    Args:
        models: The candidates.
        cases: The cases.
        media: Each case's prepared media, in the same order.
        runs: How often each case goes to each model.

    Returns:
        The plan.
    """
    max_output_tokens = production_pipeline_settings().extraction_max_output_tokens
    by_model = {
        model.model_id: runs
        * CALLS_PER_ATTEMPT
        * sum(
            estimate_call_usd(model, case, prepared, max_output_tokens)
            for case, prepared in zip(cases, media, strict=True)
        )
        for model in models
    }
    return Plan(
        requests=len(models) * len(cases) * runs * CALLS_PER_ATTEMPT,
        worst_case_usd=sum(by_model.values()),
        worst_case_usd_by_model=by_model,
    )


def _run_live(
    options: argparse.Namespace,
    cases: Sequence[VideoCase],
    media: Sequence[PreparedMedia],
    plan: Plan,
    transport: httpx.AsyncBaseTransport | None,
) -> _ReportPaths:
    if os.environ.get(CI_ENVIRONMENT_VARIABLE):
        raise UsageError("live runs never run in CI; run it locally with the owner's approval")
    if options.output_dir is None or options.spent_so_far is None or options.spend_cap is None:
        raise UsageError("--live needs --output-dir, --spent-so-far and --spend-cap")
    output_directory = _outside_repository(options.output_dir)
    api_key = os.environ.get(API_KEY_ENVIRONMENT_VARIABLE)
    if not api_key:
        raise UsageError(f"{API_KEY_ENVIRONMENT_VARIABLE} is not set in the environment")
    ledger = SpendLedger(cap_usd=options.spend_cap, spent_before_usd=options.spent_so_far)
    # The whole plan must fit before the first request, not only each request on its own.
    ledger.authorize(plan.worst_case_usd)
    # Last check before paid work: a run whose reports cannot be saved must not start.
    paths = _reserve_reports(output_directory)
    measurements = Measurements()
    try:
        asyncio.run(
            _measure(api_key, ledger, cases, media, transport, output_directory, measurements)
        )
    except BaseException:
        # The run broke or was cancelled after requests were sent. Keep the spending,
        # then let the original error through: a failed write must not replace it.
        try:
            _save_reports(paths, cases, plan, ledger, measurements)
        except ReportNotWrittenError as error:
            logger.error("report_not_written", extra={"reason": str(error)})
        raise
    _save_reports(paths, cases, plan, ledger, measurements)
    return paths


def _reserve_reports(output_directory: Path) -> _ReportPaths:
    """Create the output folder and claim both report files, without overwriting anything.

    Raises:
        UsageError: If the folder cannot be created or written, or a report is already there.
    """
    paths = _ReportPaths(
        markdown=output_directory / MARKDOWN_REPORT_NAME,
        json=output_directory / JSON_REPORT_NAME,
    )
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        for path in (paths.markdown, paths.json):
            with path.open("x", encoding="utf-8") as placeholder:
                placeholder.write(RUN_STARTED_NOTE)
    except FileExistsError as error:
        raise UsageError(
            "the output folder is a file, or already holds a report; use a new folder"
        ) from error
    except OSError as error:
        raise UsageError("the output folder cannot be created or written to") from error
    return paths


async def _measure(
    api_key: str,
    ledger: SpendLedger,
    cases: Sequence[VideoCase],
    media: Sequence[PreparedMedia],
    transport: httpx.AsyncBaseTransport | None,
    output_directory: Path,
    measurements: Measurements,
) -> None:
    """Run the comparison, filling `measurements` as requests finish."""
    pipeline = production_pipeline_settings()
    # Only the key of these settings is read; every candidate shares the client.
    key_settings = candidate_model_settings(api_key, CANDIDATE_MODELS[0].model_id)
    async with open_http_client(key_settings, transport) as http_client:
        setup = ComparisonSetup(
            generators=build_generators(http_client, CANDIDATE_MODELS, api_key),
            # The extract step needs a store, but the comparison never reads or writes it.
            store=LocalMediaStore(output_directory),
            temperature=pipeline.extraction_temperature,
            max_output_tokens=pipeline.extraction_max_output_tokens,
        )
        try:
            await run_comparison(
                setup,
                CANDIDATE_MODELS,
                cases,
                media,
                RUNS_PER_CASE,
                ledger,
                measurements.attempts,
            )
        except* SpendCapExceededError as group:
            measurements.stopped_at_spend_cap = True
            logger.error("stopped_at_spend_cap", extra={"reason": str(group.exceptions[0])})
    measurements.finished = True


@dataclass(frozen=True)
class SpendRecord:
    """What a live run spent, as the reports and the log keep it.

    Attributes:
        cap_usd: The cumulative limit.
        spent_before_usd: Charges of earlier runs.
        returned_this_run_usd: Charges OpenRouter reported in this run.
        unconfirmed_this_run_usd: Estimates still counted for requests without
            a reported charge.
        cumulative_usd: Everything counted, with earlier runs.
        stopped_at_spend_cap: The ledger refused a request mid-run.
        run_finished: The run reached its end.
    """

    cap_usd: float
    spent_before_usd: float
    returned_this_run_usd: float
    unconfirmed_this_run_usd: float
    cumulative_usd: float
    stopped_at_spend_cap: bool
    run_finished: bool


class _EarlierReport(BaseModel):
    """The parts of a finished `report.json` that re-scoring reads."""

    prompts_version: str
    runs_per_case: int
    spend: SpendRecord
    attempts: list[Attempt]


def _save_reports(
    paths: _ReportPaths,
    cases: Sequence[VideoCase],
    plan: Plan,
    ledger: SpendLedger,
    measurements: Measurements,
) -> None:
    """Log the spending, then write both reports over the "run started" notes.

    The spending is logged first, so it is not lost if a file cannot be written.

    Raises:
        ReportNotWrittenError: If a report cannot be written.
    """
    spend = _spend(ledger, measurements)
    logger.info("spend", extra=asdict(spend))
    _write_reports(
        paths,
        cases,
        measurements.attempts,
        PIPELINE_PROMPTS.version,
        RUNS_PER_CASE,
        spend,
        {"plan": asdict(plan)},
    )


def _rescore(options: argparse.Namespace, cases: Sequence[VideoCase]) -> _ReportPaths:
    """Apply a person's judgments to a finished report and write new reports.

    Raises:
        UsageError: If an option is missing or wrong, or the report can't be read.
        JudgmentError: If a judgment is malformed or matches no pending check.
        ReportNotWrittenError: If a new report cannot be written.
    """
    if options.live or options.judgments is None or options.output_dir is None:
        raise UsageError("--rescore needs --judgments and --output-dir, and no --live")
    earlier = _read_earlier_report(_outside_repository(options.rescore))
    judgments = load_judgments(options.judgments, REPOSITORY_ROOT)
    attempts = apply_judgments(earlier.attempts, judgments)
    paths = _reserve_reports(_outside_repository(options.output_dir))
    _write_reports(
        paths,
        cases,
        attempts,
        earlier.prompts_version,
        earlier.runs_per_case,
        earlier.spend,
        {"judgments_applied": len(judgments)},
    )
    return paths


def _read_earlier_report(path: Path) -> _EarlierReport:
    try:
        return _EarlierReport.model_validate_json(path.read_bytes())
    except OSError as error:
        raise UsageError("the report to re-score cannot be read") from error
    except ValidationError:
        raise UsageError("the file to re-score is not a report.json of this spike") from None


def _write_reports(
    paths: _ReportPaths,
    cases: Sequence[VideoCase],
    attempts: Sequence[Attempt],
    prompts_version: str,
    runs_per_case: int,
    spend: SpendRecord,
    extra: dict[str, object],
) -> None:
    info = RunInfo(
        prompts_version=prompts_version,
        runs_per_case=runs_per_case,
        spend_lines=_spend_lines(spend),
        finished=spend.run_finished,
    )
    markdown = render_report(CANDIDATE_MODELS, cases, attempts, info)
    document = {
        "generated_at": datetime.now(UTC).isoformat(),
        "prompts_version": prompts_version,
        "runs_per_case": runs_per_case,
        "consistency_measured": runs_per_case > 1,
        **extra,
        "spend": asdict(spend),
        "models": [
            asdict(summarize(model.model_id, cases, attempts)) for model in CANDIDATE_MODELS
        ],
        "attempts": [asdict(attempt) for attempt in attempts],
    }
    try:
        paths.markdown.write_text(markdown, encoding="utf-8")
        paths.json.write_text(
            json.dumps(document, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
    except OSError as error:
        raise ReportNotWrittenError(
            "a report could not be written; the spending is in the log line before this one"
        ) from error


def _spend(ledger: SpendLedger, measurements: Measurements) -> SpendRecord:
    return SpendRecord(
        cap_usd=ledger.cap_usd,
        spent_before_usd=ledger.spent_before_usd,
        returned_this_run_usd=ledger.returned_usd,
        unconfirmed_this_run_usd=ledger.unconfirmed_usd,
        cumulative_usd=ledger.cumulative_usd,
        stopped_at_spend_cap=measurements.stopped_at_spend_cap,
        run_finished=measurements.finished,
    )


def _spend_lines(spend: SpendRecord) -> tuple[str, ...]:
    return (
        f"Charged this run, as OpenRouter reported: ${spend.returned_this_run_usd:.5f}",
        "Estimates still counted for calls without a measured charge: "
        f"${spend.unconfirmed_this_run_usd:.5f}",
        f"Cumulative, with earlier runs: ${spend.cumulative_usd:.5f} "
        f"of the ${spend.cap_usd:.2f} cap",
        f"Stopped at the spending cap: {'yes' if spend.stopped_at_spend_cap else 'no'}",
    )


def _outside_repository(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPOSITORY_ROOT):
        raise UsageError("cases, media, reports and results must stay outside the repository")
    return resolved
