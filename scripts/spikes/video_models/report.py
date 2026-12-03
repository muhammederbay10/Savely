"""Sums up the attempts per model and writes the markdown report.

**How the rates are counted.** Every rate is over the attempts it applies to,
and an attempt that failed or gave an invalid answer counts as wrong:

- type correct: the attempt was answered and the type the candidate picked
  equals the label's, over every attempt. A right type followed by a failed or
  invalid extraction earns no credit; the picked type is still kept in
  `report.json`;
- the named thing: over cases whose label names one;
- the area: over cases whose label gives one;
- the category: over every attempt;
- hallucinated names: over answered attempts on cases labelled "none" whose
  check is settled (`INVENTED` or `CLEAN`). A failure names nothing, so it does
  not count there. A **pending** check (a free-text answer nobody has judged
  yet) is reported next to the rate as unscored, and never counts as clean.

Latency is the time of all of an attempt's calls together, over every attempt
that got a reply (answered or invalid), not over failures such as timeouts.

**Costs.** The **cost per save** is the mean charge of an attempt (both calls)
over every attempt whose every call was `MEASURED` from OpenRouter's
`usage.cost`, answered or invalid, since a rejected reply is paid for too.
Attempts with an `UNKNOWN` call (a reply without usage) or an `ESTIMATE` call
(no reply reached the spike, including non-JSON replies) are counted next to
it, and the spending ledger keeps their estimates. The spending section counts
calls of each kind and explains how to reconcile with OpenRouter's dashboard.

A case is **stable** when every run of it ended the same way, with the same type
and score. Stability needs more than one run of a case: with one run per case
(`RUNS_PER_CASE`, set for the budget) it is **not measured**, never shown as 100%.
"""

import json
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from scripts.spikes.video_models.cases import NONE_LABEL, VideoCase
from scripts.spikes.video_models.runner import Attempt, AttemptOutcome, ChargeSource
from scripts.spikes.video_models.scoring import AnswerScore, NameCheck
from scripts.spikes.video_models.settings import (
    BASELINE_MODEL_ID,
    FRAMES_PER_VIDEO,
    LATENCY_PERCENTILE,
    CandidateModel,
    MediaInput,
)

NOT_APPLICABLE = "n/a"
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class Rate:
    """A count out of the attempts it applies to.

    Attributes:
        count: How many attempts had the property.
        total: How many attempts it applies to.
    """

    count: int
    total: int

    def __str__(self) -> str:
        """Return the rate as `count/total (percent)`, or n/a when nothing applies."""
        if self.total == 0:
            return NOT_APPLICABLE
        return f"{self.count}/{self.total} ({self.count / self.total:.0%})"


@dataclass(frozen=True)
class ModelSummary:
    """One model's results over every case and run.

    Attributes:
        model_id: The candidate.
        attempts: How many attempts were made.
        type_correct: The label's type picked by an answered attempt, over every attempt.
        name_correct: An accepted name, over attempts whose label names a thing.
        hallucinated_name: A name where the label says none, over settled checks.
        pending_name_checks: Answers on "none" cases nobody has judged yet.
        category_correct: An accepted category, over every attempt.
        area_correct: An accepted area, over attempts whose label gives one.
        invalid_output: Attempts with an empty, non-JSON or schema-breaking reply,
            or a type that is not an option.
        errors: Attempts with a failed call.
        median_latency_seconds: Over attempts that got a reply; `None` if none did.
        slow_latency_seconds: The `LATENCY_PERCENTILE` latency, same base.
        mean_cost_usd: Mean charge of an attempt whose every call was measured,
            answered or invalid; `None` if there is none.
        unknown_charges: Attempts with a call whose reply had no usage.
        estimated_charges: Attempts with a call that only has its estimate.
        stable_cases: Cases whose every run ended the same way, over cases with
            more than one run; `None` when no case ran more than once, so
            consistency was not measured.
        providers: The upstream providers that served its replies, sorted.
    """

    model_id: str
    attempts: int
    type_correct: Rate
    name_correct: Rate
    hallucinated_name: Rate
    pending_name_checks: int
    category_correct: Rate
    area_correct: Rate
    invalid_output: Rate
    errors: Rate
    median_latency_seconds: float | None
    slow_latency_seconds: float | None
    mean_cost_usd: float | None
    unknown_charges: int
    estimated_charges: int
    stable_cases: Rate | None
    providers: tuple[str, ...]


@dataclass(frozen=True)
class RunInfo:
    """What the report header says about the run.

    Attributes:
        prompts_version: The production wording that was sent.
        runs_per_case: How often each case went to each model.
        spend_lines: Spending facts from the ledger, already worded.
        finished: Whether the run reached its end.
    """

    prompts_version: str
    runs_per_case: int
    spend_lines: tuple[str, ...]
    finished: bool


def summarize(
    model_id: str, cases: Sequence[VideoCase], attempts: Sequence[Attempt]
) -> ModelSummary:
    """Sum up one model's attempts.

    Args:
        model_id: The candidate.
        cases: Every case, for the labels.
        attempts: Every attempt of every model; only this model's are read.

    Returns:
        The model's summary.
    """
    labels = {case.id: case.expected for case in cases}
    mine = [attempt for attempt in attempts if attempt.model_id == model_id]
    answered = [attempt for attempt in mine if attempt.score is not None]
    replied = sorted(
        attempt.latency_seconds for attempt in mine if attempt.outcome is not AttemptOutcome.ERROR
    )
    costs = [attempt.cost_usd for attempt in mine if attempt.cost_usd is not None]
    checks = [attempt.score.hallucinated_name for attempt in answered if attempt.score]
    return ModelSummary(
        model_id=model_id,
        attempts=len(mine),
        type_correct=Rate(
            count=sum(_type_credited(attempt, labels[attempt.case_id].type) for attempt in mine),
            total=len(mine),
        ),
        name_correct=_rate(
            [attempt for attempt in mine if labels[attempt.case_id].name != NONE_LABEL],
            lambda score: score.name_correct is True,
        ),
        hallucinated_name=Rate(
            count=checks.count(NameCheck.INVENTED),
            total=checks.count(NameCheck.INVENTED) + checks.count(NameCheck.CLEAN),
        ),
        pending_name_checks=checks.count(NameCheck.PENDING),
        category_correct=_rate(mine, lambda score: score.category_correct),
        area_correct=_rate(
            [attempt for attempt in mine if labels[attempt.case_id].area != NONE_LABEL],
            lambda score: score.area_correct is True,
        ),
        invalid_output=_outcome_rate(mine, AttemptOutcome.INVALID_OUTPUT),
        errors=_outcome_rate(mine, AttemptOutcome.ERROR),
        median_latency_seconds=statistics.median(replied) if replied else None,
        slow_latency_seconds=_nearest_rank(replied, LATENCY_PERCENTILE) if replied else None,
        mean_cost_usd=statistics.fmean(costs) if costs else None,
        unknown_charges=sum(attempt.charge is ChargeSource.UNKNOWN for attempt in mine),
        estimated_charges=sum(attempt.charge is ChargeSource.ESTIMATE for attempt in mine),
        stable_cases=_stability(mine),
        providers=tuple(
            sorted(
                {
                    call.provider
                    for attempt in mine
                    for call in attempt.calls
                    if call.provider is not None
                }
            )
        ),
    )


def _type_credited(attempt: Attempt, expected_type: str) -> bool:
    """Whether an attempt earns type credit: it was answered and picked the label's type.

    A failed or invalid attempt earns none, even when its type step picked right;
    its `inferred_type` is still kept in `report.json`.
    """
    return attempt.outcome is AttemptOutcome.ANSWERED and attempt.inferred_type == expected_type


def _rate(attempts: Sequence[Attempt], holds: Callable[[AnswerScore], bool]) -> Rate:
    count = sum(attempt.score is not None and holds(attempt.score) for attempt in attempts)
    return Rate(count=count, total=len(attempts))


def _outcome_rate(attempts: Sequence[Attempt], outcome: AttemptOutcome) -> Rate:
    return Rate(count=sum(attempt.outcome is outcome for attempt in attempts), total=len(attempts))


def _stability(attempts: Sequence[Attempt]) -> Rate | None:
    by_case: dict[str, list[tuple[AttemptOutcome, str | None, AnswerScore | None]]] = {}
    for attempt in attempts:
        by_case.setdefault(attempt.case_id, []).append(
            (attempt.outcome, attempt.inferred_type, attempt.score)
        )
    repeated = [results for results in by_case.values() if len(results) > 1]
    if not repeated:
        return None
    stable = sum(len(set(results)) == 1 for results in repeated)
    return Rate(count=stable, total=len(repeated))


def _nearest_rank(sorted_values: Sequence[float], percentile: float) -> float:
    rank = max(math.ceil(percentile * len(sorted_values)), 1)
    return sorted_values[rank - 1]


def render_report(
    models: Sequence[CandidateModel],
    cases: Sequence[VideoCase],
    attempts: Sequence[Attempt],
    info: RunInfo,
) -> str:
    """Write the results as markdown, ready to paste into a ticket or a decision record.

    The per-case and failure tables name cases by their ids and quote the
    labels, so the report stays outside the repository with the cases.

    Args:
        models: The candidates, in report order.
        cases: The cases.
        attempts: Every attempt.
        info: The run's header facts.

    Returns:
        The report.
    """
    summaries = [summarize(model.model_id, cases, attempts) for model in models]
    status = "finished" if info.finished else "**stopped early; partial results**"
    sections = [
        "## Video model comparison (SAV-61)\n\n"
        f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC · {len(cases)} cases · "
        f"{_runs(info.runs_per_case)} · {len(models)} models · prompt version "
        f"`{info.prompts_version}` · {status}",
        _section("Results per model", _summary_table(summaries)),
        _section("How to read it", _reading_note(models, info.runs_per_case)),
        _section("Per case", _case_table(models, cases, attempts)),
        _section("Pending name checks", _pending_table(attempts)),
        _section("Failed requests", _failures_table(attempts)),
        _section("Spending", _spending(info, attempts)),
    ]
    return "\n\n".join(sections) + "\n"


def _runs(runs_per_case: int) -> str:
    if runs_per_case == 1:
        return "1 run per case, so consistency between runs is not measured"
    return f"{runs_per_case} runs per case"


def _reading_note(models: Sequence[CandidateModel], runs_per_case: int) -> str:
    framed = [model.model_id for model in models if model.media_input is MediaInput.FRAMES]
    frames = (
        f"{', '.join(f'`{model_id}`' for model_id in framed)} takes no video, so it gets "
        f"{FRAMES_PER_VIDEO} separate JPEG frames: the first frame at or after the middle of "
        f"each of {FRAMES_PER_VIDEO} equal stretches of the video. "
        if framed
        else ""
    )
    stability = (
        "A stable case ended the same way, with the same type, in every run. "
        if runs_per_case > 1
        else "Each case ran once, so these results show no consistency between runs: "
        "'Stable cases' reads 'not measured'. "
    )
    return (
        "Each attempt is two calls to the same model: the type step (production's type "
        "question and options, with the post's text and media) and then production's "
        "extraction request for the type it picked. The label is never sent; it is read "
        "only to score. A failed or invalid attempt counts as wrong for the type, name, "
        "category and area. Hallucinated names are answered attempts that named a thing on "
        "cases labelled 'none', over checks that are settled; 'pending' counts free-text "
        "answers nobody has judged yet (listed below), which are unscored and never count "
        "as clean. Latency is both calls together, over attempts that got a reply. Cost per "
        "save is the mean charge of an attempt whose every call OpenRouter priced, answered "
        "or invalid; 'unknown' counts attempts with a reply that carried no usage, and "
        "'estimate' attempts with a call that has only its estimate (no reply, or a reply "
        f"that was not JSON: the provider client drops its usage). {stability}{frames}"
        f"The baseline is `{BASELINE_MODEL_ID}`, the stopgap since 1 Dec 2026."
    )


def _summary_table(summaries: Sequence[ModelSummary]) -> str:
    rows = [
        "| Model | Type correct | Name correct | Hallucinated names | Category correct "
        "| Area correct | Invalid or empty | Errors | Median latency | p90 latency "
        "| Cost per save (measured) | Unknown / estimate | Stable cases | Served by |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for summary in summaries:
        label = f"`{summary.model_id}`"
        if summary.model_id == BASELINE_MODEL_ID:
            label += " (baseline)"
        rows.append(
            f"| {label} | {summary.type_correct} | {summary.name_correct} "
            f"| {_name_checks(summary)} | {summary.category_correct} | {summary.area_correct} "
            f"| {summary.invalid_output} | {summary.errors} "
            f"| {_seconds(summary.median_latency_seconds)} "
            f"| {_seconds(summary.slow_latency_seconds)} "
            f"| {_dollars(summary.mean_cost_usd)} "
            f"| {summary.unknown_charges} / {summary.estimated_charges} "
            f"| {NOT_MEASURED if summary.stable_cases is None else summary.stable_cases} "
            f"| {_cell(', '.join(summary.providers)) or NOT_APPLICABLE} |"
        )
    return "\n".join(rows)


def _case_table(
    models: Sequence[CandidateModel], cases: Sequence[VideoCase], attempts: Sequence[Attempt]
) -> str:
    header = "| Case | Type | Expected name | " + " | ".join(
        f"`{model.model_id}`" for model in models
    )
    rows = [header + " |", "|---|---|---|" + "---|" * len(models)]
    for case in cases:
        cells = [
            _case_cell(
                case,
                [
                    attempt
                    for attempt in attempts
                    if attempt.case_id == case.id and attempt.model_id == model.model_id
                ],
            )
            for model in models
        ]
        expected_name = NONE_LABEL if case.expected.name == NONE_LABEL else case.expected.name[0]
        rows.append(
            f"| {_cell(case.id)} | {case.expected.type} | {_cell(expected_name)} | "
            + " | ".join(cells)
            + " |"
        )
    legend = (
        "Each cell counts runs: T type correct, N name correct, H hallucinated name, "
        "P name check pending, C category correct, A area correct, F failed or invalid."
    )
    return "\n".join(rows) + "\n\n" + legend


def _case_cell(case: VideoCase, attempts: Sequence[Attempt]) -> str:
    if not attempts:
        return NOT_APPLICABLE
    scores = [attempt.score for attempt in attempts if attempt.score is not None]
    runs = len(attempts)
    typed = sum(_type_credited(attempt, case.expected.type) for attempt in attempts)
    parts = [f"T {typed}/{runs}"]
    if case.expected.name != NONE_LABEL:
        parts.append(f"N {sum(score.name_correct is True for score in scores)}/{runs}")
    else:
        checks = [score.hallucinated_name for score in scores]
        parts.append(f"H {checks.count(NameCheck.INVENTED)}/{runs}")
        if NameCheck.PENDING in checks:
            parts.append(f"P {checks.count(NameCheck.PENDING)}")
    parts.append(f"C {sum(score.category_correct for score in scores)}/{runs}")
    if case.expected.area != NONE_LABEL:
        parts.append(f"A {sum(score.area_correct is True for score in scores)}/{runs}")
    failed = runs - len(scores)
    if failed:
        parts.append(f"F {failed}")
    return ", ".join(parts)


def _failures_table(attempts: Sequence[Attempt]) -> str:
    failures = [attempt for attempt in attempts if attempt.outcome is not AttemptOutcome.ANSWERED]
    if not failures:
        return "None."
    rows = [
        "| Case | Model | Run | Step | Outcome | Error | Charge |",
        "|---|---|---|---|---|---|---|",
    ]
    for attempt in sorted(failures, key=lambda item: (item.model_id, item.case_id, item.run)):
        step = attempt.failed_step.value if attempt.failed_step is not None else NOT_APPLICABLE
        rows.append(
            f"| {_cell(attempt.case_id)} | `{attempt.model_id}` | {attempt.run} | {step} "
            f"| {attempt.outcome.value} | {_cell(attempt.error or '')} | {_charge(attempt)} |"
        )
    return "\n".join(rows)


def _pending_table(attempts: Sequence[Attempt]) -> str:
    pending = [
        attempt
        for attempt in attempts
        if attempt.score is not None and attempt.score.hallucinated_name is NameCheck.PENDING
    ]
    if not pending:
        return "None."
    rows = [
        "Judge each answer by hand and re-score with `--rescore` and `--judgments` "
        "(see the spike's README).",
        "",
        "| Case | Model | Run | Answer |",
        "|---|---|---|---|",
    ]
    for attempt in sorted(pending, key=lambda item: (item.case_id, item.model_id, item.run)):
        rows.append(
            f"| {_cell(attempt.case_id)} | `{attempt.model_id}` | {attempt.run} "
            f"| {_cell(json.dumps(attempt.answer, ensure_ascii=False))} |"
        )
    return "\n".join(rows)


def _spending(info: RunInfo, attempts: Sequence[Attempt]) -> str:
    calls = [call for attempt in attempts for call in attempt.calls]
    by_source = {
        source: [call for call in calls if call.charge is source] for source in ChargeSource
    }
    measured = sum(call.cost_usd or 0.0 for call in by_source[ChargeSource.MEASURED])
    lines = [
        *info.spend_lines,
        f"Calls priced by OpenRouter (measured): {len(by_source[ChargeSource.MEASURED])}, "
        f"${measured:.5f} together",
        f"Calls whose reply carried no usage (unknown): {len(by_source[ChargeSource.UNKNOWN])}",
        "Calls with only their estimate (no reply, or a reply that was not JSON): "
        f"{len(by_source[ChargeSource.ESTIMATE])}",
    ]
    reconciliation = (
        "The measured total is what OpenRouter reported on the replies. For the real total, "
        "add up this run's generations on OpenRouter's activity page (or compare the key's "
        "usage before and after the run): the difference from the measured total is what "
        "the unknown and estimate calls really cost. The ledger counts those at their "
        "estimates, which are deliberately high."
    )
    return "\n".join(f"- {line}" for line in lines) + "\n\n" + reconciliation


def _name_checks(summary: ModelSummary) -> str:
    pending = summary.pending_name_checks
    return (
        f"{summary.hallucinated_name}, {pending} pending"
        if pending
        else str(summary.hallucinated_name)
    )


def _charge(attempt: Attempt) -> str:
    cost = attempt.cost_usd
    if attempt.charge is ChargeSource.MEASURED and cost is not None:
        return f"${cost:.5f} measured"
    if attempt.charge is ChargeSource.UNKNOWN:
        return "a reply without usage; at estimate"
    return "estimate"


def _section(title: str, body: str) -> str:
    return f"### {title}\n\n{body}"


def _seconds(value: float | None) -> str:
    return NOT_APPLICABLE if value is None else f"{value:.1f} s"


def _dollars(value: float | None) -> str:
    return NOT_APPLICABLE if value is None else f"${value:.5f}"


def _cell(value: str) -> str:
    """Make a value safe inside a markdown table cell."""
    return " ".join(value.split()).replace("|", "\\|")
