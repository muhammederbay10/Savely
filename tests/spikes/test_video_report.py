from pathlib import Path

import pytest

from scripts.spikes.video_models.cases import NONE_LABEL, VideoCase
from scripts.spikes.video_models.report import Rate, RunInfo, render_report, summarize
from scripts.spikes.video_models.runner import (
    Attempt,
    AttemptOutcome,
    CallRecord,
    ChargeSource,
    Step,
)
from scripts.spikes.video_models.scoring import AnswerScore, NameCheck
from scripts.spikes.video_models.settings import BASELINE_MODEL_ID, CANDIDATE_MODELS
from tests.spikes.video_support import case_line

MODEL = BASELINE_MODEL_ID
NAMED = VideoCase.model_validate(case_line(Path("/m/named.mp4"), case_id="named"))
UNNAMED = VideoCase.model_validate(
    case_line(Path("/m/unnamed.mp4"), case_id="unnamed", name=NONE_LABEL, area=NONE_LABEL)
)
GENERIC = VideoCase.model_validate(
    case_line(
        Path("/m/match.mp4"),
        case_id="match",
        type_name="none",
        name=NONE_LABEL,
        area=NONE_LABEL,
        category=("football",),
    )
)
RIGHT = AnswerScore(
    name_correct=True,
    hallucinated_name=NameCheck.NOT_APPLICABLE,
    category_correct=True,
    area_correct=True,
)
INVENTED = AnswerScore(
    name_correct=None,
    hallucinated_name=NameCheck.INVENTED,
    category_correct=False,
    area_correct=None,
)
PENDING = AnswerScore(
    name_correct=None,
    hallucinated_name=NameCheck.PENDING,
    category_correct=True,
    area_correct=None,
)


def attempt(
    case_id: str,
    run: int,
    outcome: AttemptOutcome,
    score: AnswerScore | None = None,
    *,
    latency: float = 1.0,
    cost: float | None = None,
    charge: ChargeSource | None = None,
    inferred_type: str | None = "place",
) -> Attempt:
    """One attempt whose type step cost nothing and whose extraction step is as given."""
    if charge is None:
        charge = ChargeSource.MEASURED if cost is not None else ChargeSource.UNKNOWN
    answered = outcome is AttemptOutcome.ANSWERED
    calls = (
        CallRecord(Step.TYPE, 0.0, 0.0, ChargeSource.MEASURED, MODEL, "Google AI Studio"),
        CallRecord(
            Step.EXTRACTION,
            latency,
            cost,
            charge,
            MODEL if answered else None,
            "Google AI Studio" if answered else None,
        ),
    )
    return Attempt(
        case_id=case_id,
        model_id=MODEL,
        run=run,
        outcome=outcome,
        failed_step=None if answered else Step.EXTRACTION,
        inferred_type=inferred_type,
        calls=calls,
        error="ModelUnavailableError: HTTP 503" if outcome is AttemptOutcome.ERROR else None,
        answer=None,
        score=score,
    )


ATTEMPTS = [
    attempt("named", 1, AttemptOutcome.ANSWERED, RIGHT, latency=2.0, cost=0.002),
    attempt("named", 2, AttemptOutcome.ANSWERED, RIGHT, latency=4.0, cost=0.004),
    attempt("named", 3, AttemptOutcome.ERROR, latency=60.0, charge=ChargeSource.ESTIMATE),
    attempt("unnamed", 1, AttemptOutcome.ANSWERED, INVENTED, latency=3.0, inferred_type="movie"),
    attempt("unnamed", 2, AttemptOutcome.INVALID_OUTPUT, latency=5.0),
    attempt("unnamed", 3, AttemptOutcome.ANSWERED, INVENTED, latency=1.0, cost=0.003),
]


def test_failures_count_as_wrong_and_each_rate_has_its_own_base() -> None:
    summary = summarize(MODEL, [NAMED, UNNAMED], ATTEMPTS)

    assert summary.attempts == 6
    # Only answered attempts earn type credit: run 3 of 'named' failed, run 2 of 'unnamed'
    # was invalid, and run 1 of 'unnamed' picked another type.
    assert summary.type_correct == Rate(3, 6)
    assert summary.name_correct == Rate(2, 3)
    assert summary.area_correct == Rate(2, 3)
    assert summary.category_correct == Rate(2, 6)
    assert summary.hallucinated_name == Rate(2, 2)
    assert summary.invalid_output == Rate(1, 6)
    assert summary.errors == Rate(1, 6)


def test_latency_leaves_out_failed_calls_and_cost_is_per_measured_save() -> None:
    summary = summarize(MODEL, [NAMED, UNNAMED], ATTEMPTS)

    assert summary.median_latency_seconds == 3.0
    assert summary.slow_latency_seconds == 5.0
    assert summary.mean_cost_usd == pytest.approx(0.003)
    assert (summary.unknown_charges, summary.estimated_charges) == (2, 1)
    assert summary.providers == ("Google AI Studio",)


def test_a_case_is_stable_only_when_every_run_ended_the_same_way() -> None:
    stable = [attempt("named", run, AttemptOutcome.ANSWERED, RIGHT) for run in (1, 2, 3)]

    assert summarize(MODEL, [NAMED, UNNAMED], ATTEMPTS).stable_cases == Rate(0, 2)
    assert summarize(MODEL, [NAMED], stable).stable_cases == Rate(1, 1)


def test_one_run_per_case_reports_consistency_as_not_measured_never_as_stable() -> None:
    attempts = [attempt("named", 1, AttemptOutcome.ANSWERED, RIGHT, cost=0.002)]
    info = RunInfo(prompts_version="v", runs_per_case=1, spend_lines=(), finished=True)

    summary = summarize(MODEL, [NAMED], attempts)
    report = render_report(CANDIDATE_MODELS, [NAMED], attempts, info)

    assert summary.stable_cases is None
    assert "1 run per case, so consistency between runs is not measured" in report
    assert "| 0 / 0 | not measured | Google AI Studio |" in report
    assert "Each case ran once" in report.split("### How to read it")[1]
    assert "A stable case ended the same way" not in report


def test_a_model_without_attempts_reads_as_not_applicable() -> None:
    summary = summarize("other/model", [NAMED], ATTEMPTS)

    assert str(summary.name_correct) == "n/a"
    assert summary.median_latency_seconds is None


def test_the_report_has_a_row_per_model_the_cases_and_the_failures() -> None:
    info = RunInfo(
        prompts_version="2026-11-18.1",
        runs_per_case=3,
        spend_lines=("Charged this run: $0.00900",),
        finished=False,
    )

    report = render_report(CANDIDATE_MODELS, [NAMED, UNNAMED], ATTEMPTS, info)

    assert f"| `{MODEL}` (baseline) | 3/6 (50%) | 2/3 (67%) | 2/2 (100%) |" in report
    assert "| $0.00300 | 2 / 1 | 0/2 (0%) | Google AI Studio |" in report
    for model in CANDIDATE_MODELS[1:]:
        assert f"| `{model.model_id}` | n/a |" in report
    assert "| named | place | Example Roasters | T 2/3, N 2/3, C 2/3, A 2/3, F 1 |" in report
    assert "| unnamed | place | none | T 1/3, H 2/3, C 0/3, F 1 |" in report
    assert "| named | `google/gemini-3.5-flash-lite` | 3 | extraction | error |" in report
    assert "ModelUnavailableError: HTTP 503" in report
    assert "stopped early" in report
    assert "- Charged this run: $0.00900" in report


def test_a_charged_invalid_reply_counts_in_the_cost_per_save() -> None:
    attempts = [
        attempt("named", 1, AttemptOutcome.ANSWERED, RIGHT, cost=0.002),
        attempt("named", 2, AttemptOutcome.INVALID_OUTPUT, cost=0.04),
        attempt("named", 3, AttemptOutcome.INVALID_OUTPUT, charge=ChargeSource.ESTIMATE),
    ]

    summary = summarize(MODEL, [NAMED], attempts)

    assert summary.mean_cost_usd == pytest.approx(0.021)
    assert summary.estimated_charges == 1


def test_a_pending_name_check_is_shown_as_unscored_and_never_as_clean() -> None:
    attempts = [
        attempt("match", 1, AttemptOutcome.ANSWERED, PENDING, inferred_type="none"),
        attempt("match", 2, AttemptOutcome.ANSWERED, INVENTED, inferred_type="none"),
    ]
    info = RunInfo(prompts_version="v", runs_per_case=2, spend_lines=(), finished=True)

    summary = summarize(MODEL, [GENERIC], attempts)
    report = render_report(CANDIDATE_MODELS, [GENERIC], attempts, info)

    assert summary.hallucinated_name == Rate(1, 1)
    assert summary.pending_name_checks == 1
    assert "| 1/1 (100%), 1 pending |" in report
    assert "| match | `google/gemini-3.5-flash-lite` | 1 |" in report


def test_the_spending_section_counts_each_kind_of_charge_and_explains_reconciling() -> None:
    attempts = [
        attempt("named", 1, AttemptOutcome.ANSWERED, RIGHT, cost=0.002),
        attempt("named", 2, AttemptOutcome.INVALID_OUTPUT, charge=ChargeSource.ESTIMATE),
        attempt("named", 3, AttemptOutcome.ANSWERED, RIGHT),
    ]
    info = RunInfo(prompts_version="v", runs_per_case=3, spend_lines=(), finished=True)

    report = render_report(CANDIDATE_MODELS, [NAMED], attempts, info)

    spending = report.split("### Spending")[1]
    assert "- Calls priced by OpenRouter (measured): 4, $0.00200 together" in spending
    assert "- Calls whose reply carried no usage (unknown): 1" in spending
    assert "not JSON): 1" in spending
    assert "activity page" in spending


@pytest.mark.parametrize("outcome", [AttemptOutcome.INVALID_OUTPUT, AttemptOutcome.ERROR])
def test_a_right_type_before_a_failed_extraction_earns_no_type_credit(
    outcome: AttemptOutcome,
) -> None:
    attempts = [attempt("named", run, outcome) for run in (1, 2, 3)]
    info = RunInfo(prompts_version="v", runs_per_case=3, spend_lines=(), finished=True)

    summary = summarize(MODEL, [NAMED], attempts)
    report = render_report(CANDIDATE_MODELS, [NAMED], attempts, info)

    assert {item.inferred_type for item in attempts} == {"place"}
    assert summary.type_correct == Rate(0, 3)
    assert "| named | place | Example Roasters | T 0/3, N 0/3, C 0/3, A 0/3, F 3 |" in report
