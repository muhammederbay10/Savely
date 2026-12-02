import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from scripts.spikes.video_models.cases import NONE_LABEL
from scripts.spikes.video_models.cli import main
from scripts.spikes.video_models.production import (
    candidate_model_settings,
    env_example_values,
    production_pipeline_settings,
)
from scripts.spikes.video_models.runner import CALLS_PER_ATTEMPT
from scripts.spikes.video_models.settings import (
    API_KEY_ENVIRONMENT_VARIABLE,
    CANDIDATE_MODELS,
    CI_ENVIRONMENT_VARIABLE,
    REPOSITORY_ROOT,
    RUNS_PER_CASE,
)
from tests.spikes.video_support import (
    PRIVATE_CAPTION,
    FakeMediaReader,
    FakeOpenRouter,
    case_line,
    write_cases,
    write_media,
)

FAKE_KEY = "sk-test-not-a-real-key"
CASES = 2
# Muhammed's version A (2 Dec 2026): ten reels, one run, these five candidates.
VERSION_A_CASES = 10
VERSION_A_MODELS = (
    "google/gemini-3.5-flash-lite",
    "google/gemini-2.5-flash-lite",
    "meta/muse-ember",
    "qwen/qwen3.8-flash",
    "z-ai/glm-5.3-flash",
)
VERSION_A_REQUESTS = 100
ALL_ATTEMPTS = CASES * len(CANDIDATE_MODELS) * RUNS_PER_CASE
ALL_REQUESTS = ALL_ATTEMPTS * CALLS_PER_ATTEMPT


@pytest.fixture
def cases_file(tmp_path: Path) -> Path:
    lines = [
        case_line(write_media(tmp_path / "media", f"case-{index}.mp4"), case_id=f"case-{index}")
        for index in range(CASES)
    ]
    return write_cases(tmp_path, lines)


@pytest.fixture
def with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENVIRONMENT_VARIABLE, FAKE_KEY)
    monkeypatch.delenv(CI_ENVIRONMENT_VARIABLE, raising=False)


def run(
    arguments: list[str],
    fake: FakeOpenRouter,
    reader: FakeMediaReader | None = None,
) -> int:
    return main(arguments, transport=fake.transport(), media_reader=reader or FakeMediaReader())


def live_arguments(cases_file: Path, output: Path, cap: str = "5") -> list[str]:
    return [
        "--cases",
        str(cases_file),
        "--live",
        "--output-dir",
        str(output),
        "--spent-so-far",
        "0",
        "--spend-cap",
        cap,
    ]


def log_lines(capsys: pytest.CaptureFixture[str], message: str) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if f'"message": "{message}"' in line
    ]


def test_dry_run_sends_nothing_needs_no_key_and_logs_the_plan(
    cases_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    fake = FakeOpenRouter()

    assert run(["--cases", str(cases_file)], fake) == 0

    assert fake.requests == []
    (plan,) = log_lines(capsys, "plan")
    assert plan["requests"] == ALL_REQUESTS
    assert set(plan["worst_case_usd_by_model"]) == {model.model_id for model in CANDIDATE_MODELS}
    assert plan["worst_case_usd"] == pytest.approx(sum(plan["worst_case_usd_by_model"].values()))


def test_version_a_runs_each_case_once_on_the_five_candidates() -> None:
    assert RUNS_PER_CASE == 1
    assert tuple(model.model_id for model in CANDIDATE_MODELS) == VERSION_A_MODELS


@pytest.fixture
def ten_cases_file(tmp_path: Path) -> Path:
    lines = [
        case_line(write_media(tmp_path / "media", f"reel-{index}.mp4"), case_id=f"reel-{index}")
        for index in range(VERSION_A_CASES)
    ]
    return write_cases(tmp_path, lines)


def test_the_ten_case_dry_run_plans_at_most_one_hundred_requests_and_takes_no_frames(
    ten_cases_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    reader = FakeMediaReader()
    fake = FakeOpenRouter()

    assert run(["--cases", str(ten_cases_file)], fake, reader) == 0

    assert fake.requests == []
    (plan,) = log_lines(capsys, "plan")
    assert plan["requests"] == VERSION_A_REQUESTS
    assert tuple(plan["worst_case_usd_by_model"]) == VERSION_A_MODELS
    assert len(reader.probed) == VERSION_A_CASES
    assert reader.frames_at == []


@pytest.mark.usefixtures("with_key")
def test_the_cap_check_uses_the_dry_run_plan_and_a_run_stays_within_it(
    ten_cases_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(["--cases", str(ten_cases_file)], FakeOpenRouter()) == 0
    (plan,) = log_lines(capsys, "plan")
    worst_case = plan["worst_case_usd"]
    refused = FakeOpenRouter()
    output = tmp_path / "out"
    sent = FakeOpenRouter()

    below = live_arguments(ten_cases_file, tmp_path / "refused", cap=str(worst_case * 0.999))
    assert run(below, refused) == 1
    assert run(live_arguments(ten_cases_file, output, cap=str(worst_case * 1.001)), sent) == 0

    assert refused.requests == []
    assert len(sent.requests) == plan["requests"] == VERSION_A_REQUESTS
    document = json.loads((output / "report.json").read_text("utf-8"))
    assert (document["runs_per_case"], document["consistency_measured"]) == (1, False)
    assert {model["stable_cases"] for model in document["models"]} == {None}
    assert "consistency between runs is not measured" in (output / "report.md").read_text("utf-8")


def test_live_run_without_a_key_sends_nothing(
    cases_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    fake = FakeOpenRouter()

    assert run(live_arguments(cases_file, tmp_path / "out"), fake) == 1

    assert fake.requests == []
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("with_key")
def test_live_run_in_ci_sends_nothing_and_writes_no_report(
    cases_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CI_ENVIRONMENT_VARIABLE, "true")
    output = tmp_path / "out"
    output.mkdir()
    fake = FakeOpenRouter()

    assert run(live_arguments(cases_file, output), fake) == 1

    assert fake.requests == []
    assert list(output.iterdir()) == []


@pytest.mark.usefixtures("with_key")
def test_a_mixed_run_of_every_kind_of_post_reaches_every_model(tmp_path: Path) -> None:
    labels: dict[str, dict[str, Any]] = {
        "cafe": {},
        "film": {"type_name": "movie", "area": NONE_LABEL, "category": ("movie",)},
        "lesson": {"type_name": "study", "name": NONE_LABEL, "area": NONE_LABEL},
        "match": {"type_name": "none", "name": ("Galatasaray",), "category": ("football",)},
        "song": {"type_name": "none", "name": NONE_LABEL, "area": NONE_LABEL},
    }
    lines = [
        case_line(write_media(tmp_path / "media", f"{name}.mp4"), case_id=name, **label)
        for name, label in labels.items()
    ]
    output = tmp_path / "out"
    fake = FakeOpenRouter()

    assert run(live_arguments(write_cases(tmp_path, lines), output, cap="20"), fake) == 0

    document = json.loads((output / "report.json").read_text("utf-8"))
    attempted = {(item["case_id"], item["model_id"]) for item in document["attempts"]}
    assert attempted == {
        (line["id"], model.model_id) for line in lines for model in CANDIDATE_MODELS
    }
    assert len(fake.requests) == len(lines) * len(CANDIDATE_MODELS) * RUNS_PER_CASE * 2


@pytest.mark.usefixtures("with_key")
@pytest.mark.parametrize("missing", ["--output-dir", "--spent-so-far", "--spend-cap"])
def test_live_run_needs_an_output_folder_the_earlier_spend_and_a_cap(
    cases_file: Path, tmp_path: Path, missing: str
) -> None:
    arguments = live_arguments(cases_file, tmp_path / "out")
    position = arguments.index(missing)
    del arguments[position : position + 2]
    fake = FakeOpenRouter()

    assert run(arguments, fake) == 1

    assert fake.requests == []


@pytest.mark.usefixtures("with_key")
@pytest.mark.parametrize(("option", "value"), [("--spend-cap", "nan"), ("--spent-so-far", "-1")])
def test_amounts_that_are_not_real_dollars_are_refused(
    cases_file: Path, tmp_path: Path, option: str, value: str
) -> None:
    arguments = live_arguments(cases_file, tmp_path / "out")
    arguments[arguments.index(option) + 1] = value
    fake = FakeOpenRouter()

    assert run(arguments, fake) == 1

    assert fake.requests == []


@pytest.mark.usefixtures("with_key")
def test_a_plan_that_does_not_fit_under_the_cap_sends_nothing(
    cases_file: Path, tmp_path: Path
) -> None:
    fake = FakeOpenRouter()

    assert run(live_arguments(cases_file, tmp_path / "out", cap="0.0001"), fake) == 1

    assert fake.requests == []
    assert not (tmp_path / "out").exists()


@pytest.mark.usefixtures("with_key")
def test_cases_and_results_inside_the_repository_are_refused(
    cases_file: Path, tmp_path: Path
) -> None:
    fake = FakeOpenRouter()

    inside_output = live_arguments(cases_file, REPOSITORY_ROOT / "sav61-results")
    assert run(inside_output, fake) == 1
    assert run(["--cases", str(REPOSITORY_ROOT / "cases.jsonl")], fake) == 1

    assert fake.requests == []
    assert not (REPOSITORY_ROOT / "sav61-results").exists()


def test_media_that_cannot_be_prepared_stops_the_run_before_any_request(
    cases_file: Path,
) -> None:
    fake = FakeOpenRouter()

    assert run(["--cases", str(cases_file)], fake, FakeMediaReader(duration_seconds=None)) == 1


@pytest.mark.usefixtures("with_key")
def test_live_run_writes_both_reports_without_the_key_or_private_captions(
    cases_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "out"
    fake = FakeOpenRouter()

    assert run(live_arguments(cases_file, output), fake) == 0

    assert len(fake.requests) == ALL_REQUESTS
    markdown = (output / "report.md").read_text("utf-8")
    document = json.loads((output / "report.json").read_text("utf-8"))
    assert len(document["attempts"]) == ALL_ATTEMPTS
    assert [model["model_id"] for model in document["models"]] == [
        model.model_id for model in CANDIDATE_MODELS
    ]
    assert document["spend"]["run_finished"] is True
    for model in CANDIDATE_MODELS:
        assert f"`{model.model_id}`" in markdown
    written = markdown + json.dumps(document) + capsys.readouterr().out
    assert FAKE_KEY not in written
    assert PRIVATE_CAPTION not in written


@pytest.mark.usefixtures("with_key")
def test_an_earlier_report_is_never_overwritten(cases_file: Path, tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    (output / "report.md").write_text("earlier results", encoding="utf-8")
    fake = FakeOpenRouter()

    assert run(live_arguments(cases_file, output), fake) == 1

    assert fake.requests == []
    assert (output / "report.md").read_text("utf-8") == "earlier results"


@pytest.mark.usefixtures("with_key")
def test_a_run_that_breaks_midway_still_writes_what_it_spent(
    cases_file: Path, tmp_path: Path
) -> None:
    output = tmp_path / "out"
    sent: list[int] = []

    def break_on_the_fifth(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        sent.append(1)
        if len(sent) >= 5:
            raise RuntimeError("the run broke")
        return FakeOpenRouter()(request)

    with pytest.raises(ExceptionGroup):
        run(live_arguments(cases_file, output), FakeOpenRouter(break_on_the_fifth))

    document = json.loads((output / "report.json").read_text("utf-8"))
    assert document["spend"]["run_finished"] is False
    assert document["spend"]["unconfirmed_this_run_usd"] > 0
    assert len(document["attempts"]) < ALL_ATTEMPTS
    assert "stopped early" in (output / "report.md").read_text("utf-8")


def test_candidates_get_productions_settings_except_the_key_model_and_retries() -> None:
    values = env_example_values()

    settings = candidate_model_settings(FAKE_KEY, "some/candidate")
    pipeline = production_pipeline_settings()

    assert settings.openrouter_api_key.get_secret_value() == FAKE_KEY
    assert settings.escalation_model == "some/candidate"
    assert settings.openrouter_max_attempts == 1
    assert str(settings.openrouter_base_url).rstrip("/") == values["openrouter_base_url"]
    assert settings.escalation_timeout_seconds == float(values["escalation_timeout_seconds"])
    assert pipeline.extraction_temperature == float(values["extraction_temperature"])
    assert pipeline.extraction_max_output_tokens == int(values["extraction_max_output_tokens"])


def test_the_environment_never_changes_a_candidates_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ESCALATION_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("EXTRACTION_TEMPERATURE", "0.9")

    assert candidate_model_settings(FAKE_KEY, "a/b").escalation_timeout_seconds == float(
        env_example_values()["escalation_timeout_seconds"]
    )
    assert production_pipeline_settings().extraction_temperature == float(
        env_example_values()["extraction_temperature"]
    )


def generic_report(tmp_path: Path) -> tuple[Path, Path]:
    """Write a generic case and a finished report whose one answer awaits a name check."""
    line = case_line(
        write_media(tmp_path / "media"),
        case_id="match",
        type_name="none",
        name=NONE_LABEL,
        area=NONE_LABEL,
        category=("football",),
    )
    cases = write_cases(tmp_path, [line])
    answer = {"summary": "Galatasaray beat Fenerbahçe.", "category": "football", "tags": []}
    attempt = {
        "case_id": "match",
        "model_id": CANDIDATE_MODELS[0].model_id,
        "run": 1,
        "outcome": "answered",
        "failed_step": None,
        "inferred_type": "none",
        "calls": [
            {
                "step": step,
                "latency_seconds": 1.25,
                "cost_usd": 0.0005,
                "charge": "measured",
                "served_model": CANDIDATE_MODELS[0].model_id,
                "provider": "Google AI Studio",
            }
            for step in ("type", "extraction")
        ],
        "error": None,
        "answer": answer,
        "score": {
            "name_correct": None,
            "hallucinated_name": "pending",
            "category_correct": True,
            "area_correct": None,
        },
    }
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    report = earlier / "report.json"
    spend = {
        "cap_usd": 5.0,
        "spent_before_usd": 0.0,
        "returned_this_run_usd": 0.001,
        "unconfirmed_this_run_usd": 0.0,
        "cumulative_usd": 0.001,
        "stopped_at_spend_cap": False,
        "run_finished": True,
    }
    report.write_text(
        json.dumps(
            {"prompts_version": "v", "runs_per_case": 1, "spend": spend, "attempts": [attempt]}
        ),
        encoding="utf-8",
    )
    return cases, report


def rescore_arguments(cases: Path, report: Path, judgments: Path, output: Path) -> list[str]:
    return [
        "--cases",
        str(cases),
        "--rescore",
        str(report),
        "--judgments",
        str(judgments),
        "--output-dir",
        str(output),
    ]


def test_rescoring_applies_judgments_offline_and_writes_new_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    cases, report = generic_report(tmp_path)
    judgments = tmp_path / "judgments.jsonl"
    judgments.write_text(
        json.dumps(
            {
                "case_id": "match",
                "model_id": CANDIDATE_MODELS[0].model_id,
                "run": 1,
                "invented_name": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "rescored"
    fake = FakeOpenRouter()

    assert run(rescore_arguments(cases, report, judgments, output), fake) == 0

    assert fake.requests == []
    markdown = (output / "report.md").read_text("utf-8")
    document = json.loads((output / "report.json").read_text("utf-8"))
    assert "| 1/1 (100%) |" in markdown
    assert "pending" not in markdown.split("### How to read it")[0]
    assert document["attempts"][0]["score"]["hallucinated_name"] == "invented"
    assert document["models"][0]["hallucinated_name"] == {"count": 1, "total": 1}


def test_rescoring_without_judgments_keeps_the_check_visible_as_pending(
    tmp_path: Path,
) -> None:
    cases, report = generic_report(tmp_path)
    judgments = tmp_path / "judgments.jsonl"
    judgments.write_text("", encoding="utf-8")
    output = tmp_path / "rescored"

    assert run(rescore_arguments(cases, report, judgments, output), FakeOpenRouter()) == 0

    markdown = (output / "report.md").read_text("utf-8")
    assert "| 0/0 → n/a, 1 pending |" not in markdown
    assert "n/a, 1 pending" in markdown
    assert "| match | `google/gemini-3.5-flash-lite` | 1 |" in markdown
