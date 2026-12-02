"""The live area answer check never runs in CI or without the opt-in and a key (SAV-42).

Offline: the live module is run in this pytest process with `pytester`, the
model clients and HTTP replaced by stubs that record any use, and the test
database pointed at a closed local port. Nothing here calls a model or any
other external service, and the key is synthetic.
"""

import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

import app.models.factory
from tests.live.test_area_answers_live import CASES, RUNS_PER_QUESTION

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_MODULE = REPO_ROOT / "tests" / "live" / "test_area_answers_live.py"
LIVE_MODULE_NAME = "tests.live.test_area_answers_live"
LIVE_CASES = len(CASES) * RUNS_PER_QUESTION
MIN_LANGUAGES = 3
SYNTHETIC_KEY = "synthetic-openrouter-key-0000"
# Port 9 (discard) is closed locally: a fixture that reached the database would fail fast.
UNREACHABLE_DATABASE = "postgresql+asyncpg://synthetic:synthetic@127.0.0.1:9/postgres"


class LiveClientUsedError(AssertionError):
    """A live model client or an HTTP request was used while the gate should hold."""


@pytest.fixture
def live_use(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Make building model clients and sending HTTP record the attempt and fail."""
    used: list[str] = []

    def refuse(name: str) -> object:
        def refused(*_args: object, **_kwargs: object) -> object:
            used.append(name)
            raise LiveClientUsedError(f"{name} was called")

        return refused

    monkeypatch.setattr(app.models.factory, "build_model_clients", refuse("build_model_clients"))
    monkeypatch.setattr(app.models.factory, "open_http_client", refuse("open_http_client"))
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse("httpx.AsyncClient.send"))
    # Import the live module afresh, so its gate reads this test's environment.
    monkeypatch.delitem(sys.modules, LIVE_MODULE_NAME, raising=False)
    yield used


def run_live_module(pytester: pytest.Pytester) -> pytest.RunResult:
    return pytester.runpytest_inprocess(
        str(LIVE_MODULE),
        "-c",
        str(REPO_ROOT / "pyproject.toml"),
        "--rootdir",
        str(REPO_ROOT),
        "-p",
        "no:cacheprovider",
    )


def opt_in_with_synthetic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVE_MODEL_TESTS", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", SYNTHETIC_KEY)
    monkeypatch.setenv("TEST_DATABASE_ADMIN_URL", UNREACHABLE_DATABASE)


def test_ci_skips_every_case_before_any_client_or_request(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, live_use: list[str]
) -> None:
    opt_in_with_synthetic_key(monkeypatch)
    monkeypatch.setenv("CI", "true")

    result = run_live_module(pytester)

    result.assert_outcomes(skipped=LIVE_CASES)
    result.stdout.fnmatch_lines(["*never runs in CI*"])
    assert live_use == []


def test_without_the_key_every_case_is_skipped(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, live_use: list[str]
) -> None:
    opt_in_with_synthetic_key(monkeypatch)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY")

    result = run_live_module(pytester)

    result.assert_outcomes(skipped=LIVE_CASES)
    assert live_use == []


def test_without_ci_the_same_settings_pass_the_gate(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, live_use: list[str]
) -> None:
    """The control: only `CI` differs, and no case is skipped; the closed database stops them."""
    opt_in_with_synthetic_key(monkeypatch)
    monkeypatch.delenv("CI", raising=False)

    result = run_live_module(pytester)

    assert result.parseoutcomes().get("skipped", 0) == 0
    assert result.ret != pytest.ExitCode.OK
    assert live_use == []


def test_the_cases_cover_a_match_a_zero_match_and_several_languages() -> None:
    assert any(case.saved_in_area for case in CASES)
    assert any(not case.saved_in_area for case in CASES)
    assert len({case.language for case in CASES}) >= MIN_LANGUAGES
    assert any(case.language != "en" for case in CASES)


def test_a_passing_case_shows_its_intro_grouping_and_rejections_with_the_documented_options(
    pytester: pytest.Pytester,
) -> None:
    """What a person reads must be in the emitted line, not only in logging `extra` fields."""
    emitting_test = pytester.makepyfile(
        test_emitted_area_case="""
        from tests.live.test_area_answers_live import AreaCaseResult, logger

        def test_emit():
            result = AreaCaseResult(
                case="en-places in Kadıköy",
                run=1,
                asked_area="Kadıköy",
                answered_in="en",
                intro="Synthetic intro: 1 in Kadıköy, 1 with no area saved.",
                shown_areas=("Kadıköy", None),
                outside_area_rejections=1,
                model_calls=4,
            )
            logger.info("%s", result.line())
        """
    )

    result = pytester.runpytest_inprocess(
        str(emitting_test),
        "-c",
        str(REPO_ROOT / "pyproject.toml"),
        "--rootdir",
        str(REPO_ROOT),
        "-p",
        "no:cacheprovider",
        "--log-cli-level=INFO",
    )

    result.assert_outcomes(passed=1)
    output = result.stdout.str()
    assert "area_case" in output
    assert '"intro": "Synthetic intro: 1 in Kadıköy, 1 with no area saved."' in output
    assert '"asked_area": "Kadıköy"' in output
    assert '"shown_areas": ["Kadıköy", null]' in output
    assert '"outside_area_rejections": 1' in output
