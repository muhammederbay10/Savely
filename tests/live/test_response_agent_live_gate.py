"""The live response agent check never runs in CI, whatever else is set (SAV-38 review).

Offline: the live module is run in this pytest process with `pytester`, the
model clients and HTTP replaced by stubs that record any use, and the test
database pointed at a closed local port. Nothing here calls a model or any
other external service, and the key is synthetic.
"""

import dataclasses
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

import app.models.factory
from app.agent.agent import AgentAnswer
from app.agent.replies.answers import AnswerMessages
from app.models.base import GenerationRequest, Message, TokenUsage
from app.models.fakes import FakeGenerator
from tests.agent.agent_support import final_answer, partial_json_cut_off, reasoning_exhausted
from tests.live.test_response_agent_live import (
    ANY_LANGUAGE_QUESTIONS,
    DELETION_REQUESTS,
    ENV_EXAMPLE,
    QUESTIONS,
    RUNS_PER_QUESTION,
    RecordingGenerator,
    describe_run,
    effective_settings_line,
    env_example_agent_settings,
    live_run_blocker,
)

pytest_plugins = ["pytester"]

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_MODULE = REPO_ROOT / "tests" / "live" / "test_response_agent_live.py"
LIVE_MODULE_NAME = "tests.live.test_response_agent_live"
LIVE_CASES = (len(QUESTIONS) + len(ANY_LANGUAGE_QUESTIONS)) * RUNS_PER_QUESTION + len(
    DELETION_REQUESTS
)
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


@pytest.mark.parametrize("ci", ["true", "1", "TRUE", "yes"])
def test_any_ci_value_blocks_the_live_check(ci: str) -> None:
    environ = {"CI": ci, "LIVE_MODEL_TESTS": "1", "OPENROUTER_API_KEY": SYNTHETIC_KEY}

    assert live_run_blocker(environ) is not None


@pytest.mark.parametrize(
    "environ",
    [
        {"OPENROUTER_API_KEY": SYNTHETIC_KEY},
        {"LIVE_MODEL_TESTS": "0", "OPENROUTER_API_KEY": SYNTHETIC_KEY},
        {"LIVE_MODEL_TESTS": "1"},
        {"LIVE_MODEL_TESTS": "1", "OPENROUTER_API_KEY": ""},
    ],
)
def test_without_the_opt_in_and_a_key_the_live_check_is_blocked(environ: dict[str, str]) -> None:
    assert live_run_blocker(environ) is not None


@pytest.mark.parametrize("ci", [None, "", "0", "false", "False"])
def test_a_local_opt_in_with_a_key_may_run(ci: str | None) -> None:
    environ = {"LIVE_MODEL_TESTS": "1", "OPENROUTER_API_KEY": SYNTHETIC_KEY}
    if ci is not None:
        environ["CI"] = ci

    assert live_run_blocker(environ) is None


def test_the_live_check_uses_the_agent_settings_of_env_example() -> None:
    settings = env_example_agent_settings()
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()

    assert f"AGENT_MAX_STEPS={settings.agent_max_steps}" in lines
    assert f"AGENT_MAX_RESULTS_PER_ANSWER={settings.agent_max_results_per_answer}" in lines
    assert f"AGENT_MAX_OUTPUT_TOKENS={settings.agent_max_output_tokens}" in lines
    assert f"AGENT_REASONING_MAX_TOKENS={settings.agent_reasoning_max_tokens}" in lines
    assert f"DELETION_WORDING_MIN_PROBABILITY={settings.deletion_wording_min_probability}" in lines


def test_explicit_environment_values_override_env_example(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SAV-55 review: the documented no-budget comparison and provider fallback
    # set these in the environment; `.env.example` must not overwrite them.
    monkeypatch.setenv("AGENT_REASONING_MAX_TOKENS", "0")
    monkeypatch.setenv("DELETION_WORDING_MIN_PROBABILITY", "0.99")

    settings = env_example_agent_settings()

    assert settings.agent_reasoning_max_tokens == 0
    assert settings.deletion_wording_min_probability == 0.99
    # The rest still comes from `.env.example`.
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    assert f"AGENT_MAX_OUTPUT_TOKENS={settings.agent_max_output_tokens}" in lines
    line = effective_settings_line(settings)
    assert "reasoning_max_tokens=0" in line
    assert "deletion_wording_min_probability=0.99" in line


def test_the_effective_settings_line_holds_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", SYNTHETIC_KEY)

    line = effective_settings_line(env_example_agent_settings())

    assert SYNTHETIC_KEY not in line
    assert "OPENROUTER" not in line


async def test_a_cut_off_and_its_retry_count_as_two_model_calls() -> None:
    recorder = RecordingGenerator(FakeGenerator([reasoning_exhausted(), final_answer("en", "Hi")]))
    request = GenerationRequest(messages=[Message(role="user", content="hi")])

    with pytest.raises(Exception, match="output limit"):
        await recorder.generate(request)
    await recorder.generate(request)

    answer = AgentAnswer(
        language="en",
        messages=AnswerMessages(intro="Hi", results=()),
        notices=frozenset(),
        more_item_ids=(),
        availability_gaps=(),
    )
    outcome = describe_run(1, recorder, answer)
    assert "model_calls=2" in outcome
    assert "cut_offs=1" in outcome


async def test_a_partial_json_cut_off_and_its_retry_count_their_usage_once_each() -> None:
    # SAV-55 review round 2: the recorder dropped the cut-off answer's tokens and
    # charge, so `live_answer` understated what the failed call cost.
    retry = dataclasses.replace(
        final_answer("en", "Hi"),
        usage=TokenUsage(prompt_tokens=500, completion_tokens=100, reasoning_tokens=20),
        cost_usd=0.0001,
    )
    recorder = RecordingGenerator(FakeGenerator([partial_json_cut_off(), retry]))
    request = GenerationRequest(messages=[Message(role="user", content="hi")])

    with pytest.raises(Exception, match="did not return a JSON object"):
        await recorder.generate(request)
    await recorder.generate(request)

    assert len(recorder.requests) == 2
    assert recorder.cut_offs == 1
    assert (recorder.completion_tokens, recorder.reasoning_tokens) == (500, 270)
    assert recorder.cost_usd == pytest.approx(0.0004)
