import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config.agent import AgentSettings

ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
AGENT_ENVIRONMENT = {
    "AGENT_MAX_STEPS": "6",
    "AGENT_MAX_RESULTS_PER_ANSWER": "5",
    "AGENT_MAX_OUTPUT_TOKENS": "600",
    "AGENT_REASONING_MAX_TOKENS": "300",
    "VOCAB_ALIAS_REVIEW_MIN_USERS": "3",
    "DATA_DELETION_CONFIRM_SECONDS": "600",
    "DELETION_WORDING_MIN_PROBABILITY": "0.8",
}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name, value in AGENT_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def load_from_environment_only() -> AgentSettings:
    return AgentSettings(_env_file=None)


def test_agent_settings_are_read_from_environment_variables(
    environment: pytest.MonkeyPatch,
) -> None:
    settings = load_from_environment_only()

    assert settings.agent_max_steps == 6
    assert settings.agent_max_results_per_answer == 5
    assert settings.agent_max_output_tokens == 600
    assert settings.agent_reasoning_max_tokens == 300
    assert settings.vocab_alias_review_min_users == 3
    assert settings.data_deletion_confirm_seconds == 600
    assert settings.deletion_wording_min_probability == 0.8


@pytest.mark.parametrize("missing_variable", sorted(AGENT_ENVIRONMENT))
def test_missing_agent_variable_fails_at_load(
    environment: pytest.MonkeyPatch, missing_variable: str
) -> None:
    environment.delenv(missing_variable)

    with pytest.raises(ValidationError, match=missing_variable.lower()):
        load_from_environment_only()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        # One step could never run a tool and then answer.
        ("AGENT_MAX_STEPS", "1"),
        ("AGENT_MAX_RESULTS_PER_ANSWER", "0"),
        ("AGENT_MAX_OUTPUT_TOKENS", "0"),
        # One user is never "several users".
        ("VOCAB_ALIAS_REVIEW_MIN_USERS", "1"),
        ("DATA_DELETION_CONFIRM_SECONDS", "0"),
        ("AGENT_REASONING_MAX_TOKENS", "-1"),
        ("DELETION_WORDING_MIN_PROBABILITY", "1.5"),
        # Zero would accept a question the decision model never judged (SAV-55 review).
        ("DELETION_WORDING_MIN_PROBABILITY", "0"),
        ("DELETION_WORDING_MIN_PROBABILITY", "-0.1"),
    ],
)
def test_unusable_agent_setting_is_rejected(
    environment: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    environment.setenv(variable, value)

    with pytest.raises(ValidationError, match=variable.lower()):
        load_from_environment_only()


@pytest.mark.parametrize("reasoning_tokens", ["600", "700"])
def test_a_reasoning_budget_that_leaves_no_room_for_the_reply_is_rejected(
    environment: pytest.MonkeyPatch, reasoning_tokens: str
) -> None:
    environment.setenv("AGENT_REASONING_MAX_TOKENS", reasoning_tokens)

    with pytest.raises(ValidationError, match="AGENT_REASONING_MAX_TOKENS must be below"):
        load_from_environment_only()


def test_a_reasoning_budget_of_zero_is_off(environment: pytest.MonkeyPatch) -> None:
    environment.setenv("AGENT_REASONING_MAX_TOKENS", "0")

    assert load_from_environment_only().agent_reasoning_max_tokens == 0


def test_env_example_lists_every_agent_variable_with_a_loadable_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assignments = re.findall(r"^([A-Z_]+)=(.*)$", ENV_EXAMPLE_PATH.read_text(), flags=re.MULTILINE)
    example = dict(assignments)
    assert set(AGENT_ENVIRONMENT) <= set(example)
    for name in AGENT_ENVIRONMENT:
        monkeypatch.setenv(name, example[name])

    load_from_environment_only()
