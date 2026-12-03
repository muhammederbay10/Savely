from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_settings import DotEnvSettingsSource, EnvSettingsSource
from pydantic_settings.sources.providers import dotenv as dotenv_module

from scripts.spikes.video_models import production
from scripts.spikes.video_models.production import (
    candidate_model_settings,
    env_example_values,
    production_pipeline_settings,
)

FAKE_KEY = "sk-test-not-a-real-key"


def never_called(*arguments: object, **keywords: object) -> dict[str, object]:
    raise AssertionError("a settings source outside the committed values was read")


def test_neither_the_environment_nor_dotenv_is_ever_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(DotEnvSettingsSource, "__call__", never_called)
    monkeypatch.setattr(EnvSettingsSource, "__call__", never_called)

    settings = candidate_model_settings(FAKE_KEY, "some/candidate")
    pipeline = production_pipeline_settings()

    assert settings.escalation_model == "some/candidate"
    assert pipeline.extraction_max_output_tokens > 0


def test_conflicting_environment_values_change_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    values = env_example_values()
    monkeypatch.setenv("ESCALATION_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("TEXT_MODEL", "environment/model")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-from-the-environment")
    monkeypatch.setenv("ESCALATION_MODEL", "environment/escalation")
    monkeypatch.setenv("OPENROUTER_MAX_ATTEMPTS", "9")
    monkeypatch.setenv("EXTRACTION_TEMPERATURE", "0.9")

    settings = candidate_model_settings(FAKE_KEY, "some/candidate")
    pipeline = production_pipeline_settings()

    assert settings.escalation_timeout_seconds == float(values["escalation_timeout_seconds"])
    assert settings.text_model == values["text_model"]
    assert settings.openrouter_api_key.get_secret_value() == FAKE_KEY
    assert settings.escalation_model == "some/candidate"
    assert settings.openrouter_max_attempts == 1
    assert pipeline.extraction_temperature == float(values["extraction_temperature"])


def committed_without(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make the committed values lack one setting, as if `.env.example` had lost its line."""
    values = {key: value for key, value in env_example_values().items() if key != name}
    monkeypatch.setattr(production, "env_example_values", lambda: dict(values))


def test_a_missing_committed_model_setting_fails_even_if_the_environment_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    committed_without(monkeypatch, "escalation_timeout_seconds")
    monkeypatch.setenv("ESCALATION_TIMEOUT_SECONDS", "1")

    with pytest.raises(ValidationError, match="escalation_timeout_seconds"):
        candidate_model_settings(FAKE_KEY, "some/candidate")


def test_a_missing_committed_pipeline_setting_fails_even_if_the_environment_has_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    committed_without(monkeypatch, "extraction_temperature")
    monkeypatch.setenv("EXTRACTION_TEMPERATURE", "0")

    with pytest.raises(ValidationError, match="extraction_temperature"):
        production_pipeline_settings()


# Bytes that are not UTF-8: a `.env` with them fails to decode if it is ever read.
NOT_UTF8 = b"ESCALATION_TIMEOUT_SECONDS=\xff\xfe\xfa\n"


@pytest.fixture
def unreadable_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put a synthetic `.env` that can't be decoded where pydantic-settings looks for one."""
    dotenv = tmp_path / ".env"
    dotenv.write_bytes(NOT_UTF8)
    monkeypatch.chdir(tmp_path)
    return dotenv


@pytest.mark.usefixtures("unreadable_dotenv")
def test_an_undecodable_dotenv_in_the_working_folder_is_never_read() -> None:
    settings = candidate_model_settings(FAKE_KEY, "some/candidate")
    pipeline = production_pipeline_settings()

    values = env_example_values()
    assert settings.escalation_timeout_seconds == float(values["escalation_timeout_seconds"])
    assert pipeline.extraction_temperature == float(values["extraction_temperature"])


@pytest.mark.usefixtures("unreadable_dotenv")
def test_the_dotenv_source_is_built_without_a_file_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files_asked_for: list[object] = []
    read_env_files = DotEnvSettingsSource._read_env_files

    def recording_read_env_files(source: DotEnvSettingsSource) -> Mapping[str, str | None]:
        files_asked_for.append(source.env_file)
        return read_env_files(source)

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_files", recording_read_env_files)
    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_file", never_called)
    monkeypatch.setattr(dotenv_module, "dotenv_values", never_called)

    candidate_model_settings(FAKE_KEY, "some/candidate")
    production_pipeline_settings()

    assert files_asked_for
    assert set(files_asked_for) == {None}
