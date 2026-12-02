"""Production's model and pipeline settings, as `.env.example` ships them, for each candidate.

Every candidate is called with the settings production uses by default: the
OpenRouter base URL, the escalation time limit, the extraction temperature and
output limit. They are read from the committed `.env.example` and checked by
the application's own settings classes.

**Only the committed values count.** The settings are built with subclasses
whose only source is the values passed in: pydantic-settings' environment,
`.env` and secrets-folder sources are switched off. A setting missing from
`.env.example` is therefore a validation error, never filled in from the
environment, and the environment can't change a supplied value.

pydantic-settings builds every source before `settings_customise_sources`
chooses among them, and its dotenv source reads its files while it is built.
So the subclasses also set `env_file=None`: the dotenv source is built with no
file, and no `.env` is ever opened, even one that would not decode.

Only three values differ from `.env.example`: the API key (from the
environment, live runs only), the escalation model (the candidate) and the
attempts per request (one, so every failure shows).
"""

from pathlib import Path

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from app.config.models import ModelSettings
from app.config.pipeline import PipelineSettings
from scripts.spikes.video_models.settings import MAX_ATTEMPTS, REPOSITORY_ROOT

ENV_EXAMPLE = REPOSITORY_ROOT / ".env.example"
_COMMENT = "#"
_ASSIGNMENT = "="


class _CommittedModelSettings(ModelSettings):
    """`ModelSettings` built from the values passed in, and nothing else."""

    # The parent reads `.env`; this one never opens it, not even to discard it.
    model_config = SettingsConfigDict(env_file=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Keep only the values passed in; drop the environment, `.env` and secrets."""
        return (init_settings,)


class _CommittedPipelineSettings(PipelineSettings):
    """`PipelineSettings` built from the values passed in, and nothing else."""

    # The parent reads `.env`; this one never opens it, not even to discard it.
    model_config = SettingsConfigDict(env_file=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Keep only the values passed in; drop the environment, `.env` and secrets."""
        return (init_settings,)


def env_example_values(path: Path = ENV_EXAMPLE) -> dict[str, str]:
    """Return every `NAME=value` line of `.env.example`, by the lower-case setting name.

    Args:
        path: The file to read.

    Returns:
        The values as written, without surrounding spaces.
    """
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith(_COMMENT):
            continue
        name, separator, value = line.partition(_ASSIGNMENT)
        if separator:
            values[name.strip().lower()] = value.strip()
    return values


def candidate_model_settings(api_key: str, escalation_model: str) -> ModelSettings:
    """Return production's model settings with a candidate as the escalation model.

    Args:
        api_key: The OpenRouter key.
        escalation_model: The candidate's OpenRouter id.

    Returns:
        The settings, checked by `ModelSettings`.

    Raises:
        pydantic.ValidationError: If `.env.example` lacks a model setting or has an invalid one.
    """
    values = _known_fields(env_example_values(), ModelSettings)
    return _CommittedModelSettings.model_validate(
        {
            **values,
            "openrouter_api_key": api_key,
            "escalation_model": escalation_model,
            "openrouter_max_attempts": MAX_ATTEMPTS,
        }
    )


def production_pipeline_settings() -> PipelineSettings:
    """Return production's pipeline settings, for the extraction temperature and output limit.

    Returns:
        The settings, checked by `PipelineSettings`.

    Raises:
        pydantic.ValidationError: If `.env.example` lacks a pipeline setting or has an invalid one.
    """
    return _CommittedPipelineSettings.model_validate(
        _known_fields(env_example_values(), PipelineSettings)
    )


def _known_fields(
    values: dict[str, str], settings_class: type[ModelSettings] | type[PipelineSettings]
) -> dict[str, str]:
    return {name: value for name, value in values.items() if name in settings_class.model_fields}
