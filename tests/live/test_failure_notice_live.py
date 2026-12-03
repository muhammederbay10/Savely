"""Opt-in check: the real text model writes a usable failed-save notice in any language (SAV-46).

When a save fails for good, the text model writes the user a short notice in
their language: the post couldn't be saved, share it again later, and, when
the user named a collection, that the post isn't in it. The unit tests use a
fake model, so they can't tell whether the real one writes a notice that
passes the code's checks (not empty, not cut off, one DM, the collection's
name copied) or which language it writes in. This check asks the configured
text model with the production wording (`FAILURE_NOTICE_PROMPTS`) and the
configured `FAILURE_NOTICE_TIMEOUT_SECONDS` and
`FAILURE_NOTICE_MAX_OUTPUT_TOKENS`, in eight languages, with and without a
collection, and logs each notice so the owner can read it.

What is real: the text model, the wording and the two settings. Nothing else
runs: no database, no Send API. Whether the wording is right (it never says
the post was saved, it gives no reason) is for the owner to read in the log.

It is skipped unless `LIVE_MODEL_TESTS=1` and `OPENROUTER_API_KEY` are set,
and always skipped when `CI` is set: the module's skip mark is decided at
import, before any fixture builds a model client
(`tests/live/test_failure_notice_live_gate.py` proves it). It never runs in CI
or in an agent's worktree; the owner runs it locally before a push (SAV-22,
24 Nov 2026 update). `docs/development.md` ("Live failed-save notice check")
shows how. A run costs a fraction of a cent.
"""

import logging
import os
from collections.abc import AsyncIterator, Mapping

import pytest

from app.config.models import ModelSettings
from app.models.factory import ModelClients, build_model_clients, open_http_client
from app.pipeline.recovery.notice_wording import (
    FAILURE_NOTICE_PROMPTS,
    FailureNoticeWriter,
    NoticeSource,
)

logger = logging.getLogger(__name__)

OPT_IN_VARIABLE = "LIVE_MODEL_TESTS"
API_KEY_VARIABLE = "OPENROUTER_API_KEY"
TIMEOUT_VARIABLE = "FAILURE_NOTICE_TIMEOUT_SECONDS"
MAX_TOKENS_VARIABLE = "FAILURE_NOTICE_MAX_OUTPUT_TOKENS"
# Set by GitHub Actions and most CI services. Any value but these counts as CI.
CI_VARIABLE = "CI"
NOT_CI_VALUES = frozenset({"", "0", "false"})


def live_run_blocker(environ: Mapping[str, str]) -> str | None:
    """Return why the live notice check may not run in this environment, or `None` if it may."""
    if environ.get(CI_VARIABLE, "").strip().casefold() not in NOT_CI_VALUES:
        return f"the live failure notice check never runs in CI ({CI_VARIABLE} is set)"
    if environ.get(OPT_IN_VARIABLE) != "1" or not environ.get(API_KEY_VARIABLE):
        return f"live model tests need {OPT_IN_VARIABLE}=1 and {API_KEY_VARIABLE}"
    return None


_BLOCKER = live_run_blocker(os.environ)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(_BLOCKER is not None, reason=_BLOCKER or ""),
]

# (language tag, collection the user typed or None). Synthetic collection names.
CASES = [
    ("en", None),
    ("en", "Food"),
    ("tr", None),
    ("tr", "Filmler"),
    ("es", "Recetas"),
    ("de", None),
    ("ar", "مطاعم"),
    ("ja", "旅行"),
]


@pytest.fixture
async def writer() -> AsyncIterator[FailureNoticeWriter]:
    settings = ModelSettings(_env_file=None)
    async with open_http_client(settings) as http_client:
        clients: ModelClients = build_model_clients(settings, http_client)
        yield FailureNoticeWriter(
            clients.text_generator,
            FAILURE_NOTICE_PROMPTS,
            timeout_seconds=float(os.environ[TIMEOUT_VARIABLE]),
            max_output_tokens=int(os.environ[MAX_TOKENS_VARIABLE]),
        )


@pytest.mark.parametrize(("language", "collection"), CASES)
async def test_the_text_model_writes_a_notice_that_passes_the_checks(
    writer: FailureNoticeWriter, language: str, collection: str | None
) -> None:
    notice = await writer.write(language, collection)

    outcome = (
        f"language={language} collection={collection} source={notice.source} "
        f"problem={notice.problem} cost_usd={notice.cost_usd} "
        f"prompts={FAILURE_NOTICE_PROMPTS.version}"
    )
    # The owner reads the notices; they are synthetic cases, not user data.
    logger.info("failure_notice_case %s text=%r", outcome, notice.text)
    assert notice.source is NoticeSource.MODEL, f"fell back to the generic error line: {outcome}"
