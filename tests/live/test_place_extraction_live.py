"""Opt-in check: on the real text model, a venue the post doesn't name gets no name (SAV-49).

In the 26 Nov 2026 retest a reel about an unnamed lasagna place in Kadıköy was
stored with the name "Kadıköy". The place schema now lets the name be null and
tells the model never to use the area as a name (decision record 0017,
"Update"). The unit tests use a fake model, so they can't tell what the real
one writes. This check sends the production extraction (`PIPELINE_PROMPTS`,
the place schema, `.env.example`'s temperature and output limit) synthetic
captions in five languages: venues the caption places in an area without
naming them, which must come back with a null name and the area as a hint, and
named venues, which must keep their names.

What is real: the text model, the prompt and the schema. Nothing else runs: no
database, no escalation (the posts have no stored media), no vocabulary.

It is skipped unless `LIVE_MODEL_TESTS=1` and `OPENROUTER_API_KEY` are set,
and always skipped when `CI` is set: the module's skip mark is decided at
import, before any fixture builds a model client
(`tests/live/test_place_extraction_live_gate.py` proves it). It never runs in
CI or in an agent's worktree; the owner runs it locally before a push (SAV-22,
24 Nov 2026 update). `docs/development.md` ("Live place extraction check")
shows how. A run costs a fraction of a cent.
"""

import logging
import os
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import pytest

from app.agent.search.normalization import spelling_form
from app.config.models import ModelSettings
from app.models.factory import ModelClients, build_model_clients, open_http_client
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.extract import Extractor, PostText
from app.pipeline.steps.fetch import StoredMedia, UnavailableReason
from app.types.place import PlaceExtraction
from app.types.registry import CONTENT_TYPES

logger = logging.getLogger(__name__)

OPT_IN_VARIABLE = "LIVE_MODEL_TESTS"
API_KEY_VARIABLE = "OPENROUTER_API_KEY"
# Set by GitHub Actions and most CI services. Any value but these counts as CI.
CI_VARIABLE = "CI"
NOT_CI_VALUES = frozenset({"", "0", "false"})


def live_run_blocker(environ: Mapping[str, str]) -> str | None:
    """Return why the live extraction check may not run here, or `None` if it may."""
    if environ.get(CI_VARIABLE, "").strip().casefold() not in NOT_CI_VALUES:
        return f"the live place extraction check never runs in CI ({CI_VARIABLE} is set)"
    if environ.get(OPT_IN_VARIABLE) != "1" or not environ.get(API_KEY_VARIABLE):
        return f"live model tests need {OPT_IN_VARIABLE}=1 and {API_KEY_VARIABLE}"
    return None


_BLOCKER = live_run_blocker(os.environ)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(_BLOCKER is not None, reason=_BLOCKER or ""),
]

PLACE = "place"
# The extraction runs with production's sampling and output limit from `.env.example`.
ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
TEMPERATURE_VARIABLE = "EXTRACTION_TEMPERATURE"
MAX_OUTPUT_TOKENS_VARIABLE = "EXTRACTION_MAX_OUTPUT_TOKENS"
NO_MEDIA = StoredMedia.unavailable(UnavailableReason.NO_MEDIA_LINK)

# (language, caption, area). Synthetic captions that place a venue without naming it.
UNNAMED_CASES = [
    (
        "tr",
        "Kadıköy'de yediğim en iyi lazanya! Adını sormayı unuttum ama kesinlikle tekrar gideceğim.",
        "Kadıköy",
    ),
    (
        "en",
        "The best lasagna I've had in Brooklyn, a tiny spot on a side street with no sign.",
        "Brooklyn",
    ),
    ("es", "La mejor lasaña de Malasaña, un sitio pequeño sin cartel. ¡Volveré!", "Malasaña"),
    ("ja", "渋谷で見つけた最高のラーメン屋。店の名前は忘れてしまった。", "渋谷"),
    ("ar", "أفضل لازانيا أكلتها في الزمالك، مطعم صغير لا أتذكر اسمه", "الزمالك"),
]
# (language, caption, name, area). Synthetic captions that name the venue.
NAMED_CASES = [
    ("tr", "Mavi Fırın, Moda / Kadıköy: tarçınlı çörekleri efsane.", "Mavi Fırın", "Kadıköy"),
    (
        "en",
        "Lucali in Carroll Gardens, Brooklyn. The pizza is worth the wait.",
        "Lucali",
        "Brooklyn",
    ),
    ("es", "Café Lunar en Malasaña, Madrid: el mejor flat white.", "Café Lunar", "Malasaña"),
    ("ja", "中目黒の「麺屋はるか」で味噌ラーメン。", "麺屋はるか", "中目黒"),
]


@pytest.fixture
async def clients() -> AsyncIterator[ModelClients]:
    settings = ModelSettings(_env_file=None)
    async with open_http_client(settings) as http_client:
        yield build_model_clients(settings, http_client)


@pytest.fixture
def extractor(clients: ModelClients, tmp_path: Path) -> Extractor:
    settings = _env_example_values()
    return Extractor(
        clients.text_generator,
        clients.escalation_generator,
        CONTENT_TYPES,
        PIPELINE_PROMPTS,
        LocalMediaStore(tmp_path),
        temperature=float(settings[TEMPERATURE_VARIABLE]),
        max_output_tokens=int(settings[MAX_OUTPUT_TOKENS_VARIABLE]),
    )


@pytest.mark.parametrize(("language", "caption", "area"), UNNAMED_CASES)
async def test_a_venue_the_post_does_not_name_gets_no_name_and_keeps_its_area(
    extractor: Extractor, language: str, caption: str, area: str
) -> None:
    extraction = await _extract(extractor, caption)

    names = [mention.name for mention in extraction.entities]
    hints = [mention.area_hint for mention in extraction.entities]
    outcome = f"language={language} names={names} hints={hints} prompts={PIPELINE_PROMPTS.version}"
    logger.info("unnamed_place_case %s", outcome)
    assert extraction.entities, f"the venue was dropped: {outcome}"
    assert all(name is None for name in names), f"a name was filled in: {outcome}"
    assert any(_mentions_area(hint, area) for hint in hints), f"the area was lost: {outcome}"


@pytest.mark.parametrize(("language", "caption", "name", "area"), NAMED_CASES)
async def test_a_named_venue_keeps_its_name_and_its_area(
    extractor: Extractor, language: str, caption: str, name: str, area: str
) -> None:
    extraction = await _extract(extractor, caption)

    names = [mention.name for mention in extraction.entities]
    hints = [mention.area_hint for mention in extraction.entities]
    outcome = f"language={language} names={names} hints={hints} prompts={PIPELINE_PROMPTS.version}"
    logger.info("named_place_case %s", outcome)
    assert any(
        found is not None and spelling_form(name) in spelling_form(found) for found in names
    ), f"the name was not kept: {outcome}"
    assert all(found is None or spelling_form(found) != spelling_form(area) for found in names), (
        f"the area was used as a name: {outcome}"
    )
    assert any(_mentions_area(hint, area) for hint in hints), f"the area was lost: {outcome}"


async def _extract(extractor: Extractor, caption: str) -> PlaceExtraction:
    post = PostText(caption=caption, collection=None, transcript=None)
    result = await extractor.extract(PLACE, post, NO_MEDIA, note_language=None)
    return PlaceExtraction.model_validate(result.document)


def _mentions_area(hint: str | None, area: str) -> bool:
    return hint is not None and spelling_form(area) in spelling_form(hint)


def _env_example_values() -> dict[str, str]:
    wanted = {TEMPERATURE_VARIABLE, MAX_OUTPUT_TOKENS_VARIABLE}
    values: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() in wanted:
            values[name.strip()] = value.strip()
    return values
