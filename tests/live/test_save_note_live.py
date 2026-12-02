"""Opt-in check: on the real text model, the save note says what was saved, in the user's language.

SAV-45 replaced the "Saved as restaurant promotion" label with a note the text
model writes with the extraction ("Saved: White Pizza, a pizza place in
Maslak"), in the language the user last wrote in (decision record 0021). The
unit tests use a fake model, so they can't tell what the real one writes. This
check runs the production extract step (`PIPELINE_PROMPTS`, the configured
text model and its limits) on invented posts of every kind, in several
languages, each with a collection hint the note must not repeat.

What is checked here: a note comes back; it is one line that fits one DM; it
never repeats the collection hint; and for a user language with its own
script (Arabic, Japanese) it is written in that script. What a person checks
from the log: that each note describes the post in plain words, names only
what the post says, never adds an area the post doesn't give, has no category
label, and is in the user's language whatever the post's language.

What is real: the text model, the wording and the extraction limits, from the
same settings as production. Nothing else runs: no database, no Instagram, no
escalation (no media is passed, so every case is one text-model call).

It is skipped unless `LIVE_MODEL_TESTS=1` and `OPENROUTER_API_KEY` are set,
and always skipped when `CI` is set: the module's skip mark is decided at
import, before any fixture builds a model client
(`tests/live/test_save_note_live_gate.py` proves it). It never runs in CI or
in an agent's worktree; the owner runs it locally before a push (SAV-22,
24 Nov 2026 update). `docs/development.md` ("Live save-note check") shows how
and how to read the result. A run costs about a cent.
"""

import logging
import os
import unicodedata
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.agent.replies.messenger import MAX_TEXT_BYTES
from app.config.models import ModelSettings
from app.config.pipeline import PipelineSettings
from app.models.factory import ModelClients, build_model_clients, open_http_client
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.steps.extract import Extractor, PostText
from app.pipeline.steps.fetch import StoredMedia, UnavailableReason
from app.types.registry import CONTENT_TYPES

logger = logging.getLogger(__name__)

OPT_IN_VARIABLE = "LIVE_MODEL_TESTS"
API_KEY_VARIABLE = "OPENROUTER_API_KEY"
# Set by GitHub Actions and most CI services. Any value but these counts as CI.
CI_VARIABLE = "CI"
NOT_CI_VALUES = frozenset({"", "0", "false"})


def live_run_blocker(environ: Mapping[str, str]) -> str | None:
    """Return why the live save-note check may not run in this environment, or `None` if it may."""
    if environ.get(CI_VARIABLE, "").strip().casefold() not in NOT_CI_VALUES:
        return f"the live save-note check never runs in CI ({CI_VARIABLE} is set)"
    if environ.get(OPT_IN_VARIABLE) != "1" or not environ.get(API_KEY_VARIABLE):
        return f"live model tests need {OPT_IN_VARIABLE}=1 and {API_KEY_VARIABLE}"
    return None


_BLOCKER = live_run_blocker(os.environ)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(_BLOCKER is not None, reason=_BLOCKER or ""),
]

NO_MEDIA = StoredMedia.unavailable(UnavailableReason.NO_MEDIA_LINK)
# A name no note may repeat: Savely never knows the Instagram collection (record 0003),
# and a collection the user typed is added by the code, not by the model (record 0021).
COLLECTION_HINT = "Test collection"
# The Unicode script names whose letters a note in these languages must contain.
SCRIPT_OF_LANGUAGE = {"ar": "ARABIC", "ja": ("HIRAGANA", "KATAKANA", "CJK")}


@dataclass(frozen=True)
class NoteCase:
    """One invented post, and the user who saves it.

    Attributes:
        case_id: Names the case in the test id.
        type_name: The built-in type the decision model would pick; `None` for none.
        caption: The post's caption.
        transcript: What is said in it.
        note_language: The user's language; `None` before they wrote anything.
    """

    case_id: str
    type_name: str | None
    caption: str | None
    transcript: str | None
    note_language: str | None


# Invented posts of every kind. The users' languages differ from the posts' on purpose.
CASES = [
    NoteCase(
        "place-name-and-area-en",
        "place",
        "White Pizza in Maslak 🍕 the thinnest crust in town, go hungry",
        None,
        "en",
    ),
    NoteCase(
        "place-no-area-ar",
        "place",
        "Tried White Pizza tonight. The crust is unreal.",
        None,
        "ar",
    ),
    NoteCase(
        "movie-de",
        "movie",
        "Inception (2010) is still the best mind-bending sci-fi film. Watch it tonight.",
        None,
        "de",
    ),
    NoteCase(
        "study-tr",
        "study",
        None,
        "Here's a study tip: review your notes right before you'd forget them. "
        "That's spaced repetition, and it doubles what you remember.",
        "tr",
    ),
    NoteCase(
        "other-ja",
        None,
        "BMW M3 review: 0 to 100 in 4 seconds, but is it worth it as a daily car?",
        None,
        "ja",
    ),
    NoteCase(
        "place-list-unknown-language",
        "place",
        "5 cafés in Kadıköy you need to try: Montag, Fazıl Bey, Walter's, Kronotrop, Story",
        None,
        None,
    ),
    NoteCase(
        "place-turkish-post-es",
        "place",
        "Karaköy'de Kronotrop'ta en iyi filtre kahve ☕",
        None,
        "es",
    ),
]


@pytest.fixture
async def extractor(tmp_path: Path) -> AsyncIterator[Extractor]:
    models = ModelSettings(_env_file=None)
    pipeline = PipelineSettings(_env_file=None)
    async with open_http_client(models) as http_client:
        clients: ModelClients = build_model_clients(models, http_client)
        yield Extractor(
            clients.text_generator,
            clients.escalation_generator,
            CONTENT_TYPES,
            PIPELINE_PROMPTS,
            LocalMediaStore(tmp_path),
            temperature=pipeline.extraction_temperature,
            max_output_tokens=pipeline.extraction_max_output_tokens,
        )


def in_script(note: str, language: str) -> bool:
    scripts = SCRIPT_OF_LANGUAGE[language]
    prefixes = (scripts,) if isinstance(scripts, str) else scripts
    return any(unicodedata.name(character, "").startswith(prefixes) for character in note)


@pytest.mark.parametrize("case", CASES, ids=[case.case_id for case in CASES])
async def test_the_real_model_writes_a_short_note_about_what_was_saved(
    extractor: Extractor, case: NoteCase
) -> None:
    post = PostText(caption=case.caption, collection=COLLECTION_HINT, transcript=case.transcript)

    result = await extractor.extract(
        case.type_name, post, NO_MEDIA, note_language=case.note_language
    )

    note = result.save_note
    # The note is an invented post's, so it may be logged for the person reviewing the run.
    logger.info(
        "save_note_case case=%s language=%s note=%r category=%r cost_usd=%s prompts=%s",
        case.case_id,
        case.note_language,
        note,
        result.document.get("category"),
        result.costs.cost_usd,
        PIPELINE_PROMPTS.version,
    )
    assert note is not None and note.strip(), f"{case.case_id}: the model wrote no note"
    assert "\n" not in note.strip(), f"{case.case_id}: the note has a line break"
    assert len(note.encode()) <= MAX_TEXT_BYTES, f"{case.case_id}: the note is longer than a DM"
    assert COLLECTION_HINT.casefold() not in note.casefold(), (
        f"{case.case_id}: the note repeats the collection hint"
    )
    if case.note_language in SCRIPT_OF_LANGUAGE:
        assert in_script(note, case.note_language), (
            f"{case.case_id}: the note is not in the user's script"
        )
