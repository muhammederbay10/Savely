"""Scores one escalation answer against a case's label.

**Matching.** A wording counts as given when it appears in the answer as whole
words, after both are normalized the same way: Unicode NFKC, case folding,
accents and other combining marks removed, and everything that is not a letter
or digit turned into a space. So "Karakoy" matches "Karaköy", and "restaurant"
matches "seafood restaurant". Letters that are not an accented form of another
letter are kept: the dotless ı stays, so a label that accepts "Kadikoy" for
"Kadıköy" lists both. A label lists every wording it accepts.

**Where each part is looked for** depends on the answer's own schema, the one
of the type the candidate picked, never the label's (`answers.py`). The named
thing is in the name fields of the answer's mentions (a place's `name`, a
movie's `title`) and the area in their area field (a place's `area_hint`), as
search reads them; a name or area only in the summary does not count there.
An answer without mentions (no type, or `study`), or a part its schema has no
field for (a movie's area), is looked for anywhere in the answer's text. The
category is the answer's `category`. Whether the picked type is right is
scored on its own, next to these.

**A hallucinated name** is a name given when the label says the post shows
none. With mentions, it is checked automatically: a mention with a name is
`INVENTED`, none is `CLEAN`. A free-text answer can name a team or a player in
any sentence, and telling a name from other words needs a person, so its check
is `PENDING` until a judgment is applied (`judgments.py`). A pending check is
reported as unscored and never counts as clean.
"""

import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from app.types.base import MENTIONS_FIELD
from scripts.spikes.video_models.answers import answer_fields
from scripts.spikes.video_models.cases import NONE_LABEL, ExpectedAnswer

_CATEGORY_FIELD: Final = "category"
_WORD_SEPARATOR: Final = " "


class NameCheck(StrEnum):
    """Whether an answer gave a name the label says the post doesn't show.

    Attributes:
        NOT_APPLICABLE: The label names a thing, so there is nothing to invent.
        INVENTED: A name was given.
        CLEAN: No name was given.
        PENDING: A free-text answer that a person has not judged yet. Unscored.
    """

    NOT_APPLICABLE = "not_applicable"
    INVENTED = "invented"
    CLEAN = "clean"
    PENDING = "pending"


@dataclass(frozen=True)
class AnswerScore:
    """How one answer compares with its label.

    Attributes:
        name_correct: An accepted name was given; `None` when the label says none.
        hallucinated_name: Whether a name was given though the label says none.
        category_correct: The category holds an accepted wording.
        area_correct: An accepted area was given; `None` when the label says none.
    """

    name_correct: bool | None
    hallucinated_name: NameCheck
    category_correct: bool
    area_correct: bool | None


def normalize(text: str) -> str:
    """Fold a text for matching: case, accents and punctuation removed, spaces collapsed.

    Args:
        text: Any text.

    Returns:
        Lower-case letters and digits, separated by single spaces.
    """
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).casefold())
    letters = "".join(
        character if character.isalnum() else _WORD_SEPARATOR
        for character in folded
        if not unicodedata.combining(character)
    )
    return _WORD_SEPARATOR.join(letters.split())


def contains_wording(text: str, wording: str) -> bool:
    """Return whether a wording appears in a text as whole words, both normalized.

    Args:
        text: Where to look.
        wording: What to look for.

    Returns:
        Whether it is there. An empty wording never is.
    """
    target = normalize(wording)
    if not target:
        return False
    return f" {target} " in f" {normalize(text)} "


def score_answer(
    expected: ExpectedAnswer, answer_type: str | None, document: Mapping[str, object]
) -> AnswerScore:
    """Compare a schema-valid answer with the case's label.

    Args:
        expected: The label.
        answer_type: The type the candidate picked, whose schema the answer
            follows; `None` for none.
        document: The video model's answer, already checked against that schema.

    Returns:
        The score.
    """
    fields = answer_fields(answer_type)
    has_mentions = bool(fields.name_fields)
    names = _values(document, fields.name_fields)
    category = document.get(_CATEGORY_FIELD)
    return AnswerScore(
        name_correct=_found(expected.name, names),
        hallucinated_name=_name_check(expected, names, has_mentions=has_mentions),
        category_correct=isinstance(category, str)
        and any(contains_wording(category, wording) for wording in expected.category),
        area_correct=_found(expected.area, _values(document, fields.area_fields)),
    )


def _name_check(expected: ExpectedAnswer, names: list[str], *, has_mentions: bool) -> NameCheck:
    if expected.name != NONE_LABEL:
        return NameCheck.NOT_APPLICABLE
    if not has_mentions:
        return NameCheck.PENDING
    return NameCheck.INVENTED if any(name.strip() for name in names) else NameCheck.CLEAN


def _found(accepted: str | tuple[str, ...], texts: list[str]) -> bool | None:
    if accepted == NONE_LABEL:
        return None
    return any(contains_wording(text, wording) for text in texts for wording in accepted)


def _values(document: Mapping[str, object], field_names: frozenset[str]) -> list[str]:
    """The mention fields' values, or every text of the answer when there are no such fields."""
    if field_names:
        return _mention_values(document, field_names)
    return list(_all_texts(document))


def _mention_values(document: Mapping[str, object], field_names: frozenset[str]) -> list[str]:
    mentions = document.get(MENTIONS_FIELD)
    if not isinstance(mentions, list):
        return []
    return [
        value
        for mention in mentions
        if isinstance(mention, dict)
        for name in sorted(field_names)
        if isinstance(value := mention.get(name), str)
    ]


def _all_texts(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _all_texts(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _all_texts(item)
