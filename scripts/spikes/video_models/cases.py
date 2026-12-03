"""The labelled cases: one saved post per line of a JSON Lines file kept outside the repository.

The videos are real saves, so neither they nor their labels are committed. The
repository has the line format (`cases.schema.json`, checked against
`VideoCase` by a test) and one invented example (`cases.example.jsonl`).

A line looks like this (on one line in the file):

    {"id": "cafe-sign-only", "media_path": "/outside/the/repo/media/cafe.mp4",
     "caption": "best coffee", "transcript": null, "collection": "Food",
     "expected": {"type": "place", "category": ["cafe", "coffee shop"],
                  "name": ["Example Roasters"], "area": ["Kadıköy", "Kadikoy"],
                  "notes": "the name is only on the cup sleeve"}}

`category`, `name` and `area` list every wording that counts as right. `name`
and `area` are "none" instead when the post shows no such thing. `type` is the
built-in type a correct answer picks, or "none" for a post without one (sport,
music, scenery that isn't a venue, ...). Media is what the fetch step stores:
an MP4 video or a JPEG image.

**The label is never shown to a model.** Every case runs, whatever its type.
The candidate works out the type itself; the label is read only afterwards,
to score its answers.
"""

import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from app.types.registry import CONTENT_TYPES, UnknownContentTypeError

# What a label says when the post shows no such thing.
NONE_LABEL: Final = "none"

_VIDEO_SUFFIXES: Final = frozenset({".mp4"})
_IMAGE_SUFFIXES: Final = frozenset({".jpg", ".jpeg"})

Wording = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
AcceptedWordings = Annotated[tuple[Wording, ...], Field(min_length=1)]
WordingsOrNone = Literal["none"] | AcceptedWordings


class CaseFileError(ValueError):
    """The cases file cannot be used: it is missing, malformed, or a case is wrong."""


class MediaKind(StrEnum):
    """Whether a case's media is a video or a single image."""

    VIDEO = "video"
    IMAGE = "image"


class ExpectedAnswer(BaseModel):
    """What a correct answer says about a post.

    Attributes:
        type: The built-in type a correct answer picks, or "none" for a post
            without one.
        category: Accepted wordings of the open category, e.g. "restaurant".
        name: Accepted wordings of the named thing (venue, title, team,
            player), or "none" when the post shows none.
        area: Accepted wordings of where it is, or "none".
        notes: Free text for the person reading the report.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Wording
    category: AcceptedWordings
    name: WordingsOrNone
    area: WordingsOrNone
    notes: str = ""

    @field_validator("type")
    @classmethod
    def _type_is_registered(cls, value: str) -> str:
        if value == NONE_LABEL:
            return value
        try:
            CONTENT_TYPES.get(value)
        except UnknownContentTypeError as error:
            raise ValueError(f"type must be '{NONE_LABEL}' or a built-in type") from error
        return value

    @property
    def type_name(self) -> str | None:
        """Return the registry's type name, or `None` for a post without a type."""
        return None if self.type == NONE_LABEL else self.type


class VideoCase(BaseModel):
    """One labelled save: its media, the text production reads, and the expected answer.

    Attributes:
        id: A short label of your choice, shown in the report. Not a real post id.
        media_path: Absolute path of the stored MP4 or JPEG, outside the repository.
        caption: The post's caption, if any.
        transcript: What speech-to-text heard, if anything.
        collection: The collection hint, if any.
        expected: What a correct answer says.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Wording
    media_path: Path
    caption: str | None
    transcript: str | None
    collection: str | None = None
    expected: ExpectedAnswer

    @property
    def media_kind(self) -> MediaKind:
        """Return whether the media is a video or an image, from its file suffix."""
        if self.media_path.suffix.casefold() in _VIDEO_SUFFIXES:
            return MediaKind.VIDEO
        return MediaKind.IMAGE


def load_cases(path: Path, repository_root: Path) -> tuple[VideoCase, ...]:
    """Read and check every case of a cases file.

    Args:
        path: The JSON Lines file. Blank lines are skipped.
        repository_root: The repository; media inside it is refused.

    Returns:
        The cases, in file order.

    Raises:
        CaseFileError: If the file cannot be read, a line is not a valid case,
            two cases share an id, or a media file is missing, inside the
            repository or not an MP4 or JPEG. The message names the line, never
            its content.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CaseFileError("the cases file cannot be read") from error
    cases = [
        _parse_line(line, number, repository_root)
        for number, line in enumerate(lines, start=1)
        if line.strip()
    ]
    if not cases:
        raise CaseFileError("the cases file has no cases")
    _require_unique_ids(cases)
    return tuple(cases)


def _parse_line(line: str, number: int, repository_root: Path) -> VideoCase:
    try:
        case = VideoCase.model_validate(json.loads(line))
    except (json.JSONDecodeError, ValidationError) as error:
        raise CaseFileError(f"line {number} is not a valid case: {_problem(error)}") from None
    _check_media(case, number, repository_root)
    return case


def _problem(error: json.JSONDecodeError | ValidationError) -> str:
    # Field locations and messages only: never the input, which holds private captions.
    if isinstance(error, json.JSONDecodeError):
        return "not JSON"
    return "; ".join(
        f"{'.'.join(map(str, issue['loc'])) or 'line'}: {issue['msg']}"
        for issue in error.errors(include_input=False, include_url=False)
    )


def _check_media(case: VideoCase, number: int, repository_root: Path) -> None:
    media_path = case.media_path
    if not media_path.is_absolute():
        raise CaseFileError(f"line {number}: media_path must be an absolute path")
    if media_path.resolve().is_relative_to(repository_root):
        raise CaseFileError(f"line {number}: the media must stay outside the repository")
    if media_path.suffix.casefold() not in _VIDEO_SUFFIXES | _IMAGE_SUFFIXES:
        known = ", ".join(sorted(_VIDEO_SUFFIXES | _IMAGE_SUFFIXES))
        raise CaseFileError(
            f"line {number}: the media must be what the fetch step stores: one of {known}"
        )
    if not media_path.is_file():
        raise CaseFileError(f"line {number}: the media file does not exist")


def _require_unique_ids(cases: Sequence[VideoCase]) -> None:
    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise CaseFileError(f"case ids must be unique; repeated: {', '.join(duplicates)}")
