"""Where a type's escalation answer holds the named thing and the area, read from its declaration.

Never from the type's name: the named thing is the text fields of the type's
mentions that are neither a vocabulary value nor the area (a place's `name`, a
movie's `title`), and the area is the mention field an `AREA` search filter
reads (a place's `area_hint`). A post without a type, or a type without
mentions (`study`), has neither: its answer is free text only.
"""

from dataclasses import dataclass
from typing import Annotated, get_args, get_origin

from app.types.base import (
    MENTIONS_FIELD,
    EntityExtraction,
    EntityMention,
    FilterKind,
    vocabulary_fields,
)
from app.types.registry import CONTENT_TYPES


@dataclass(frozen=True)
class AnswerFields:
    """The mention fields of a type's answer that the scores read.

    Attributes:
        name_fields: The fields that hold a name or title; empty when the
            answer has no mentions.
        area_fields: The fields that hold where the thing is; empty when the
            answer says nothing about places in a field of its own.
    """

    name_fields: frozenset[str]
    area_fields: frozenset[str]


def answer_fields(type_name: str | None) -> AnswerFields:
    """Read from a type's declaration where its mentions hold names and areas.

    Args:
        type_name: A registered type, or `None` for a post without one.

    Returns:
        The fields; both empty when the answer has no mentions.

    Raises:
        UnknownContentTypeError: If the type is not registered.
    """
    if type_name is None:
        return AnswerFields(name_fields=frozenset(), area_fields=frozenset())
    content_type = CONTENT_TYPES.get(type_name)
    schema = content_type.extraction_schema
    if not issubclass(schema, EntityExtraction):
        return AnswerFields(name_fields=frozenset(), area_fields=frozenset())
    area_fields = frozenset(
        search_filter.mention_field
        for search_filter in content_type.search_filters
        if search_filter.kind is FilterKind.AREA and search_filter.mention_field is not None
    )
    name_fields = frozenset(
        name
        for mention in _mention_models(schema)
        for name, field in mention.model_fields.items()
        if name not in area_fields
        and name not in vocabulary_fields(mention)
        and _holds_text(field.annotation)
    )
    return AnswerFields(name_fields=name_fields, area_fields=area_fields)


def _mention_models(schema: type[EntityExtraction]) -> tuple[type[EntityMention], ...]:
    annotation = schema.model_fields[MENTIONS_FIELD].annotation
    return tuple(
        mention
        for mention in get_args(annotation)
        if isinstance(mention, type) and issubclass(mention, EntityMention)
    )


def _holds_text(annotation: object) -> bool:
    """Whether a field holds text: `str`, `str | None`, or either wrapped in `Annotated`."""
    if annotation is str:
        return True
    if get_origin(annotation) is Annotated:
        return _holds_text(get_args(annotation)[0])
    return any(_holds_text(argument) for argument in get_args(annotation))
