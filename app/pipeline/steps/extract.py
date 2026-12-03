"""Step 4, extract: the text model fills in the type's schema, with a rare video escalation.

The text model reads the collection hint, caption and transcript and fills in
the schema the registry gives for the item's type, or the shared schema
(summary, category, tags) for an item with no built-in type. A list post gets
several entities.

**Escalation** (`docs/ARCHITECTURE.md` §3.3): when the type has a resolver,
so it needs an entity, and the text named none, the escalation model watches
the stored video or image itself (for example a silent reel whose only
information is a text overlay) and fills in the same schema. A mention without
a name, such as a venue the post only places in an area, does not count as
named, so it escalates too.

The video model reads the caption and transcript as well as the media, so its
answer replaces the text model's whenever it is usable: when it names an entity
(`FOUND`), and also when it names none but lists a mention that says something,
such as an unnamed venue with its area or cuisine (`NOT_FOUND`, answer kept).
Only an empty answer, with no mention or only mentions whose every field is
null, keeps the text model's answer (`NOT_FOUND`). A reply that breaks the
schema fails the step, as the text model's does. A reel shared by DM has no
stored media, so it can't be escalated; its unnamed mentions are kept.

**The save note** (decision record 0021). The same call also writes the line
the user gets after the save ("Saved: White Pizza, a pizza place in Maslak"),
in the user's language, from the facts it extracted: one extra field next to
the type's schema, so no other model call is made. The note is kept apart from
the extraction, so it never becomes one of the item's searchable values. When
the escalation's answer is kept, its note is used. A note the model left out
is `None`; the confirm step then sends a short English note and says why.

A reply that doesn't follow the schema is an error, and the job is tried again.
Its content is never quoted in the error.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from typing import Final, Self

from pydantic import Field, ValidationError, create_model

from app.agent.replies.templates import FALLBACK_LANGUAGE
from app.models.base import (
    ContentPart,
    GenerationRequest,
    Generator,
    Image,
    Message,
    OutputSchema,
    Video,
)
from app.models.errors import ModelResponseError
from app.pipeline.costs import CallCosts
from app.pipeline.media.storage import MediaStore
from app.pipeline.prompts import PipelinePrompts
from app.pipeline.steps.fetch import MediaKind, StoredMedia
from app.types.base import EntityExtraction, Extraction
from app.types.registry import ContentTypeRegistry

logger = logging.getLogger(__name__)

_SCHEMA_NAME: Final = "saved_post_extraction"
# The field the text model writes the save note in, next to the type's schema
# (`_with_save_note` declares it by this name).
SAVE_NOTE_FIELD: Final = "save_note"
_SECTION_BREAK: Final = "\n\n"


class Escalation(StrEnum):
    """Whether the escalation model was needed, and what it found."""

    NOT_NEEDED = "not_needed"
    NO_MEDIA = "no_media"
    FOUND = "found"
    NOT_FOUND = "not_found"

    @property
    def was_called(self) -> bool:
        """Return whether the escalation model was asked."""
        return self in {Escalation.FOUND, Escalation.NOT_FOUND}


class ExtractionOutputError(ModelResponseError):
    """The model's reply was not an object that follows the extraction schema."""


@dataclass(frozen=True)
class ExtractionResult:
    """What the extract step produced.

    Attributes:
        document: The extraction, checked against the schema, as JSON.
        escalation: Whether the escalation ran and what it found.
        text_model: The text model that answered.
        escalation_model: The escalation model that answered, if it was asked.
        costs: The charges of the text and escalation calls.
        save_note: The line for the user saying what was saved, from the reply
            whose document is kept; `None` when the model wrote none, or the
            step finished before save notes existed.
        note_language: The user's language the note was asked in; `None` when
            it was unknown and the note was asked in `FALLBACK_LANGUAGE`.
    """

    document: dict[str, object]
    escalation: Escalation
    text_model: str
    escalation_model: str | None
    costs: CallCosts
    save_note: str | None
    note_language: str | None

    def to_output(self, prompts_version: str) -> dict[str, object]:
        """Return the step's output for `enrichment_run.output`.

        Args:
            prompts_version: The version of the wording that was used.

        Returns:
            A JSON object. It holds the post's extracted content; it belongs
            to the item and is deleted with it.
        """
        return {
            "document": self.document,
            "escalation": self.escalation,
            "text_model": self.text_model,
            "escalation_model": self.escalation_model,
            "costs": self.costs.to_output(),
            "prompts_version": prompts_version,
            SAVE_NOTE_FIELD: self.save_note,
            "note_language": self.note_language,
        }

    @classmethod
    def from_output(cls, output: dict[str, object]) -> Self:
        """Read the step's output back, when a job continues after a retry.

        Args:
            output: What `to_output` returned.

        Returns:
            The extraction result.

        Raises:
            ValueError: If the output is not one `to_output` wrote.
        """
        document = output.get("document")
        if not isinstance(document, dict):
            raise ValueError("the extract step's output has no document")
        return cls(
            document=document,
            escalation=Escalation(str(output.get("escalation"))),
            text_model=_optional_text(output.get("text_model")) or "",
            escalation_model=_optional_text(output.get("escalation_model")),
            costs=CallCosts.from_output(output.get("costs")),
            save_note=_optional_text(output.get(SAVE_NOTE_FIELD)),
            note_language=_optional_text(output.get("note_language")),
        )


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class PostText:
    """The text the extraction reads.

    Attributes:
        caption: The post's caption, if any.
        collection: The user's collection hint, in their own words, if any.
        transcript: What was said, when the item has speech.
    """

    caption: str | None
    collection: str | None
    transcript: str | None


class Extractor:
    """Runs the text model with the type's schema, and the escalation when needed."""

    def __init__(
        self,
        text_generator: Generator,
        escalation_generator: Generator,
        registry: ContentTypeRegistry,
        prompts: PipelinePrompts,
        store: MediaStore,
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> None:
        """Create the step.

        Args:
            text_generator: The text model.
            escalation_generator: The video model for escalations.
            registry: The built-in types and their schemas.
            prompts: The wording.
            store: Where the media is kept, for the escalation.
            temperature: Sampling temperature of both models.
            max_output_tokens: Upper limit on the length of their replies.
        """
        self._text_generator = text_generator
        self._escalation_generator = escalation_generator
        self._registry = registry
        self._prompts = prompts
        self._store = store
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    async def extract(
        self,
        type_name: str | None,
        post: PostText,
        media: StoredMedia,
        *,
        note_language: str | None,
    ) -> ExtractionResult:
        """Extract an item's open category, tags, summary and type fields, and its save note.

        Args:
            type_name: The built-in type, or `None` for an item without one.
            post: The text to read.
            media: What the fetch step kept, for the escalation.
            note_language: The user's language from their profile, which the
                save note is written in; `None` while unknown, and then the
                note is asked in `FALLBACK_LANGUAGE`.

        Returns:
            The checked extraction, its save note, and whether the escalation ran.

        Raises:
            ModelError: If a model call failed, or its reply didn't follow the schema.
            MediaNotFoundError: If the stored media for an escalation is gone.
        """
        schema = self._schema(type_name)
        input_text = self._input_text(post, note_language or FALLBACK_LANGUAGE)
        extraction, model, costs = await self._ask(
            self._text_generator, self._prompts.extraction_system, [input_text], schema
        )
        if not _needs_escalation(self._registry, type_name, extraction):
            return _result(extraction, Escalation.NOT_NEEDED, model, None, costs, note_language)
        if media.kind is None or media.media_key is None:
            logger.info("extraction_escalation_without_media", extra={"type": type_name})
            return _result(extraction, Escalation.NO_MEDIA, model, None, costs, note_language)
        escalated, escalation_model, escalation_costs = await self._ask(
            self._escalation_generator,
            self._prompts.extraction_system + _SECTION_BREAK + self._prompts.escalation_system,
            [input_text, await self._media_part(media)],
            schema,
        )
        found = not _needs_escalation(self._registry, type_name, escalated)
        kept = found or _has_informative_mention(escalated)
        logger.info(
            "extraction_escalated",
            extra={"type": type_name, "found_entity": found, "kept_escalation": kept},
        )
        return _result(
            escalated if kept else extraction,
            Escalation.FOUND if found else Escalation.NOT_FOUND,
            model,
            escalation_model,
            costs + escalation_costs,
            note_language,
        )

    def _schema(self, type_name: str | None) -> type[Extraction]:
        return _with_save_note(
            self._registry.extraction_schema(type_name), self._prompts.save_note_description
        )

    def _input_text(self, post: PostText, note_language: str) -> str:
        missing = self._prompts.missing_value
        return self._prompts.extraction_input.format(
            note_language=note_language,
            collection=post.collection or missing,
            caption=post.caption or missing,
            transcript=post.transcript or missing,
        )

    async def _media_part(self, media: StoredMedia) -> Video | Image:
        if media.media_key is None or media.mime_type is None:
            raise ValueError("the escalation needs stored media")
        data = await self._store.get(media.media_key)
        if media.kind is MediaKind.VIDEO:
            return Video(data=data, mime_type=media.mime_type)
        return Image(data=data, mime_type=media.mime_type)

    async def _ask(
        self,
        generator: Generator,
        system: str,
        content: list[ContentPart],
        schema: type[Extraction],
    ) -> tuple[Extraction, str, CallCosts]:
        result = await generator.generate(
            GenerationRequest(
                messages=[
                    Message(role="system", content=system),
                    Message(role="user", content=content),
                ],
                output_schema=OutputSchema(name=_SCHEMA_NAME, schema=schema.model_json_schema()),
                temperature=self._temperature,
                max_output_tokens=self._max_output_tokens,
            )
        )
        if result.structured is None:
            raise ExtractionOutputError(
                f"generate with {result.model} returned no JSON object "
                f"(finish reason {result.finish_reason})",
                operation="generate",
                model=result.model,
            )
        try:
            extraction = schema.model_validate(_with_absent_note_as_null(result.structured))
        except ValidationError as error:
            locations = ", ".join(".".join(map(str, issue["loc"])) for issue in error.errors())
            raise ExtractionOutputError(
                f"generate with {result.model} returned JSON that breaks the schema at: "
                f"{locations or 'the top level'}",
                operation="generate",
                model=result.model,
            ) from None
        return extraction, result.model, CallCosts().add(result.cost_usd)

    async def ask_escalation_model(
        self,
        type_name: str | None,
        post: PostText,
        media: list[Video | Image],
        *,
        note_language: str | None,
    ) -> tuple[Extraction, str, CallCosts]:
        """Send only the escalation request, for any type, with the media given.

        This is the request `extract` sends to the video model, word for word:
        the same wording, the type's schema with the save note and the same
        settings. Unlike `extract`, it runs for every type, also one without a
        resolver or none, and takes the media directly, so the video-model
        comparison (`scripts/spikes/video_models`, SAV-61) can send any post. The live
        pipeline doesn't call it; a test keeps its request equal to `extract`'s.

        Args:
            type_name: The built-in type, or `None` for a post without one.
            post: The text the model reads next to the media.
            media: What the model looks at, in order: the video or the image,
                or frames of a video for a model that takes no video.
            note_language: The language the post text asks the save note in,
                as `extract` takes it; `None` asks it in `FALLBACK_LANGUAGE`.

        Returns:
            The checked extraction with its `save_note` field, the model that
            answered, and the call's charge.

        Raises:
            ModelError: If the call failed, or its reply didn't follow the schema.
            UnknownContentTypeError: If `type_name` is not a registered type.
        """
        return await self._ask(
            self._escalation_generator,
            self._prompts.extraction_system + _SECTION_BREAK + self._prompts.escalation_system,
            [self._input_text(post, note_language or FALLBACK_LANGUAGE), *media],
            self._schema(type_name),
        )


def _has_informative_mention(extraction: Extraction) -> bool:
    """Whether the extraction lists a mention with at least one field that is not null."""
    if not isinstance(extraction, EntityExtraction):
        return False
    return any(mention.model_dump(exclude_none=True) for mention in extraction.entities)


def _with_absent_note_as_null(structured: Mapping[str, object]) -> Mapping[str, object]:
    """Read a reply that left the save note out as one whose note is null.

    The schema sent to the provider still requires the key. A reply without it
    keeps its extraction, and the confirm step sends the English fallback;
    anything else wrong in the reply still fails validation.
    """
    if SAVE_NOTE_FIELD in structured:
        return structured
    return {**structured, SAVE_NOTE_FIELD: None}


@cache
def _with_save_note(schema: type[Extraction], description: str) -> type[Extraction]:
    """Return the type's schema with the save note added, so one call writes both.

    The note may be null, so a reply without one still keeps its extraction.
    """
    return create_model(
        schema.__name__,
        __base__=schema,
        __module__=schema.__module__,
        save_note=(str | None, Field(description=description)),
    )


def _result(
    extraction: Extraction,
    escalation: Escalation,
    text_model: str,
    escalation_model: str | None,
    costs: CallCosts,
    note_language: str | None,
) -> ExtractionResult:
    """Split the reply into the type's extraction and the save note."""
    note = getattr(extraction, SAVE_NOTE_FIELD)
    return ExtractionResult(
        document=extraction.model_dump(mode="json", exclude={SAVE_NOTE_FIELD}),
        escalation=escalation,
        text_model=text_model,
        escalation_model=escalation_model,
        costs=costs,
        save_note=note if isinstance(note, str) else None,
        note_language=note_language,
    )


def _needs_escalation(
    registry: ContentTypeRegistry, type_name: str | None, extraction: Extraction
) -> bool:
    if type_name is None or registry.get(type_name).resolver is None:
        return False
    if not isinstance(extraction, EntityExtraction):
        return False
    return not any(mention.is_named() for mention in extraction.entities)
