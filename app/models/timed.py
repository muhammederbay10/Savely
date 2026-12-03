"""Model clients that log how long each call took (SAV-40).

Each wrapper passes the call on unchanged and logs one `model_call_timed`
record when it ends: the model's role, the operation, `duration_ms`,
`outcome` (`ok`, `error` with the error's class name, or `cancelled`), the
model that answered, and counts. Never the request or the answer. The ids of
the job and its step come from `app.logging_config.log_context`.

Code outside `app/models/` wraps its clients with
`app.models.factory.timed_model_clients`:

    models = timed_model_clients(build_model_clients(settings, http_client))
"""

import logging
from collections.abc import Sequence
from enum import StrEnum
from typing import Final

from app.logging_config import timed
from app.models.base import (
    Audio,
    Classifier,
    ContentPart,
    DecisionResult,
    Embedder,
    EmbeddingResult,
    GenerationRequest,
    GenerationResult,
    Generator,
    Question,
    Transcriber,
    Transcript,
)

logger = logging.getLogger(__name__)

MODEL_CALL_EVENT: Final = "model_call_timed"


class ModelRole(StrEnum):
    """Which client of `ModelClients` made a call (ARCHITECTURE §3.9)."""

    CLASSIFIER = "classifier"
    TRANSCRIBER = "transcriber"
    TEXT = "text"
    ESCALATION = "escalation"
    EMBEDDER = "embedder"


class TimedClassifier(Classifier):
    """A classifier that logs how long each decision took."""

    def __init__(self, inner: Classifier) -> None:
        """Wrap a classifier.

        Args:
            inner: The classifier that answers.
        """
        self._inner = inner

    async def decide(
        self, state: Sequence[ContentPart], questions: Sequence[Question]
    ) -> DecisionResult:
        """Answer the questions with the wrapped classifier, and log the call's duration.

        Args:
            state: What the questions are about.
            questions: The questions.

        Returns:
            The wrapped classifier's answers.
        """
        with timed(
            logger,
            MODEL_CALL_EVENT,
            role=ModelRole.CLASSIFIER,
            operation="decide",
            questions=len(questions),
        ) as timer:
            result = await self._inner.decide(state, questions)
            timer.fields["model"] = result.model
        return result


class TimedTranscriber(Transcriber):
    """A transcriber that logs how long each clip took, the fallback included."""

    def __init__(self, inner: Transcriber) -> None:
        """Wrap a transcriber.

        Args:
            inner: The transcriber that answers.
        """
        self._inner = inner

    async def transcribe(self, audio: Audio) -> Transcript:
        """Transcribe the clip with the wrapped transcriber, and log the call's duration.

        Args:
            audio: The clip.

        Returns:
            The wrapped transcriber's transcript.
        """
        with timed(
            logger, MODEL_CALL_EVENT, role=ModelRole.TRANSCRIBER, operation="transcribe"
        ) as timer:
            transcript = await self._inner.transcribe(audio)
            timer.fields["model"] = transcript.model
            timer.fields["attempts"] = len(transcript.attempts)
        return transcript


class TimedGenerator(Generator):
    """A generator that logs how long each reply took."""

    def __init__(self, inner: Generator, role: ModelRole) -> None:
        """Wrap a generator.

        Args:
            inner: The generator that answers.
            role: `TEXT` or `ESCALATION`.
        """
        self._inner = inner
        self._role = role

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Produce the reply with the wrapped generator, and log the call's duration.

        Args:
            request: The request.

        Returns:
            The wrapped generator's reply.
        """
        with timed(logger, MODEL_CALL_EVENT, role=self._role, operation="generate") as timer:
            result = await self._inner.generate(request)
            timer.fields["model"] = result.model
            timer.fields["finish_reason"] = result.finish_reason
            timer.fields["tool_calls"] = len(result.tool_calls)
        return result


class TimedEmbedder(Embedder):
    """An embedder that logs how long each batch took."""

    def __init__(self, inner: Embedder) -> None:
        """Wrap an embedder.

        Args:
            inner: The embedder that answers.
        """
        self._inner = inner

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        """Embed the texts with the wrapped embedder, and log the call's duration.

        Args:
            texts: The texts.

        Returns:
            The wrapped embedder's vectors.
        """
        with timed(
            logger, MODEL_CALL_EVENT, role=ModelRole.EMBEDDER, operation="embed", texts=len(texts)
        ) as timer:
            result = await self._inner.embed(texts)
            timer.fields["model"] = result.model
        return result
