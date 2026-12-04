"""Synthetic cases, a fake media reader and a fake OpenRouter for the SAV-61 spike tests."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from app.pipeline.steps.extract import DESCRIBES_POST_FIELD
from scripts.spikes.video_models.runner import TYPE_SCHEMA_NAME

FIXTURE = (
    Path(__file__).parents[1] / "fixtures/openrouter/video_models/chat_completion_video_place.json"
)
VIDEO_SECONDS = 20.0
FRAME_BYTES = b"synthetic jpeg frame"
PRIVATE_CAPTION = "a private caption that must never reach a log line"
REPLY_COST = 0.0013885
TYPE_COST = 0.0004

PLACE_ANSWER: dict[str, object] = {
    "summary": "A café with a flat white, its name on the sign.",
    "category": "specialty coffee shop",
    "tags": ["flat white"],
    "entities": [{"name": "Example Roasters", "area_hint": "Kadıköy", "cuisine": "coffee"}],
}


def case_line(
    media_path: Path,
    *,
    case_id: str = "cafe-sign-only",
    type_name: str = "place",
    name: object = ("Example Roasters",),
    area: object = ("Kadıköy",),
    category: object = ("cafe", "coffee shop"),
    caption: str | None = PRIVATE_CAPTION,
) -> dict[str, object]:
    """Return one case as a JSON object, with lists for its accepted wordings."""
    return {
        "id": case_id,
        "media_path": str(media_path),
        "caption": caption,
        "transcript": None,
        "collection": "Food",
        "expected": {
            "type": type_name,
            "category": list(category) if isinstance(category, tuple) else category,
            "name": list(name) if isinstance(name, tuple) else name,
            "area": list(area) if isinstance(area, tuple) else area,
            "notes": "synthetic",
        },
    }


def write_cases(folder: Path, lines: list[dict[str, object]]) -> Path:
    """Write the cases file into `folder` and return its path."""
    path = folder / "cases.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def write_media(folder: Path, name: str = "cafe.mp4", data: bytes = b"synthetic video") -> Path:
    """Write a synthetic media file and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return path


class FakeMediaReader:
    """Reports a fixed length and returns the same synthetic frame, recording every call."""

    def __init__(self, duration_seconds: float | None = VIDEO_SECONDS) -> None:
        """Create the fake with the length it reports for every video."""
        self.duration = duration_seconds
        self.probed: list[Path] = []
        self.frames_at: list[float] = []

    async def duration_seconds(self, source: Path) -> float | None:
        """Record the probe and return the fixed length."""
        self.probed.append(source)
        return self.duration

    async def frame(self, source: Path, at_seconds: float) -> bytes:
        """Record where a frame was taken and return a synthetic JPEG."""
        self.frames_at.append(at_seconds)
        return FRAME_BYTES


Answer = Callable[[httpx.Request, dict[str, Any]], httpx.Response]


def fixture_reply(content: object = None, *, cost: object = REPLY_COST) -> httpx.Response:
    """Return the recorded reply, with another answer or charge if given."""
    body = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if content is not None:
        body["choices"][0]["message"]["content"] = (
            content if isinstance(content, str) else json.dumps(content)
        )
    body["usage"]["cost"] = cost
    return httpx.Response(200, json=body)


def _answering_describes_post(reply: httpx.Response) -> httpx.Response:
    """Add `describes_post: true` to an extraction answer that is a JSON object without it.

    The recorded reply and these answers predate SAV-64, which makes every
    extraction reply answer `describes_post` (decision record 0023). Anything
    else, such as the invalid answers some tests send, is returned unchanged.
    """
    try:
        body = reply.json()
        message = body["choices"][0]["message"]
        answer = json.loads(message["content"])
    except (ValueError, KeyError, IndexError, TypeError):
        return reply
    if not isinstance(answer, dict) or DESCRIBES_POST_FIELD in answer:
        return reply
    message["content"] = json.dumps({**answer, DESCRIBES_POST_FIELD: True})
    return httpx.Response(reply.status_code, json=body, headers=reply.headers)


def is_type_step(body: dict[str, Any]) -> bool:
    """Whether a chat completion request is the type step's."""
    return bool(body["response_format"]["json_schema"]["name"] == TYPE_SCHEMA_NAME)


class FakeOpenRouter:
    """Answers chat completions from the fixture, and keeps every request it saw.

    The type step is answered with `type_answer`, the extraction step with a
    place. `answer` replaces the extraction step's reply, `type_reply` the type
    step's.
    """

    def __init__(
        self,
        answer: Answer | None = None,
        *,
        type_answer: object = "place",
        type_reply: Answer | None = None,
    ) -> None:
        """Create the fake."""
        self.answer = answer
        self.type_answer = type_answer
        self.type_reply = type_reply
        self.requests: list[httpx.Request] = []
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the request and answer it."""
        self.requests.append(request)
        body = json.loads(request.content)
        self.bodies.append(body)
        if is_type_step(body):
            if self.type_reply is not None:
                return self.type_reply(request, body)
            return fixture_reply({"type": self.type_answer}, cost=TYPE_COST)
        if self.answer is not None:
            return _answering_describes_post(self.answer(request, body))
        return _answering_describes_post(fixture_reply(copy.deepcopy(PLACE_ANSWER)))

    def transport(self) -> httpx.MockTransport:
        """Return an httpx transport that sends every request here."""
        return httpx.MockTransport(self)

    def type_bodies(self) -> list[dict[str, Any]]:
        """Return the type step's request bodies."""
        return [body for body in self.bodies if is_type_step(body)]

    def extraction_bodies(self) -> list[dict[str, Any]]:
        """Return the extraction step's request bodies."""
        return [body for body in self.bodies if not is_type_step(body)]
