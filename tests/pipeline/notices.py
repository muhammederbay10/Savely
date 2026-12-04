"""A fake text model for failed-save notices (SAV-46). Nothing here reaches the network.

All texts are synthetic.
"""

import re
from collections.abc import Sequence

from app.models.base import GenerationRequest, GenerationResult
from app.models.errors import ModelError

NOTICE_MODEL = "fake/notice"
# What the production input (`FAILURE_NOTICE_PROMPTS.input`) gives the model.
_INPUT = re.compile(r"Language: (?P<language>.*)\nCollection: (?P<collection>.*)")
_NO_COLLECTION = "(none)"


def notice_text(language: str, collection: str | None = None) -> str:
    """What `NoticeModel` writes for a language and a collection, as a model following the prompt.

    Args:
        language: The language tag the model was given.
        collection: The collection it was given; `None` for none.

    Returns:
        A synthetic notice that names the language and copies the collection.
    """
    if collection is None:
        return f"[{language}] Could not save this post. Share it again later."
    return f"[{language}] Could not save this post, it is not in {collection}. Share it later."


class NoticeModel:
    """Writes each notice from its request, or replays scripted results first.

    Attributes:
        requests: The request of every call, in order.
    """

    def __init__(self, scripted: Sequence[GenerationResult | ModelError] = ()) -> None:
        """Create the fake.

        Args:
            scripted: What the first calls return or raise, in order; later
                calls write `notice_text` for their request.
        """
        self._scripted = list(scripted)
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Record the call and return the next scripted result, or write the notice.

        Raises:
            ModelError: The next scripted result, if it is an error.
        """
        self.requests.append(request)
        if self._scripted:
            result = self._scripted.pop(0)
            if isinstance(result, ModelError):
                raise result
            return result
        return notice_reply(notice_text(*self.input_of(request)))

    @staticmethod
    def input_of(request: GenerationRequest) -> tuple[str, str | None]:
        """Return the language and the collection a request gave the model."""
        content = request.messages[-1].content
        assert isinstance(content, str)
        found = _INPUT.fullmatch(content)
        assert found is not None, "not a failure notice request"
        collection = found["collection"]
        return found["language"], None if collection == _NO_COLLECTION else collection


def notice_reply(
    text: str, *, finish_reason: str = "stop", cost_usd: float | None = 0.00001
) -> GenerationResult:
    """A text model's reply with the given text."""
    return GenerationResult(
        text=text,
        structured=None,
        tool_calls=(),
        finish_reason=finish_reason,
        model=NOTICE_MODEL,
        cost_usd=cost_usd,
    )
