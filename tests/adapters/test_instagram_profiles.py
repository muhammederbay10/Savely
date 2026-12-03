"""The username lookup: one Graph API request with the token in a header."""

import httpx
import pytest

from app.adapters.instagram_profiles import InstagramProfiles, ProfileLookupError
from tests.agent.support import ACCESS_TOKEN, GRAPH_API_URL, messenger_settings

SENDER_ID = "1000000000000001"


def profiles_answering(
    handler: httpx.MockTransport | None = None, *, response: httpx.Response | None = None
) -> tuple[InstagramProfiles, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert response is not None
        return response

    client = httpx.AsyncClient(transport=handler or httpx.MockTransport(respond))
    return InstagramProfiles(client, messenger_settings()), requests


async def test_username_is_read_with_the_token_in_a_header_and_never_in_the_url() -> None:
    profiles, requests = profiles_answering(
        response=httpx.Response(200, json={"username": "savely.fan", "id": SENDER_ID})
    )

    assert await profiles.username(SENDER_ID) == "savely.fan"
    (request,) = requests
    assert str(request.url) == f"{GRAPH_API_URL}/{SENDER_ID}?fields=username"
    assert request.headers["Authorization"] == f"Bearer {ACCESS_TOKEN}"
    assert ACCESS_TOKEN not in str(request.url)


@pytest.mark.parametrize("body", [{"id": SENDER_ID}, {"username": "  "}, {"username": None}])
async def test_a_profile_without_a_username_gives_none(body: dict[str, object]) -> None:
    profiles, _ = profiles_answering(response=httpx.Response(200, json=body))

    assert await profiles.username(SENDER_ID) is None


async def test_a_leading_at_sign_is_dropped() -> None:
    profiles, _ = profiles_answering(response=httpx.Response(200, json={"username": "@fan"}))

    assert await profiles.username(SENDER_ID) == "fan"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, json={"error": {"message": "secret detail", "code": 100}}),
        httpx.Response(500),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json=["not", "a", "profile"]),
    ],
)
async def test_a_refused_or_unreadable_answer_is_a_lookup_error_without_details(
    response: httpx.Response,
) -> None:
    profiles, _ = profiles_answering(response=response)

    with pytest.raises(ProfileLookupError) as raised:
        await profiles.username(SENDER_ID)
    assert SENDER_ID not in str(raised.value)
    assert "secret detail" not in str(raised.value)


async def test_no_connection_is_a_lookup_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    profiles, _ = profiles_answering(httpx.MockTransport(refuse))

    with pytest.raises(ProfileLookupError, match="ConnectError"):
        await profiles.username(SENDER_ID)
