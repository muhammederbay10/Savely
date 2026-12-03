"""Looks up a sender's Instagram username, for the signup website (decision record 0023, point 9).

It uses Meta's official User Profile API for messaging,
`GET <graph api>/<IGSID>?fields=username`, with the bot's access token in a
header. The Instagram-scoped id is the identity; the username is only shown,
so the user can see which account claimed their code.
"""

from typing import Final

import httpx
from pydantic import BaseModel, ValidationError

from app.config.messenger import MessengerSettings

_USERNAME_FIELD: Final = "username"


class ProfileLookupError(Exception):
    """The username could not be looked up. The message holds no id and no name."""


class _Profile(BaseModel):
    username: str | None = None


class InstagramProfiles:
    """Reads usernames of the people who write to the bot."""

    def __init__(self, http_client: httpx.AsyncClient, settings: MessengerSettings) -> None:
        """Create the client.

        Args:
            http_client: The HTTP client to use. The caller owns and closes it;
                tests pass one with a mock transport.
            settings: The Graph API's address, the bot's access token and the
                time limit of one request (`SEND_API_TIMEOUT_SECONDS`, shared
                with the Send API).
        """
        self._http_client = http_client
        self._settings = settings
        self._base_url = str(settings.instagram_graph_api_url).rstrip("/")

    async def username(self, sender_id: str) -> str | None:
        """Return a sender's username.

        Args:
            sender_id: The sender's Instagram-scoped id.

        Returns:
            The username without "@"; `None` when Meta returns none.

        Raises:
            ProfileLookupError: If Meta could not be reached, refused the
                request or answered with something that is not a profile.
        """
        token = self._settings.instagram_access_token.get_secret_value()
        try:
            response = await self._http_client.get(
                f"{self._base_url}/{sender_id}",
                params={"fields": _USERNAME_FIELD},
                headers={"Authorization": f"Bearer {token}"},
                timeout=self._settings.send_api_timeout_seconds,
            )
        except httpx.HTTPError as error:
            raise ProfileLookupError(f"no answer from Meta: {type(error).__name__}") from error
        if not response.is_success:
            raise ProfileLookupError(f"Meta refused the lookup with HTTP {response.status_code}")
        try:
            profile = _Profile.model_validate_json(response.content)
        except ValidationError as error:
            raise ProfileLookupError("Meta's answer is not a profile") from error
        username = (profile.username or "").strip().removeprefix("@")
        return username or None
