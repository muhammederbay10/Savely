"""FastAPI application: app factory, the health endpoint, the webhooks and the signup website.

Run with `uvicorn app.main:create_app --factory`.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Literal

import httpx
from fastapi import FastAPI
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.webhooks import create_instagram_webhook_router
from app.auth.base import AuthProvider
from app.auth.stytch import StytchAuthProvider
from app.config.auth import AuthSettings, get_auth_settings
from app.config.auth_provider import get_auth_provider_settings
from app.config.base import Settings, get_settings
from app.config.signup_mode import SignupMode, get_signup_mode_settings
from app.db.session import create_engine, create_session_factory
from app.ingestion.jobs import ArqJobQueue, create_arq_redis
from app.ingestion.service import IngestionService
from app.ingestion.session_state import RedisIngestionState
from app.logging_config import configure_logging
from app.signup.cleanup import ProviderAccountDeletions
from app.signup.gate import SignupGate
from app.signup.state import SignupState
from app.signup.website import SignupWebsite
from app.web.signup import create_signup_router

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Body returned by `GET /health`."""

    status: Literal["ok"]


async def health() -> HealthResponse:
    """Report that the API process is up and able to serve requests.

    This is a liveness check only. It does not contact Postgres or Redis.

    Returns:
        A response with `status` set to `"ok"`.
    """
    return HealthResponse(status="ok")


def create_app(
    settings: Settings | None = None,
    auth_settings: AuthSettings | None = None,
    auth_provider: AuthProvider | None = None,
    signup_mode: SignupMode | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Building it opens no connection. Postgres, Redis and the auth provider are
    first contacted by the first request that needs them, and their
    connections are closed when the app shuts down.

    Args:
        settings: Configuration to use. Defaults to the settings read from the
            environment.
        auth_settings: The signup gate's and website's configuration. Defaults
            to the settings read from the environment; not read while signup is off.
        auth_provider: Sends email codes and checks sessions for the signup
            website. Defaults to Stytch, configured from the environment
            (`AuthProviderSettings`); tests pass a fake.
        signup_mode: `SIGNUP_MODE`. Defaults to the environment's. With `off`,
            there is no gate and no `/signup`, and no other signup setting is read.

    Returns:
        The configured application.

    Raises:
        pydantic.ValidationError: If some settings are not given and a
            required environment variable is missing or invalid.
    """
    app_settings = settings or get_settings()
    mode = signup_mode or get_signup_mode_settings().signup_mode
    configure_logging(app_settings.log_level)

    engine = create_engine(str(app_settings.database_url))
    redis = create_arq_redis(str(app_settings.redis_url))
    sessions = create_session_factory(engine)
    job_queue = ArqJobQueue(redis)
    ingestion = IngestionService(
        session_factory=sessions,
        job_queue=job_queue,
        state=RedisIngestionState(
            redis, timedelta(seconds=app_settings.ingestion_state_ttl_seconds)
        ),
        collection_hint_window=timedelta(seconds=app_settings.collection_hint_window_seconds),
    )
    http_client = httpx.AsyncClient()

    @asynccontextmanager
    async def close_connections_on_shutdown(_: FastAPI) -> AsyncIterator[None]:
        yield
        await http_client.aclose()
        await redis.aclose(close_connection_pool=True)
        await engine.dispose()

    app = FastAPI(title="Savely", lifespan=close_connections_on_shutdown)
    app.add_api_route("/health", health, methods=["GET"])
    gate: SignupGate | None = None
    if mode is not SignupMode.OFF:
        signup_settings = auth_settings or get_auth_settings()
        provider = auth_provider or StytchAuthProvider(http_client, get_auth_provider_settings())
        signup_state = SignupState(redis)
        gate = SignupGate(
            sessions,
            signup_state,
            job_queue,
            signup_settings,
            provider.name,
            required=mode is SignupMode.REQUIRED,
        )
        website = _build_website(sessions, signup_state, job_queue, signup_settings, provider)
        app.include_router(create_signup_router(website, signup_settings))
    app.include_router(create_instagram_webhook_router(app_settings, ingestion, gate))

    logger.info(
        "app_created", extra={"log_level": app_settings.log_level, "signup_mode": mode.value}
    )
    return app


def _build_website(
    sessions: async_sessionmaker[AsyncSession],
    state: SignupState,
    job_queue: ArqJobQueue,
    settings: AuthSettings,
    provider: AuthProvider,
) -> SignupWebsite:
    deletions = ProviderAccountDeletions(
        sessions, provider, request_retention=timedelta(minutes=settings.web_session_minutes)
    )
    return SignupWebsite(sessions, state, job_queue, provider, deletions, settings)
