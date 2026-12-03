"""Shared fixtures. Tests never read the developer's `.env` or call external services."""

import logging
import os
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta

import pytest
from arq.connections import ArqRedis
from httpx import ASGITransport, AsyncClient
from pydantic import HttpUrl, PostgresDsn, RedisDsn, SecretStr
from sqlalchemy import URL
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.auth.fakes import FakeAuthProvider
from app.config.auth import AuthSettings
from app.config.base import Settings
from app.config.signup_mode import SignupMode
from app.ingestion.jobs import create_arq_redis
from app.ingestion.session_state import RedisIngestionState
from app.main import create_app
from tests.database import (
    TEST_EMBEDDING_DIMENSION,
    admin_url_or_skip,
    create_database,
    drop_database,
    run_alembic,
)

# pytester runs pytest inside a test, to check the skip guard. The skip guard makes
# skipped tests fail when FAIL_ON_SKIPPED_TESTS=1, as in CI (tests/skip_guard.py).
pytest_plugins = ["pytester", "tests.skip_guard"]

REDIS_URL_VARIABLE = "TEST_REDIS_URL"
TEST_DATABASE_URL = "postgresql+asyncpg://test_user:test_password@localhost:5432/test_db"
TEST_REDIS_URL = "redis://localhost:6379/0"
# Synthetic values. The real ones only ever live in `.env`.
TEST_META_APP_SECRET = "synthetic-app-secret-7c1e"
TEST_META_WEBHOOK_VERIFY_TOKEN = "synthetic-verify-token-52ab"
TEST_COLLECTION_HINT_WINDOW_SECONDS = 30
TEST_INGESTION_STATE_TTL_SECONDS = 3600
TEST_SIGNUP_BASE_URL = "https://signup.example.test/"
TEST_PAIRING_CODE_LENGTH = 8
TEST_PAIRING_CODE_TTL_SECONDS = 600
TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR = 3
TEST_SIGNUP_REMINDER_INTERVAL_SECONDS = 3600
TEST_PAIRING_MAX_CODES_PER_HOUR = 3
TEST_WEB_SESSION_MINUTES = 30
TEST_SIGNUP_MAX_EMAIL_CODES_PER_HOUR = 3
# High, because the website-wide count is shared by every test in a run.
TEST_SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR = 100000
TEST_UNLINKED_WEB_ACCOUNT_TTL_SECONDS = 604800
TEST_SIGNUP_STATUS_REFRESH_SECONDS = 5
TEST_INSTAGRAM_BOT_USERNAME = "savely.test.bot"
TEST_AUTH_PROVIDER_API_URL = "https://auth-provider.example.test"
TEST_AUTH_PROVIDER_PROJECT_ID = "project-test-synthetic"
TEST_AUTH_PROVIDER_SECRET = "synthetic-auth-provider-secret-3f9d"
TEST_AUTH_PROVIDER_TIMEOUT_SECONDS = 5.0
TEST_EMAIL_CODE_MINUTES = 10


LOGGERS_CHANGED_BY_LOGGING_SETUP = (
    "",
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "httpx",
    "httpcore",
)


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    """Undo `configure_logging` and uvicorn's own setup after each test."""
    loggers = [logging.getLogger(name) for name in LOGGERS_CHANGED_BY_LOGGING_SETUP]
    saved = [(list(logger.handlers), logger.level, logger.propagate) for logger in loggers]
    yield
    for logger, (handlers, level, propagate) in zip(loggers, saved, strict=True):
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate


@pytest.fixture
def settings() -> Settings:
    return Settings(
        log_level="INFO",
        database_url=PostgresDsn(TEST_DATABASE_URL),
        redis_url=RedisDsn(TEST_REDIS_URL),
        embedding_dimension=TEST_EMBEDDING_DIMENSION,
        meta_app_secret=SecretStr(TEST_META_APP_SECRET),
        meta_webhook_verify_token=SecretStr(TEST_META_WEBHOOK_VERIFY_TOKEN),
        collection_hint_window_seconds=TEST_COLLECTION_HINT_WINDOW_SECONDS,
        ingestion_state_ttl_seconds=TEST_INGESTION_STATE_TTL_SECONDS,
    )


def make_auth_settings() -> AuthSettings:
    """Signup settings with the test values, never read from the environment."""
    return AuthSettings(
        _env_file=None,
        signup_base_url=HttpUrl(TEST_SIGNUP_BASE_URL),
        pairing_code_length=TEST_PAIRING_CODE_LENGTH,
        pairing_code_ttl_seconds=TEST_PAIRING_CODE_TTL_SECONDS,
        pairing_max_failed_claims_per_hour=TEST_PAIRING_MAX_FAILED_CLAIMS_PER_HOUR,
        signup_reminder_interval_seconds=TEST_SIGNUP_REMINDER_INTERVAL_SECONDS,
        pairing_max_codes_per_hour=TEST_PAIRING_MAX_CODES_PER_HOUR,
        web_session_minutes=TEST_WEB_SESSION_MINUTES,
        signup_max_email_codes_per_hour=TEST_SIGNUP_MAX_EMAIL_CODES_PER_HOUR,
        signup_max_email_codes_total_per_hour=TEST_SIGNUP_MAX_EMAIL_CODES_TOTAL_PER_HOUR,
        unlinked_web_account_ttl_seconds=TEST_UNLINKED_WEB_ACCOUNT_TTL_SECONDS,
        signup_status_refresh_seconds=TEST_SIGNUP_STATUS_REFRESH_SECONDS,
        instagram_bot_username=TEST_INSTAGRAM_BOT_USERNAME,
    )


@pytest.fixture
def auth_settings() -> AuthSettings:
    """Signup settings with the test values."""
    return make_auth_settings()


@pytest.fixture
def auth_provider() -> FakeAuthProvider:
    """An in-memory auth provider; the app never calls Stytch in tests."""
    return FakeAuthProvider()


@pytest.fixture
async def client(
    settings: Settings, auth_settings: AuthSettings, auth_provider: FakeAuthProvider
) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(
        app=create_app(settings, auth_settings, auth_provider, SignupMode.OPEN)
    )
    async with AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        yield http_client


@pytest.fixture(scope="session")
def database_admin_url() -> URL:
    """URL of the Postgres server that test databases are created on."""
    return admin_url_or_skip()


@pytest.fixture
def empty_database_url(database_admin_url: URL) -> Iterator[URL]:
    """A new, empty database, dropped after the test."""
    database_url = create_database(database_admin_url)
    try:
        yield database_url
    finally:
        drop_database(database_admin_url, database_url)


@pytest.fixture(scope="session")
def migrated_database_url(
    database_admin_url: URL, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[URL]:
    """A database with every migration applied, shared by the whole test run."""
    database_url = create_database(database_admin_url)
    try:
        run_alembic(database_url, tmp_path_factory.mktemp("alembic"), "upgrade", "head")
        yield database_url
    finally:
        drop_database(database_admin_url, database_url)


@pytest.fixture
async def db_session(migrated_database_url: URL) -> AsyncIterator[AsyncSession]:
    """A session on the migrated database. Everything a test writes is rolled back."""
    engine = create_async_engine(migrated_database_url, poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            async with AsyncSession(
                bind=connection,
                join_transaction_mode="create_savepoint",
                expire_on_commit=False,
            ) as session:
                yield session
            await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.fixture
async def session_factory(
    migrated_database_url: URL,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """A session factory on the migrated database, for code that commits by itself.

    Every session uses one connection inside one outer transaction. A commit
    only releases a savepoint, and everything is rolled back after the test.
    """
    engine = create_async_engine(migrated_database_url, poolclass=NullPool)
    try:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            yield async_sessionmaker(
                bind=connection,
                join_transaction_mode="create_savepoint",
                expire_on_commit=False,
            )
            await transaction.rollback()
    finally:
        await engine.dispose()


@pytest.fixture
def redis_url() -> str:
    """URL of the Redis server for tests that need one, or skip the test."""
    url = os.environ.get(REDIS_URL_VARIABLE)
    if not url:
        pytest.skip(f"{REDIS_URL_VARIABLE} is not set, so tests that need Redis are skipped")
    return url


@pytest.fixture
async def ingestion_redis(redis_url: str) -> AsyncIterator[ArqRedis]:
    """A client of the test Redis, for the job queue and ingestion's state."""
    redis = create_arq_redis(redis_url)
    try:
        yield redis
    finally:
        await redis.aclose(close_connection_pool=True)


@pytest.fixture
def ingestion_state(ingestion_redis: ArqRedis) -> RedisIngestionState:
    """Ingestion's state in the test Redis. Every test uses new user ids, so keys never meet."""
    return RedisIngestionState(ingestion_redis, timedelta(seconds=TEST_INGESTION_STATE_TTL_SECONDS))
