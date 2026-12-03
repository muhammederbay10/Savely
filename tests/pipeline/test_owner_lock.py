"""`OwnerLock`, the test helper that locks a user's row: it reports a lock it couldn't take.

A helper that waits forever for a lock that failed would hang the suite
instead of naming the cause, and one that leaves its connection behind when
the caller gives up would leak it into later tests.

These tests need Postgres with PostGIS and pgvector (`TEST_DATABASE_ADMIN_URL`).
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable

import pytest
from sqlalchemy import URL, event
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from tests.pipeline.conftest import OwnerLock
from tests.pipeline.harness import Pipeline, add_user


class SyntheticConnectError(OSError):
    """Stands in for a database that refuses the connection."""


class SyntheticLockError(Exception):
    """Stands in for a locking SELECT that the database rejects."""


@pytest.fixture
async def engine(migrated_database_url: URL) -> AsyncIterator[AsyncEngine]:
    """An engine of the lock's own, so its pool shows only the lock's connections."""
    engine = create_async_engine(migrated_database_url)
    try:
        yield engine
    finally:
        await engine.dispose()


def on_locking_select(engine: AsyncEngine, action: Callable[[], None]) -> None:
    """Run `action` just before the engine sends a `SELECT … FOR UPDATE`."""

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def before(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
        if "FOR UPDATE" in statement:
            action()


async def test_a_connection_that_fails_reaches_the_caller(engine: AsyncEngine) -> None:
    @event.listens_for(engine.sync_engine, "do_connect")
    def refuse(*_args: object) -> None:
        raise SyntheticConnectError("synthetic refused connection")

    lock = OwnerLock(engine, uuid.uuid4())

    with pytest.raises(SyntheticConnectError, match="synthetic refused connection"):
        await lock.hold()
    await lock.release()


async def test_a_locking_select_that_fails_reaches_the_caller_and_returns_its_connection(
    engine: AsyncEngine,
) -> None:
    def reject() -> None:
        raise SyntheticLockError("synthetic rejected lock")

    on_locking_select(engine, reject)
    lock = OwnerLock(engine, uuid.uuid4())

    with pytest.raises(SyntheticLockError, match="synthetic rejected lock"):
        await lock.hold()
    assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    await lock.release()


async def test_a_cancelled_hold_stops_waiting_and_returns_its_connection(
    committed_pipeline: Pipeline, committed_engine: AsyncEngine, engine: AsyncEngine
) -> None:
    # Another connection holds the row, so the second lock's SELECT can't
    # finish; it is cancelled while it waits.
    user_id = await add_user(committed_pipeline.sessions)
    first = OwnerLock(committed_engine, user_id)
    await first.hold()
    selecting = asyncio.Event()
    on_locking_select(engine, selecting.set)
    second = OwnerLock(engine, user_id)
    try:
        holding = asyncio.create_task(second.hold())
        await selecting.wait()
        holding.cancel()

        with pytest.raises(asyncio.CancelledError):
            await holding
        assert engine.pool.checkedout() == 0  # type: ignore[attr-defined]
    finally:
        await first.release()
    await second.release()
