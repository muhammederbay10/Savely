"""Structured logging: every log record is written as one JSON object per line.

Usage:
    logger = logging.getLogger(__name__)
    logger.info("item_indexed", extra={"item_id": str(item.id), "step": "extract"})

Never log secrets, tokens, raw webhook bodies or personal data. Uvicorn's access
log is switched off for that reason: it holds client addresses and query strings.

**Timing** (SAV-40). `timed()` measures a block and logs one record when it
ends, with `duration_ms` and `outcome`:

    with log_context(saved_item_id=str(item_id)):
        with timed(logger, "indexing_step_timed", step="classify") as timer:
            result = await classify()
            timer.fields["type"] = result.type_name

`log_context()` adds ids to every timing record logged inside it, also from
the tasks it starts, so the model calls of one job can be told apart from
another job's. Only ids, names and counts go into either, never content.
"""

import asyncio
import json
import logging
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from types import MappingProxyType, TracebackType
from typing import Final, Self, TextIO

from app.config.base import LogLevel

# Attributes every LogRecord has. Anything else on a record came from `extra=`.
# `message` and `asctime` are only set while a record is being formatted.
_STANDARD_RECORD_ATTRIBUTES = frozenset({*logging.makeLogRecord({}).__dict__, "message", "asctime"})

# Uvicorn gives these loggers their own plain-text handlers and their own level.
# They are routed through the root logger instead, at the configured level, so
# server logs are JSON too and obey `LOG_LEVEL`.
_UVICORN_SERVER_LOGGER_NAMES = ("uvicorn", "uvicorn.error")

# Access records carry the client's address and the full request line, including
# query strings. Both can be personal data or secrets, so they are never written.
_UVICORN_ACCESS_LOGGER_NAME = "uvicorn.access"

# httpx logs every request line, with the full URL, at INFO, and httpcore adds
# connection details at DEBUG. A media link from a webhook is a signed, private
# URL, so these loggers never write below WARNING.
_HTTP_CLIENT_LOGGER_NAMES = ("httpx", "httpcore")
_HTTP_CLIENT_MIN_LEVEL = logging.WARNING

# How a timed block ended when it set no outcome of its own.
OUTCOME_OK: Final = "ok"
OUTCOME_ERROR: Final = "error"
OUTCOME_CANCELLED: Final = "cancelled"
_MILLISECONDS_PER_SECOND: Final = 1000
_DURATION_DECIMALS: Final = 1

# The ids `log_context` adds to timing records. A context variable, so each
# job and each task it starts sees only its own.
_LOG_CONTEXT: ContextVar[Mapping[str, object]] = ContextVar(
    "log_context", default=MappingProxyType({})
)


class JsonLogFormatter(logging.Formatter):
    """Formats a log record as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a record, including any fields passed through `extra=`.

        Args:
            record: The log record to format.

        Returns:
            A JSON string with `timestamp`, `level`, `logger` and `message`,
            the extra fields, and `exception` when the record carries one.
        """
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(
            (name, value)
            for name, value in record.__dict__.items()
            if name not in _STANDARD_RECORD_ATTRIBUTES
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: LogLevel, stream: TextIO = sys.stdout) -> None:
    """Send logs to one JSON handler on the root logger, at one minimum severity.

    The level is enforced on the handler, so it also holds for libraries that set
    a level on their own loggers. Uvicorn's server logs go through the same
    handler, and its access log is switched off. The HTTP client's request
    lines, which hold full URLs, are only written from WARNING up.

    Calling it again replaces the previous handler, so it is safe to call once
    per application start.

    Args:
        level: Minimum severity to write.
        stream: Where log lines are written.
    """
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    handler.setLevel(level)

    root_logger = logging.getLogger()
    root_logger.handlers = [handler]
    root_logger.setLevel(level)

    for name in _UVICORN_SERVER_LOGGER_NAMES:
        server_logger = logging.getLogger(name)
        server_logger.handlers = []
        server_logger.propagate = True
        server_logger.setLevel(level)

    for name in _HTTP_CLIENT_LOGGER_NAMES:
        logging.getLogger(name).setLevel(
            max(logging.getLevelNamesMapping()[level], _HTTP_CLIENT_MIN_LEVEL)
        )

    _disable_uvicorn_access_log()


def _disable_uvicorn_access_log() -> None:
    """Leave the access logger with no handler to reach.

    This is the state uvicorn's own `--no-access-log` option produces, and
    uvicorn then skips building access records at all.
    """
    access_logger = logging.getLogger(_UVICORN_ACCESS_LOGGER_NAME)
    access_logger.handlers = []
    access_logger.propagate = False


@contextmanager
def log_context(**fields: object) -> Iterator[None]:
    """Add fields to every timing record logged inside the block.

    Inner blocks add to the outer ones, and tasks started inside the block see
    the fields too. Pass ids, names and counts only, never content.

    Args:
        **fields: The fields to add, e.g. `saved_item_id` or `step`.

    Yields:
        Nothing; the fields apply until the block ends.
    """
    token = _LOG_CONTEXT.set({**_LOG_CONTEXT.get(), **fields})
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


def milliseconds_since(started: datetime, now: datetime | None = None) -> float:
    """Return how many milliseconds passed since a wall-clock time.

    For times another machine wrote, such as when a user sent a message, the
    result also holds the difference between the two clocks.

    Args:
        started: The earlier time, with its time zone.
        now: The later time; the current time when `None`.

    Returns:
        The milliseconds, rounded like `duration_ms`.
    """
    seconds = ((now or datetime.now(UTC)) - started).total_seconds()
    return round(seconds * _MILLISECONDS_PER_SECOND, _DURATION_DECIMALS)


class Timer:
    """Measures one block and logs it when the block ends; made by `timed()`.

    Attributes:
        outcome: How the block ended. Left `None`, it becomes `ok`, `error` or
            `cancelled`; an outcome the block set is kept, also on an error.
        fields: More fields for the record, which the block may add to.
    """

    def __init__(self, logger: logging.Logger, event: str, fields: dict[str, object]) -> None:
        """Create the timer; it starts when the block is entered.

        Args:
            logger: Where the record goes.
            event: The record's message, e.g. `indexing_step_timed`.
            fields: The record's first fields.
        """
        self.outcome: str | None = None
        self.fields = fields
        self._logger = logger
        self._event = event
        self._started = 0.0

    def __enter__(self) -> Self:
        """Start measuring.

        Returns:
            The timer, so the block can set its outcome and fields.
        """
        self._started = time.perf_counter()
        return self

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Log the record: the duration, the outcome and every field.

        An error's class name is logged, never its message, and the error
        goes on as it was.
        """
        duration_seconds = time.perf_counter() - self._started
        fields: dict[str, object] = {**_LOG_CONTEXT.get(), **self.fields}
        if error_type is not None:
            fields["error"] = error_type.__name__
        fields["outcome"] = self.outcome or _outcome_of(error_type)
        fields["duration_ms"] = round(
            duration_seconds * _MILLISECONDS_PER_SECOND, _DURATION_DECIMALS
        )
        self._logger.info(self._event, extra=fields)


def timed(logger: logging.Logger, event: str, **fields: object) -> Timer:
    """Measure a block with a monotonic clock and log one record when it ends.

    The record holds the `log_context` fields, `fields`, `outcome`,
    `duration_ms` and, after an error, `error` with the error's class name.

    Args:
        logger: Where the record goes.
        event: The record's message.
        **fields: Ids, names and counts to log with it; never content.

    Returns:
        A context manager; use it as `with timed(...) as timer:`.
    """
    return Timer(logger, event, dict(fields))


def _outcome_of(error_type: type[BaseException] | None) -> str:
    if error_type is None:
        return OUTCOME_OK
    if issubclass(error_type, asyncio.CancelledError):
        return OUTCOME_CANCELLED
    return OUTCOME_ERROR
