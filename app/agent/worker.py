"""The chat worker: runs `answer_chat_message` jobs from the chat queue (record 0015, Q5).

Run it with `python -m app.agent.worker`. It reads only the chat queue
(`app.ingestion.jobs.CHAT_QUEUE`), separate from indexing, so a long indexing
run never holds up an answer. It reads `Settings`, `ModelSettings`,
`PipelineSettings`, `RetrievalSettings`, `AgentSettings`, `MessengerSettings`
and `ChatSettings` from the environment.

One job answers one message (`app.agent.chat.ChatResponder`). It first
settles whether a text sent right after a share names that post's collection,
with the decision model and `COLLECTION_HINT_MIN_PROBABILITY` (record 0018). A worker runs up
to `CHAT_CONCURRENCY` jobs at once. A failure before sending that may pass
later is tried again after `CHAT_RETRY_DELAY_SECONDS` times the try's number,
up to `CHAT_MAX_TRIES` runs; the last one sends the error message instead.
`CHAT_RUN_DEADLINE_SECONDS` bounds the preparation of each try, and arq's own
`CHAT_JOB_TIMEOUT_SECONDS` is only a backstop.

It also runs the signup gate's `send_signup_reply` jobs (decision record 0023),
which send a fixed reply to a sender who may have no Savely account yet. They
read `AuthSettings` too.

**The signup cleanup** (`app.signup.cleanup`) runs here as an arq cron every
`SIGNUP_CLEANUP_INTERVAL_SECONDS`: it deletes old pairing requests, and the
Stytch users that are due. It reads `SignupCleanupSettings` and
`AuthProviderSettings`.

**"Delete my data"** goes through one `UserDataEraser`, built here with every
store outside Postgres: ingestion's Redis state and jobs, the pending deletion
request, short-term memory, the signup gate's counters and queued replies, and
the media store.
After the commit, it deletes the user's Stytch user through the signup cleanup.

**Timing** (SAV-40). Each try logs `chat_job_started` with how long it
waited in the queue, under a random `chat_run_id` that every timing record of
the try carries; no id of the user or the message is logged. Every model call
logs its duration (`app.models.timed`), and the agent times its own steps and
tool calls (`docs/development.md`, "Timing")

The job's arguments are ids, and its result is the outcome's name, so neither
holds a message or any other content.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Final

import httpx
from arq import Retry
from arq.connections import ArqRedis, RedisSettings
from arq.cron import cron
from arq.typing import StartupShutdown
from arq.worker import Worker, func
from pydantic import TypeAdapter
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.adapters.base import Platform
from app.adapters.instagram_profiles import InstagramProfiles
from app.agent.agent import ResponseAgent
from app.agent.chat import ChatPayloads, ChatResponder, RetryLaterError
from app.agent.deletion_requests import RedisDeletionRequests
from app.agent.prompts import AGENT_PROMPTS
from app.agent.replies.answers import AnswerSender
from app.agent.replies.messenger import InstagramMessenger
from app.agent.search.prompts import RETRIEVAL_PROMPTS
from app.agent.search.retrieval import HybridRetriever
from app.agent.tools import Toolbox
from app.auth.stytch import StytchAuthProvider
from app.config.agent import get_agent_settings
from app.config.auth import AuthSettings, get_auth_settings
from app.config.auth_provider import get_auth_provider_settings
from app.config.base import Settings, get_settings
from app.config.chat import ChatSettings, get_chat_settings
from app.config.messenger import get_messenger_settings
from app.config.models import get_model_settings
from app.config.pipeline import PipelineSettings, get_pipeline_settings
from app.config.retrieval import get_retrieval_settings
from app.config.signup_cleanup import (
    SignupCleanupSettings,
    get_signup_cleanup_settings,
)
from app.config.signup_mode import SignupMode, get_signup_mode_settings
from app.db.deletion import ProviderAccountDeleter, UserDataEraser
from app.db.session import create_engine, create_session_factory
from app.ingestion.erasure import IngestionDataEraser
from app.ingestion.jobs import (
    ANSWER_CHAT_MESSAGE_JOB,
    CHAT_QUEUE,
    SEND_SIGNUP_REPLY_JOB,
    ArqJobQueue,
    queue_waits,
)
from app.ingestion.prompts import ROUTING_PROMPTS
from app.ingestion.session_state import RedisIngestionState
from app.ingestion.text_routing import TextRouter
from app.logging_config import configure_logging, log_context
from app.memory.conversation import ConversationStore
from app.memory.session import SessionMemory
from app.models.base import Classifier, Embedder
from app.models.factory import build_model_clients, open_http_client, timed_model_clients
from app.pipeline.media.storage import LocalMediaStore
from app.pipeline.prompts import PIPELINE_PROMPTS
from app.pipeline.vocabulary.corrections import ItemCorrection
from app.pipeline.vocabulary.normalize import Normalizer, VocabularyRules
from app.pipeline.worker import sweep_schedule
from app.signup.cleanup import ProviderAccountDeletions, SignupCleanup
from app.signup.delivery import SignupReplySender
from app.signup.erasure import SignupDataEraser
from app.signup.replies import SignupReplies, SignupReply
from app.signup.state import SignupState
from app.types.registry import CONTENT_TYPES

logger = logging.getLogger(__name__)

# Where the worker keeps what its jobs share, in arq's context.
_RESOURCES: Final = "chat_resources"
_SIGNUP_SENDER: Final = "signup_reply_sender"
_SIGNUP_CLEANUP: Final = "signup_cleanup"
CLEAN_UP_SIGNUP_JOB: Final = "clean_up_signup"
_PLATFORMS: Final = TypeAdapter[Platform](Platform)
# arq's context key for the number of the current run of a job, from 1.
_JOB_TRY: Final = "job_try"
# arq's context key for its own Redis client, which also holds ingestion's state.
_REDIS: Final = "redis"

# arq hands every job a context dictionary of its own making; its values are
# of any type, so it cannot be typed more narrowly.
JobContext = dict[str, Any]


@dataclass(frozen=True)
class ChatWorkerResources:
    """What every job of one chat worker shares, and what is closed when it stops.

    Attributes:
        responder: Answers one message.
        max_tries: `CHAT_MAX_TRIES`.
        retry_delay_seconds: `CHAT_RETRY_DELAY_SECONDS`.
        close: Closes the HTTP clients and the database engine.
    """

    responder: ChatResponder
    max_tries: int
    retry_delay_seconds: float
    close: Callable[[], Awaitable[None]]


async def answer_chat_message(ctx: JobContext, *, user_id: str, message_receipt_id: str) -> str:
    """Answer one chat message; the arq job queued by ingestion.

    Args:
        ctx: arq's job context.
        user_id: The sender, as text.
        message_receipt_id: The id of the text's receipt, as text.

    Returns:
        The outcome's name, e.g. `answered`.

    Raises:
        arq.Retry: If preparing the answer failed in a way that may pass
            later, and the job has tries left.
    """
    resources: ChatWorkerResources = ctx[_RESOURCES]
    job_try: int = ctx[_JOB_TRY]
    # Random, so the try's timing records belong together without naming the user.
    run_id = uuid.uuid4().hex
    with log_context(chat_run_id=run_id, job_try=job_try):
        logger.info(
            "chat_job_started",
            extra={"chat_run_id": run_id, "job_try": job_try, **queue_waits(ctx)},
        )
        try:
            outcome = await resources.responder.respond(
                uuid.UUID(user_id),
                uuid.UUID(message_receipt_id),
                last_try=job_try >= resources.max_tries,
            )
        except RetryLaterError as error:
            raise Retry(defer=resources.retry_delay_seconds * job_try) from error
    return outcome.value


async def send_signup_reply(
    ctx: JobContext,
    *,
    platform: str,
    sender_id: str,
    reply: str,
    request_id: str | None,
    last_message_at: str,
) -> str:
    """Send one of the signup gate's replies; the arq job queued by the gate.

    Args:
        ctx: arq's job context.
        platform: The sender's platform.
        sender_id: The sender's platform id.
        reply: The reply's name, a `SignupReply` value.
        request_id: The claimed pairing request, as text, for the confirmation.
        last_message_at: When the sender sent the message, in ISO 8601.

    Returns:
        The outcome's name, e.g. `sent`.

    Raises:
        ValueError: If an argument is not one the gate queues.
    """
    sender: SignupReplySender = ctx[_SIGNUP_SENDER]
    outcome = await sender.send(
        _PLATFORMS.validate_python(platform),
        sender_id,
        SignupReply(reply),
        None if request_id is None else uuid.UUID(request_id),
        datetime.fromisoformat(last_message_at),
    )
    return outcome.value


async def clean_up_signup(ctx: JobContext) -> dict[str, int]:
    """Delete old pairing requests and due Stytch users; the signup cleanup's cron job.

    Args:
        ctx: arq's job context.

    Returns:
        The counts of what was done, for arq's job result.
    """
    cleanup: SignupCleanup = ctx[_SIGNUP_CLEANUP]
    report = await cleanup.sweep()
    return report.as_log()


def build_signup_cleanup(
    sessions: async_sessionmaker[AsyncSession],
    deletions: ProviderAccountDeletions,
    auth_settings: AuthSettings,
    cleanup_settings: SignupCleanupSettings,
) -> SignupCleanup:
    """Build the signup cleanup from its settings.

    Args:
        sessions: Opens a database session.
        deletions: Deletes recorded accounts at the auth provider.
        auth_settings: How long an expired request (`WEB_SESSION_MINUTES`) and
            an unlinked account are kept.
        cleanup_settings: The batch size.

    Returns:
        The cleanup.
    """
    return SignupCleanup(
        sessions,
        deletions,
        batch_size=cleanup_settings.signup_cleanup_batch_size,
        request_retention=timedelta(minutes=auth_settings.web_session_minutes),
        unlinked_account_ttl=timedelta(seconds=auth_settings.unlinked_web_account_ttl_seconds),
    )


def build_toolbox(
    sessions: async_sessionmaker[AsyncSession],
    redis: ArqRedis,
    *,
    classifier: Classifier,
    embedder: Embedder,
    settings: Settings,
    pipeline_settings: PipelineSettings,
    chat_settings: ChatSettings,
    provider_accounts: ProviderAccountDeleter | None,
) -> Toolbox:
    """Build the response agent's tools, with an eraser that reaches every store.

    Args:
        sessions: Opens a database session.
        redis: The Redis client of the job queue, ingestion's state and short-term memory.
        classifier: The decision model, for search and corrections.
        embedder: The embedding model.
        settings: The app's settings, for ingestion's state lifetime.
        pipeline_settings: The vocabulary's rules and the media folder.
        chat_settings: Short-term memory's lifetime and length.
        provider_accounts: Deletes the user's Stytch user after "delete my data";
            `None` while signup is off, when a Stytch deletion waits for it to be on again.

    Returns:
        The toolbox.

    Raises:
        pydantic.ValidationError: If a required setting is missing or invalid.
    """
    agent_settings = get_agent_settings()
    rules = VocabularyRules(
        privacy_min_probability=pipeline_settings.vocab_privacy_min_probability,
        alias_min_probability=pipeline_settings.vocab_alias_min_probability,
        alias_min_users=pipeline_settings.vocab_alias_min_users,
        max_value_length=pipeline_settings.vocab_max_value_length,
        phone_min_digits=pipeline_settings.vocab_phone_min_digits,
        match_candidates=pipeline_settings.vocab_match_candidates,
        normalize_concurrency=pipeline_settings.vocab_normalize_concurrency,
    )
    deletion_requests = RedisDeletionRequests(redis)
    eraser = UserDataEraser(
        sessions,
        [
            IngestionDataEraser(
                RedisIngestionState(redis, timedelta(seconds=settings.ingestion_state_ttl_seconds)),
                ArqJobQueue(redis),
            ),
            deletion_requests,
            session_memory(redis, chat_settings),
            SignupDataEraser(sessions, SignupState(redis), ArqJobQueue(redis)),
            LocalMediaStore(Path(pipeline_settings.media_storage_dir)),
        ],
        provider_accounts=provider_accounts,
    )
    return Toolbox(
        sessions=sessions,
        retriever=HybridRetriever(
            classifier=classifier,
            embedder=embedder,
            prompts=RETRIEVAL_PROMPTS,
            settings=get_retrieval_settings(),
        ),
        corrections=ItemCorrection(
            sessions,
            Normalizer(sessions, classifier, embedder, PIPELINE_PROMPTS, rules),
            CONTENT_TYPES,
            alias_min_probability=rules.alias_min_probability,
            review_min_users=agent_settings.vocab_alias_review_min_users,
        ),
        registry=CONTENT_TYPES,
        deletion_requests=deletion_requests,
        eraser=eraser,
        deletion_window=timedelta(seconds=agent_settings.data_deletion_confirm_seconds),
    )


def session_memory(redis: ArqRedis, chat_settings: ChatSettings) -> SessionMemory:
    """Build short-term memory from the chat settings.

    Args:
        redis: The Redis client.
        chat_settings: `SESSION_TTL_SECONDS` and `SESSION_HISTORY_MESSAGES`.

    Returns:
        The store.
    """
    return SessionMemory(
        redis,
        lifetime=timedelta(seconds=chat_settings.session_ttl_seconds),
        max_messages=chat_settings.session_history_messages,
    )


async def start_worker(ctx: JobContext) -> None:
    """Build the responder, the signup reply sender and what they need, once per worker.

    Args:
        ctx: arq's worker context. Its Redis client also holds ingestion's
            payloads and short-term memory.

    Raises:
        pydantic.ValidationError: If a required setting is missing or invalid.
    """
    settings = get_settings()
    chat_settings = get_chat_settings()
    model_settings = get_model_settings()
    configure_logging(settings.log_level)
    engine = create_engine(str(settings.database_url))
    sessions = create_session_factory(engine)
    model_http = open_http_client(model_settings)
    messenger_http = httpx.AsyncClient()
    auth_http = httpx.AsyncClient()
    models = timed_model_clients(build_model_clients(model_settings, model_http))
    redis: ArqRedis = ctx[_REDIS]
    signup_on = get_signup_mode_settings().signup_mode is not SignupMode.OFF
    provider_accounts = (
        _start_signup(ctx, sessions, auth_http, messenger_http) if signup_on else None
    )
    toolbox = build_toolbox(
        sessions,
        redis,
        classifier=models.classifier,
        embedder=models.embedder,
        settings=settings,
        pipeline_settings=get_pipeline_settings(),
        chat_settings=chat_settings,
        provider_accounts=provider_accounts,
    )
    # Instagram is the only platform with a messenger so far (ARCHITECTURE §3.1).
    messenger_settings = get_messenger_settings()
    messenger = InstagramMessenger(messenger_http, messenger_settings)
    sender = AnswerSender(messenger)
    ingestion_state = RedisIngestionState(
        redis, timedelta(seconds=settings.ingestion_state_ttl_seconds)
    )
    ctx[_RESOURCES] = ChatWorkerResources(
        responder=ChatResponder(
            payloads=ChatPayloads(ingestion_state),
            routes=TextRouter(
                sessions,
                ingestion_state,
                models.classifier,
                ROUTING_PROMPTS,
                min_probability=chat_settings.collection_hint_min_probability,
                decision_timeout_seconds=chat_settings.collection_hint_decision_timeout_seconds,
            ),
            memory=session_memory(redis, chat_settings),
            conversations=ConversationStore(sessions),
            agent=ResponseAgent(
                generator=models.text_generator,
                classifier=models.classifier,
                toolbox=toolbox,
                prompts=AGENT_PROMPTS,
                settings=get_agent_settings(),
            ),
            toolbox=toolbox,
            sender=sender,
            run_deadline_seconds=chat_settings.chat_run_deadline_seconds,
            store_tries=chat_settings.chat_max_tries,
            store_retry_delay_seconds=chat_settings.chat_retry_delay_seconds,
        ),
        max_tries=chat_settings.chat_max_tries,
        retry_delay_seconds=chat_settings.chat_retry_delay_seconds,
        close=partial(_close, engine, (model_http, messenger_http, auth_http)),
    )


def _start_signup(
    ctx: JobContext,
    sessions: async_sessionmaker[AsyncSession],
    auth_http: httpx.AsyncClient,
    messenger_http: httpx.AsyncClient,
) -> ProviderAccountDeletions:
    auth_settings = get_auth_settings()
    provider_accounts = ProviderAccountDeletions(
        sessions,
        StytchAuthProvider(auth_http, get_auth_provider_settings()),
        request_retention=timedelta(minutes=auth_settings.web_session_minutes),
    )
    ctx[_SIGNUP_CLEANUP] = build_signup_cleanup(
        sessions, provider_accounts, auth_settings, get_signup_cleanup_settings()
    )
    messenger_settings = get_messenger_settings()
    ctx[_SIGNUP_SENDER] = SignupReplySender(
        sessions,
        SignupReplies(
            str(auth_settings.signup_base_url),
            timedelta(seconds=auth_settings.pairing_code_ttl_seconds),
        ),
        InstagramMessenger(messenger_http, messenger_settings),
        InstagramProfiles(messenger_http, messenger_settings),
    )
    return provider_accounts


async def _close(engine: AsyncEngine, http_clients: tuple[httpx.AsyncClient, ...]) -> None:
    await asyncio.gather(*(client.aclose() for client in http_clients))
    await engine.dispose()


async def stop_worker(ctx: JobContext) -> None:
    """Close the worker's HTTP clients and database engine.

    Args:
        ctx: arq's worker context.
    """
    resources: ChatWorkerResources | None = ctx.get(_RESOURCES)
    if resources is not None:
        await resources.close()


def build_worker(
    settings: Settings,
    chat_settings: ChatSettings,
    cleanup_settings: SignupCleanupSettings | None,
    *,
    on_startup: StartupShutdown = start_worker,
    redis_pool: ArqRedis | None = None,
    burst: bool = False,
) -> Worker:
    """Create the arq worker for chat jobs, the signup gate's replies and the signup cleanup.

    It reads only `CHAT_QUEUE`, so it never takes an indexing job.

    Args:
        settings: The app's settings, for the Redis URL.
        chat_settings: Tries, concurrency and the job timeout.
        cleanup_settings: How often the signup cleanup runs; `None` while
            signup is off, when the worker runs no signup job at all.
        on_startup: Builds the job resources; tests pass their own.
        redis_pool: A Redis client to use instead of one from the URL; tests pass one.
        burst: Stop once the queue is empty, instead of waiting for more jobs.

    Returns:
        The worker. `run()` starts it.
    """
    functions = [
        func(
            answer_chat_message,
            name=ANSWER_CHAT_MESSAGE_JOB,
            max_tries=chat_settings.chat_max_tries,
        )
    ]
    cron_jobs = []
    if cleanup_settings is not None:
        functions.append(
            func(
                send_signup_reply,
                name=SEND_SIGNUP_REPLY_JOB,
                max_tries=chat_settings.chat_max_tries,
                # The job's arguments hold the sender's platform id; arq keeps them with a result.
                keep_result=0,
            )
        )
        minutes, seconds = sweep_schedule(cleanup_settings.signup_cleanup_interval_seconds)
        cron_jobs.append(
            cron(
                clean_up_signup,
                name=CLEAN_UP_SIGNUP_JOB,
                minute=minutes,
                second=seconds,
                # Not at startup: a deletion that failed waits for the next run anyway.
                run_at_startup=False,
            )
        )
    return Worker(
        functions=functions,
        cron_jobs=cron_jobs,
        queue_name=CHAT_QUEUE,
        redis_settings=RedisSettings.from_dsn(str(settings.redis_url)),
        redis_pool=redis_pool,
        burst=burst,
        on_startup=on_startup,
        on_shutdown=stop_worker,
        max_jobs=chat_settings.chat_concurrency,
        # Each try stops preparing at CHAT_RUN_DEADLINE_SECONDS; the rest of this
        # limit is for sending, and it is only a backstop.
        job_timeout=chat_settings.chat_job_timeout_seconds,
        max_tries=chat_settings.chat_max_tries,
    )


def main() -> None:
    """Run the chat worker until it is stopped.

    Raises:
        pydantic.ValidationError: If a required setting is missing or invalid.
    """
    signup_on = get_signup_mode_settings().signup_mode is not SignupMode.OFF
    cleanup_settings = get_signup_cleanup_settings() if signup_on else None
    build_worker(get_settings(), get_chat_settings(), cleanup_settings).run()


if __name__ == "__main__":
    main()
