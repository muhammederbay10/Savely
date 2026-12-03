"""What signup keeps in Redis: the reminder limit, wrong codes and codes handed out.

A sender here may have no Savely account, so the keys are named after the
platform and the sender's platform id, `savely:signup:<platform>:<sender id>:<name>`:

- `reminder` (string): set when an invitation is sent; it expires after
  `SIGNUP_REMINDER_INTERVAL_SECONDS`.
- `failed_claims` (sorted set): the message ids of the sender's wrong codes,
  and of a code being checked, scored by when they arrived.
- `reply_jobs` (set): the ids of the signup replies queued for the sender, so
  "delete my data" can take them off the queue. Their arguments hold the
  sender's platform id.

The website's verified emails are counted the same way, under the auth
provider's account id, `savely:signup:web:<provider user id>:codes` (sorted
set): the ids of the pairing requests opened in the last hour.

The sign-in codes the website emails are counted per address, under a SHA-256
of the lower-cased address, `savely:signup:email:<digest>:email_codes`, and in
all, `savely:signup:email_codes` (sorted sets of attempt ids). These keys hold
no email and expire within an hour; the per-address one can't be tied to a
user, so "delete my data" leaves it to expire.

Nothing else is kept: no message text, no code, no email. Every key expires by
itself, and "delete my data" deletes them for each of the user's accounts.
"""

from collections.abc import Awaitable
from datetime import datetime, timedelta
from typing import Final, cast

from arq.constants import expires_extra_ms
from redis.asyncio import Redis

from app.config.base import SECONDS_PER_HOUR

_KEY_PREFIX: Final = "savely:signup"
_REMINDER: Final = "reminder"
_FAILED_CLAIMS: Final = "failed_claims"
_REPLY_JOBS: Final = "reply_jobs"
_ALL_KEY_NAMES: Final = (_REMINDER, _FAILED_CLAIMS, _REPLY_JOBS)
_WEB: Final = "web"
_CODES: Final = "codes"
_EMAIL: Final = "email"
_EMAIL_CODES: Final = "email_codes"
ALL_EMAIL_CODES_KEY: Final = f"{_KEY_PREFIX}:{_EMAIL_CODES}"
# Wrong codes are counted over the last hour (`PAIRING_MAX_FAILED_CLAIMS_PER_HOUR`).
FAILED_CLAIMS_WINDOW: Final = timedelta(seconds=SECONDS_PER_HOUR)
# So are codes handed out (`PAIRING_MAX_CODES_PER_HOUR`).
CODES_WINDOW: Final = timedelta(seconds=SECONDS_PER_HOUR)
# And sign-in codes emailed (`SIGNUP_MAX_EMAIL_CODES_PER_HOUR`, `..._TOTAL_PER_HOUR`).
EMAIL_CODES_WINDOW: Final = timedelta(seconds=SECONDS_PER_HOUR)
# arq drops a job that waited this long in the queue, so no reply job outlives it.
REPLY_JOBS_WINDOW: Final = timedelta(milliseconds=expires_extra_ms)


def _key(platform: str, sender_id: str, name: str) -> str:
    return f"{_KEY_PREFIX}:{platform}:{sender_id}:{name}"


class SignupState:
    """The signup gate's short-lived state per sender, in Redis."""

    def __init__(self, redis: Redis) -> None:
        """Wrap a Redis client.

        Args:
            redis: The client of the job queue's Redis.
        """
        self._redis = redis

    async def take_reminder_slot(self, platform: str, sender_id: str, interval: timedelta) -> bool:
        """Reserve the right to send this sender an invitation now.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.
            interval: How long the next invitation must wait.

        Returns:
            Whether an invitation may be sent: `False` when one was sent less
            than `interval` ago.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        reserved = await self._redis.set(
            _key(platform, sender_id, _REMINDER), 1, nx=True, ex=interval
        )
        return bool(reserved)

    async def release_reminder_slot(self, platform: str, sender_id: str) -> None:
        """Free the sender's reminder slot, so their next message may get a reminder.

        Used when a reserved reminder could not be queued, and when the sender
        moved on to a new signup step (claimed a code, tapped "Yes, link"), so
        the reminder for that step isn't held back by an older one.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        await self._redis.delete(_key(platform, sender_id, _REMINDER))

    async def take_claim_attempt(
        self, platform: str, sender_id: str, message_id: str, now: datetime
    ) -> int:
        """Count a message with a code as an attempt, and return the attempts within the hour.

        The attempt is recorded and counted in one transaction, so codes sent
        together are all counted and none slips past the limit. A repeated
        delivery of the same message counts once. Call `forget_claim_attempt`
        when the code matched a request, so only wrong codes stay counted.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.
            message_id: The platform's id of the message.
            now: When it arrived.

        Returns:
            The sender's attempts within the last hour, this one included.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        key = _key(platform, sender_id, _FAILED_CLAIMS)
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.zremrangebyscore(key, "-inf", (now - FAILED_CLAIMS_WINDOW).timestamp())
            pipeline.zadd(key, {message_id: now.timestamp()}, nx=True)
            pipeline.zcard(key)
            pipeline.expire(key, FAILED_CLAIMS_WINDOW)
            _, _, count, _ = await pipeline.execute()
        return int(count)

    async def forget_claim_attempt(self, platform: str, sender_id: str, message_id: str) -> None:
        """Stop counting a message whose code matched a request.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.
            message_id: The platform's id of the message.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        await self._redis.zrem(_key(platform, sender_id, _FAILED_CLAIMS), message_id)

    async def remember_reply_job(self, platform: str, sender_id: str, job_id: str) -> None:
        """Note a signup reply about to be queued for a sender.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.
            job_id: The reply job's id.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        key = _key(platform, sender_id, _REPLY_JOBS)
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.sadd(key, job_id)
            pipeline.expire(key, REPLY_JOBS_WINDOW)
            await pipeline.execute()

    async def reply_jobs(self, platform: str, sender_id: str) -> list[str]:
        """Return the ids of the signup replies queued for a sender.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.

        Returns:
            The job ids, some of which may have run already.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        members = await cast(
            Awaitable[set[bytes]], self._redis.smembers(_key(platform, sender_id, _REPLY_JOBS))
        )
        return sorted(member.decode() for member in members)

    async def erase_sender(self, platform: str, sender_id: str) -> None:
        """Delete everything kept about one sender.

        Args:
            platform: The sender's platform.
            sender_id: The sender's platform id.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        await self._redis.delete(*(_key(platform, sender_id, name) for name in _ALL_KEY_NAMES))

    async def take_code_slot(
        self, provider_user_id: str, code_id: str, now: datetime, limit: int
    ) -> bool:
        """Count one pairing code for a verified email, if it is within the hourly limit.

        A refused attempt counts too, so asking again and again does not help.

        Args:
            provider_user_id: The auth provider's id of the email's account.
            code_id: A new random id for this attempt.
            now: The current time.
            limit: How many codes are allowed within an hour.

        Returns:
            Whether a code may be handed out.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        key = _key(_WEB, provider_user_id, _CODES)
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.zremrangebyscore(key, "-inf", (now - CODES_WINDOW).timestamp())
            pipeline.zadd(key, {code_id: now.timestamp()})
            pipeline.zcard(key)
            pipeline.expire(key, CODES_WINDOW)
            _, _, count, _ = await pipeline.execute()
        return int(count) <= limit

    async def take_email_code_slot(
        self, email_digest: str, attempt_id: str, now: datetime, limit: int
    ) -> bool:
        """Count one sign-in code for an address, if it is within the hourly limit.

        A refused attempt counts too, so asking again and again does not help.

        Args:
            email_digest: From `app.signup.codes.email_digest`.
            attempt_id: A new random id for this attempt.
            now: The current time.
            limit: How many codes one address may get within an hour.

        Returns:
            Whether a code may be emailed to the address.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        key = _key(_EMAIL, email_digest, _EMAIL_CODES)
        count = await self._count_attempt(key, attempt_id, now, EMAIL_CODES_WINDOW)
        return count <= limit

    async def take_total_email_code_slot(self, attempt_id: str, now: datetime, limit: int) -> bool:
        """Count one sign-in code against the website's total, if it is within the hourly limit.

        A refused attempt is taken back at once, so the website opens again an
        hour after the last code it really sent, not after the last attempt.

        Args:
            attempt_id: A new random id for this attempt.
            now: The current time.
            limit: How many codes the website may email within an hour.

        Returns:
            Whether a code may be emailed.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        count = await self._count_attempt(ALL_EMAIL_CODES_KEY, attempt_id, now, EMAIL_CODES_WINDOW)
        if count <= limit:
            return True
        await self._redis.zrem(ALL_EMAIL_CODES_KEY, attempt_id)
        return False

    async def _count_attempt(
        self, key: str, attempt_id: str, now: datetime, window: timedelta
    ) -> int:
        # Recorded and counted in one transaction, so attempts that arrive
        # together are all counted and none slips past the limit.
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.zremrangebyscore(key, "-inf", (now - window).timestamp())
            pipeline.zadd(key, {attempt_id: now.timestamp()})
            pipeline.zcard(key)
            pipeline.expire(key, window)
            _, _, count, _ = await pipeline.execute()
        return int(count)

    async def erase_web_account(self, provider_user_id: str) -> None:
        """Delete what is kept about one verified email.

        Args:
            provider_user_id: The auth provider's id of the email's account.

        Raises:
            redis.exceptions.RedisError: If Redis cannot be reached.
        """
        await self._redis.delete(_key(_WEB, provider_user_id, _CODES))
