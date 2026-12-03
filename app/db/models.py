"""SQLAlchemy models for the tables in `docs/ARCHITECTURE.md` §4.

The Alembic migrations in `app/db/migrations/` create the schema. These models
describe the same tables for queries, and `tests/db/test_migrations.py` fails when
the two drift apart.

Deleting a `user` row deletes everything that belongs to that user: platform
accounts, the web identity, saved items (with their raw wording, entity links
and enrichment runs), entity statuses and conversation messages. Four tables
are shared by all users, have no reference to a user and stay: `entity`,
`entity_availability`, `vocabulary` and `vocabulary_alias`. Use
`app.db.deletion.delete_user_data` for "delete my data": it also lowers the
vocabulary's item counts.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    ColumnElement,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.db.types import GeographyPoint, GeoPoint, Vector

# JSON columns hold free-form objects whose keys depend on the content type, so
# their values cannot be typed more narrowly than `Any`.
JsonObject = dict[str, Any]

# Postgres text-search configuration for the full-text index. "simple" splits
# and lowercases words without language-specific stemming, because saved posts
# can be in any language.
FULL_TEXT_SEARCH_CONFIG = "simple"

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

_GENERATED_UUID = text("gen_random_uuid()")
_EMPTY_JSON_OBJECT = text("'{}'::jsonb")
_EMPTY_TEXT_ARRAY = text("'{}'::text[]")
_DELETE_WITH_PARENT = "CASCADE"

# The `vocabulary.field` names of the open values that have their own column on
# `saved_item`. An open value inside `saved_item.fields` uses its key as the
# field name, e.g. "cuisine" or "genre".
CATEGORY_VOCABULARY_FIELD = "category"
SUBTYPE_VOCABULARY_FIELD = "subtype"
TAG_VOCABULARY_FIELD = "tag"


class ItemStatus(StrEnum):
    """Where a saved item is in the indexing pipeline."""

    PENDING = "pending"
    ENRICHING = "enriching"
    NEEDS_USER = "needs_user"
    DONE = "done"
    FAILED = "failed"


class EntityStatus(StrEnum):
    """What a user did with an entity: still wants to, or already did."""

    WANT = "want"
    DONE = "done"


class AliasStatus(StrEnum):
    """How far a vocabulary alias is trusted.

    A candidate has been matched by the decision model. A verified alias is
    confirmed and may be used for exact hits. A rejected alias was a wrong match
    and is never used again.
    """

    CANDIDATE = "candidate"
    VERIFIED = "verified"
    REJECTED = "rejected"


class PairingStatus(StrEnum):
    """Where a request to pair an Instagram account with an email is (decision record 0023).

    The website opens a request with a code. The first sender who sends the code
    to the bot claims it. Once both sides confirm, it is linked. Either side can
    cancel it, and an unused request expires.
    """

    OPEN = "open"
    CLAIMED = "claimed"
    LINKED = "linked"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class ProviderDeletionReason(StrEnum):
    """Why an auth provider's account waits to be deleted (decision record 0023)."""

    ERASED = "erased"  # Its Savely user asked to delete their data.
    NEVER_LINKED = "never_linked"  # It verified an email but never finished a link.


def _one_of(column_name: str, values: type[StrEnum]) -> str:
    quoted_values = ", ".join(f"'{value}'" for value in values)
    return f"{column_name} IN ({quoted_values})"


def _not_empty(column_name: str) -> str:
    # A missing value must be NULL. An empty string would count as a real value
    # in the unique keys, so two items without an id would collide.
    return f"{column_name} <> ''"


class Base(DeclarativeBase):
    """Base class of every model. Its metadata names constraints predictably."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class User(Base):
    """A person who uses Savely."""

    __tablename__ = "user"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    display_name: Mapped[str | None] = mapped_column(Text)
    home_area: Mapped[str | None] = mapped_column(Text)
    country: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PlatformAccount(Base):
    """A user's account on one platform, e.g. their Instagram account."""

    __tablename__ = "platform_account"
    __table_args__ = (UniqueConstraint("platform", "platform_user_id"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete=_DELETE_WITH_PARENT))
    platform: Mapped[str] = mapped_column(Text)
    platform_user_id: Mapped[str] = mapped_column(Text)
    username: Mapped[str | None] = mapped_column(Text)


class SavedItem(Base):
    """One post a user saved, with everything indexing learned about it.

    `indexing_attempts` counts the indexing runs started for the item, across
    every requeue, and `indexing_updated_at` is when an indexing job or the
    stuck-item sweeper last worked on it (record 0012).

    `user_status` is what the user did with an item that has no entity, such as
    a study post: `want` or `done` (record 0015, Q6). Items with entities keep
    it per entity in `user_entity`. It is independent of `status`, the
    indexing lifecycle.

    A user's item is stored once per post id and once per message id, whichever
    it has. Every item has a post id, a message id or a post link, so it can
    always be shown back to the user (decision record 0007).
    """

    __tablename__ = "saved_item"
    __table_args__ = (
        UniqueConstraint("user_id", "platform", "platform_post_id"),
        Index(
            "uq_saved_item_user_id_source_message_id",
            "user_id",
            "source_message_id",
            unique=True,
            postgresql_where=text("source_message_id IS NOT NULL"),
        ),
        CheckConstraint(
            "platform_post_id IS NOT NULL OR source_message_id IS NOT NULL OR post_url IS NOT NULL",
            name="has_post_id_message_id_or_post_url",
        ),
        CheckConstraint(_not_empty("platform_post_id"), name="platform_post_id_is_not_empty"),
        CheckConstraint(_not_empty("source_message_id"), name="source_message_id_is_not_empty"),
        CheckConstraint(_not_empty("post_url"), name="post_url_is_not_empty"),
        CheckConstraint(_one_of("status", ItemStatus), name="status_is_known"),
        CheckConstraint(_one_of("user_status", EntityStatus), name="user_status_is_known"),
        Index("ix_saved_item_fields", "fields", postgresql_using="gin"),
        Index(
            "ix_saved_item_unfinished_since",
            "indexing_updated_at",
            postgresql_where=text("status IN ('pending', 'enriching')"),
        ),
        Index(
            "ix_saved_item_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete=_DELETE_WITH_PARENT))
    platform: Mapped[str] = mapped_column(Text)
    platform_post_id: Mapped[str | None] = mapped_column(Text)
    post_url: Mapped[str | None] = mapped_column(Text)
    media_type: Mapped[str | None] = mapped_column(Text)
    caption: Mapped[str | None] = mapped_column(Text)
    transcript: Mapped[str | None] = mapped_column(Text)
    summary: Mapped[str | None] = mapped_column(Text)
    type: Mapped[str | None] = mapped_column(Text)
    category: Mapped[str | None] = mapped_column(Text)
    subtype: Mapped[str | None] = mapped_column(Text)
    tags: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=_EMPTY_TEXT_ARRAY)
    collection: Mapped[str | None] = mapped_column(Text)
    fields: Mapped[JsonObject] = mapped_column(JSONB, server_default=_EMPTY_JSON_OBJECT)
    raw_values: Mapped[JsonObject] = mapped_column(JSONB, server_default=_EMPTY_JSON_OBJECT)
    attributes: Mapped[JsonObject] = mapped_column(JSONB, server_default=_EMPTY_JSON_OBJECT)
    status: Mapped[str] = mapped_column(Text, server_default=ItemStatus.PENDING)
    embedding: Mapped[list[float] | None] = mapped_column(Vector())
    saved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    source_message_id: Mapped[str | None] = mapped_column(Text)
    indexing_attempts: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    indexing_updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    user_status: Mapped[str | None] = mapped_column(Text)


def saved_item_search_vector() -> ColumnElement[str]:
    """Build the text-search vector over a saved item's caption, summary and transcript.

    Keyword search (fallback level L1) must filter on exactly this expression,
    because Postgres only uses the full-text index for the expression it was
    built on.

    Returns:
        A `tsvector` SQL expression for use in queries on `saved_item`.
    """
    columns = SavedItem.__table__.c
    empty = text("''")
    separator = text("' '")
    caption = func.coalesce(columns.caption, empty)
    summary = func.coalesce(columns.summary, empty)
    transcript = func.coalesce(columns.transcript, empty)
    # `op("||")` groups the chain from the left, the way Postgres stores the
    # expression. `alembic check` compares the two as text, and with the flat
    # form that `concat()` renders it reports the index as changed.
    searchable_text = (
        caption.op("||")(separator).op("||")(summary).op("||")(separator).op("||")(transcript)
    )
    config = text(f"'{FULL_TEXT_SEARCH_CONFIG}'::regconfig")
    return func.to_tsvector(config, searchable_text, type_=TSVECTOR)


Index("ix_saved_item_full_text", saved_item_search_vector(), postgresql_using="gin")


class Entity(Base):
    """A real-world thing a post is about: a restaurant, a movie, a book.

    Shared by all users, one row per `(source, external_id)`.
    """

    __tablename__ = "entity"
    __table_args__ = (
        UniqueConstraint("source", "external_id"),
        Index("ix_entity_location", "location", postgresql_using="gist"),
        Index("ix_entity_data", "data", postgresql_using="gin"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    type: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(Text)
    external_id: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    data: Mapped[JsonObject] = mapped_column(JSONB, server_default=_EMPTY_JSON_OBJECT)
    location: Mapped[GeoPoint | None] = mapped_column(GeographyPoint())
    country: Mapped[str | None] = mapped_column(Text)
    region: Mapped[str | None] = mapped_column(Text)
    city: Mapped[str | None] = mapped_column(Text)
    district: Mapped[str | None] = mapped_column(Text)
    neighbourhood: Mapped[str | None] = mapped_column(Text)
    refreshed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class EntityAvailability(Base):
    """Where one movie or series can be streamed in one country.

    Shared by all users, one row per `(entity_id, country)`. Each row has its
    own `refreshed_at`, so refreshing one country never changes another.
    """

    __tablename__ = "entity_availability"

    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entity.id", ondelete=_DELETE_WITH_PARENT), primary_key=True
    )
    country: Mapped[str] = mapped_column(Text, primary_key=True)
    providers: Mapped[JsonObject] = mapped_column(JSONB, server_default=_EMPTY_JSON_OBJECT)
    refreshed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ItemEntity(Base):
    """Links a saved item to an entity it mentions. A list post has several."""

    __tablename__ = "item_entity"

    saved_item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("saved_item.id", ondelete=_DELETE_WITH_PARENT), primary_key=True
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entity.id", ondelete=_DELETE_WITH_PARENT), primary_key=True
    )
    position: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    confidence: Mapped[float | None] = mapped_column(Float)


class UserEntity(Base):
    """One user's status, note and rating for an entity."""

    __tablename__ = "user_entity"
    __table_args__ = (CheckConstraint(_one_of("status", EntityStatus), name="status_is_known"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("user.id", ondelete=_DELETE_WITH_PARENT), primary_key=True
    )
    entity_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("entity.id", ondelete=_DELETE_WITH_PARENT), primary_key=True
    )
    status: Mapped[str] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    rating: Mapped[int | None] = mapped_column(Integer)


class EnrichmentRun(Base):
    """The result of one indexing step for one saved item."""

    __tablename__ = "enrichment_run"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    saved_item_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("saved_item.id", ondelete=_DELETE_WITH_PARENT)
    )
    step: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text)
    output: Mapped[JsonObject | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)


class ConversationMessage(Base):
    """One chat message between a user and the bot."""

    __tablename__ = "conversation_msg"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete=_DELETE_WITH_PARENT))
    role: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class WebIdentity(Base):
    """The auth provider's account that a user signed up with (decision record 0023).

    One per user, and one user per provider account, so an email links to one
    Savely user only. The email itself stays with the provider: Savely keeps
    only the provider's id for the account. Deleted with its user.
    """

    __tablename__ = "web_identity"
    __table_args__ = (
        UniqueConstraint("user_id"),
        UniqueConstraint("provider", "provider_user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("user.id", ondelete=_DELETE_WITH_PARENT))
    provider: Mapped[str] = mapped_column(Text)
    provider_user_id: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PairingRequest(Base):
    """A request to pair one Instagram account with one verified email (decision record 0023).

    It belongs to no Savely user until it is linked, so it has no `user_id`: the
    website opens it for the auth provider's account, and a sender claims it by
    sending its code to the bot. Only digests of the code and of the browser
    session are kept, and only the masked email. "Delete my data" deletes the
    requests claimed by the user's platform accounts.
    """

    __tablename__ = "pairing_request"
    __table_args__ = (
        CheckConstraint(_one_of("status", PairingStatus), name="status_is_known"),
        # A claim names both the platform and the sender, or neither.
        CheckConstraint(
            "(claimed_platform IS NULL) = (claimed_platform_user_id IS NULL)",
            name="claim_is_whole",
        ),
        UniqueConstraint("code_digest"),
        Index(
            "ix_pairing_request_claimed_platform_claimed_platform_user_id",
            "claimed_platform",
            "claimed_platform_user_id",
        ),
        Index("ix_pairing_request_expires_at", "expires_at"),
        Index("ix_pairing_request_provider_user_id", "provider_user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    provider_user_id: Mapped[str] = mapped_column(Text)
    browser_session_digest: Mapped[str] = mapped_column(Text)
    code_digest: Mapped[str] = mapped_column(Text)
    email_masked: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default=PairingStatus.OPEN)
    claimed_platform: Mapped[str | None] = mapped_column(Text)
    claimed_platform_user_id: Mapped[str | None] = mapped_column(Text)
    claimed_handle: Mapped[str | None] = mapped_column(Text)
    instagram_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    web_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ProviderAccountDeletion(Base):
    """An auth provider's account that Savely still has to delete there (decision record 0023).

    Only the provider's id for the account is kept, never an email. A row is
    written in the same transaction as "delete my data" (`erased`, due at
    once), or when the website emails a sign-in code (`never_linked`, due
    `UNLINKED_WEB_ACCOUNT_TTL_SECONDS` later; a new code or pairing request
    moves it later). The signup cleanup deletes due accounts at the provider
    and then the row; an account that is linked by then is kept.
    """

    __tablename__ = "provider_account_deletion"
    __table_args__ = (
        CheckConstraint(_one_of("reason", ProviderDeletionReason), name="reason_is_known"),
        Index("ix_provider_account_deletion_delete_after", "delete_after"),
    )

    provider: Mapped[str] = mapped_column(Text, primary_key=True)
    provider_user_id: Mapped[str] = mapped_column(Text, primary_key=True)
    reason: Mapped[str] = mapped_column(Text)
    delete_after: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    failed_attempts: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Vocabulary(Base):
    """One canonical value of an open field, such as a category, a tag or a cuisine.

    Shared by all users, one row per `(field, value)`. Only generic wording that
    passed the privacy gate is stored here, so the table belongs to no user and
    stays when a user is deleted. `item_count` is the number of saved items
    that use the value.
    """

    __tablename__ = "vocabulary"
    __table_args__ = (UniqueConstraint("field", "value"),)

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    field: Mapped[str] = mapped_column(Text)
    value: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector())
    item_count: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class VocabularyAlias(Base):
    """Another wording of a vocabulary value, in any language.

    Shared by all users like the value it belongs to, and gated the same way.
    `probability` is the best match confidence seen for the alias, and
    `correction_count` counts user corrections against it.
    """

    __tablename__ = "vocabulary_alias"
    __table_args__ = (
        UniqueConstraint("vocabulary_id", "alias"),
        CheckConstraint(_one_of("status", AliasStatus), name="status_is_known"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=_GENERATED_UUID
    )
    vocabulary_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("vocabulary.id", ondelete=_DELETE_WITH_PARENT)
    )
    alias: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default=AliasStatus.CANDIDATE)
    probability: Mapped[float | None] = mapped_column(Float)
    correction_count: Mapped[int] = mapped_column(Integer, server_default=text("0"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
