"""Keep the requests that pair an Instagram account with a verified email.

Revision: 0004
Revises: 0003

Decision record 0023. The website opens a request with a one-time code; the
sender who sends the code to the bot claims it; both sides confirm before the
account is linked. A request has no `user_id`: it belongs to no Savely user
until it is linked. Only digests of the code and the browser session are kept,
and only the masked email.
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None

_TABLE = "pairing_request"
_CLAIM_INDEX = "ix_pairing_request_claimed_platform_claimed_platform_user_id"


def upgrade() -> None:
    """Create the table, its checks and the index that finds a sender's claims."""
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("provider_user_id", sa.Text(), nullable=False),
        sa.Column("browser_session_digest", sa.Text(), nullable=False),
        sa.Column("code_digest", sa.Text(), nullable=False),
        sa.Column("email_masked", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default="open", nullable=False),
        sa.Column("claimed_platform", sa.Text()),
        sa.Column("claimed_platform_user_id", sa.Text()),
        sa.Column("claimed_handle", sa.Text()),
        sa.Column("instagram_confirmed_at", sa.DateTime(timezone=True)),
        sa.Column("web_confirmed_at", sa.DateTime(timezone=True)),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_pairing_request"),
        sa.UniqueConstraint("code_digest", name="uq_pairing_request_code_digest"),
        sa.CheckConstraint(
            "status IN ('open', 'claimed', 'linked', 'cancelled', 'expired')",
            name="ck_pairing_request_status_is_known",
        ),
        sa.CheckConstraint(
            "(claimed_platform IS NULL) = (claimed_platform_user_id IS NULL)",
            name="ck_pairing_request_claim_is_whole",
        ),
    )
    op.create_index(_CLAIM_INDEX, _TABLE, ["claimed_platform", "claimed_platform_user_id"])


def downgrade() -> None:
    """Drop the index and the table."""
    op.drop_index(_CLAIM_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)
